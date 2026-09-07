//! Negacyclic polynomial convolution via FFT (AVX-512 when available).
//!
//! Provides polynomial multiplication in `Z_{2^B}[X]/(X^N + 1)` for `B ∈ {32, 64}`
//! using the negacyclic FFT approach. Twist factors convert the negacyclic
//! convolution into a standard cyclic one, computed via `tfhe-fft`'s
//! SIMD-optimized FFT engine (auto-dispatches to AVX-512/AVX2/scalar).
//!
//! Two backends are used internally:
//! - **Ordered** (N ≤ 2048): output in natural order, slightly lower overhead.
//! - **Unordered** (N > 2048): recursive Cooley-Tukey decomposition, supports
//!   arbitrary power-of-2 sizes. Pointwise operations are transparent because
//!   both operands share the same permuted ordering.
//!
//! # Precision
//!
//! - **u32 (B=32)**: Essentially exact — f64's 53-bit mantissa covers 32 bits.
//! - **u64 (B=64)**: ~2^{12} roundtrip error; ~2^{18} for binary/ternary key
//!   multiplication. Well within typical FHE noise budgets.

use aligned_vec::{avec, ABox};
use dyn_stack::{PodBuffer, PodStack};
use num_complex::Complex64 as c64;
use std::f64::consts::PI;
use std::sync::Arc;

pub use tfhe_fft::ordered::FftAlgo;
use tfhe_fft::ordered::{Method as OrderedMethod, Plan as OrderedPlan};
use tfhe_fft::unordered::{Method as UnorderedMethod, Plan as UnorderedPlan};

/// Default polynomial degree for the InsPIRe scheme.
pub const POLY_DEGREE: usize = 2048;

/// Maximum poly degree supported by the ordered backend (fft_size < 2^11).
const MAX_ORDERED_DEGREE: usize = 2048;

// ═══════════════════════════════════════════════════════════════════════
//  Torus trait
// ═══════════════════════════════════════════════════════════════════════

/// Integer types that serve as torus elements for FFT-based polynomial arithmetic.
pub trait Torus: Copy + Default + PartialEq + std::fmt::Debug + Send + Sync + 'static {
    const BITS: u32;

    /// Normalize to torus range `[-0.5, 0.5)`.
    fn to_torus_f64(self) -> f64;

    /// Cast to f64 as a signed integer (for small-coefficient polynomials).
    fn to_signed_f64(self) -> f64;

    /// Recover integer from a torus f64 value, handling modular wraparound.
    fn from_torus_f64(x: f64) -> Self;

    fn wrapping_add(self, rhs: Self) -> Self;
    fn wrapping_sub(self, rhs: Self) -> Self;
    fn wrapping_mul(self, rhs: Self) -> Self;
}

// Scaling constants — exact powers of 2 in IEEE 754.
const TWO_NEG_64: f64 = 5.421010862427522e-20; // 2^{-64}
const TWO_64: f64 = 1.8446744073709552e19; // 2^{64}
const TWO_32: f64 = 4294967296.0; // 2^{32}
const TWO_NEG_32: f64 = 2.3283064365386963e-10; // 2^{-32}

impl Torus for u64 {
    const BITS: u32 = 64;

    #[inline(always)]
    fn to_torus_f64(self) -> f64 {
        (self as i64 as f64) * TWO_NEG_64
    }

    #[inline(always)]
    fn to_signed_f64(self) -> f64 {
        self as i64 as f64
    }

    #[inline(always)]
    fn from_torus_f64(x: f64) -> Self {
        let reduced = x - x.round();
        (reduced * TWO_64).round() as i64 as Self
    }

    #[inline(always)]
    fn wrapping_add(self, rhs: Self) -> Self {
        u64::wrapping_add(self, rhs)
    }
    #[inline(always)]
    fn wrapping_sub(self, rhs: Self) -> Self {
        u64::wrapping_sub(self, rhs)
    }
    #[inline(always)]
    fn wrapping_mul(self, rhs: Self) -> Self {
        u64::wrapping_mul(self, rhs)
    }
}

impl Torus for u32 {
    const BITS: u32 = 32;

    #[inline(always)]
    fn to_torus_f64(self) -> f64 {
        (self as i32 as f64) * TWO_NEG_32
    }

    #[inline(always)]
    fn to_signed_f64(self) -> f64 {
        self as i32 as f64
    }

    #[inline(always)]
    fn from_torus_f64(x: f64) -> Self {
        // Single round: scale by 2^32, the i64→u32 cast performs mod 2^32.
        (x * TWO_32).round() as i64 as u32
    }

    #[inline(always)]
    fn wrapping_add(self, rhs: Self) -> Self {
        u32::wrapping_add(self, rhs)
    }
    #[inline(always)]
    fn wrapping_sub(self, rhs: Self) -> Self {
        u32::wrapping_sub(self, rhs)
    }
    #[inline(always)]
    fn wrapping_mul(self, rhs: Self) -> Self {
        u32::wrapping_mul(self, rhs)
    }
}

// ═══════════════════════════════════════════════════════════════════════
//  FftPoly — FFT-domain polynomial
// ═══════════════════════════════════════════════════════════════════════

/// A polynomial in the FFT (Fourier) domain, stored as `N/2` complex numbers.
#[derive(Clone, Debug)]
pub struct FftPoly {
    pub data: ABox<[c64]>,
}

impl FftPoly {
    pub fn zero(fft_size: usize) -> Self {
        Self {
            data: avec![c64::new(0.0, 0.0); fft_size].into_boxed_slice(),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        for v in self.data.iter_mut() {
            *v = c64::new(0.0, 0.0);
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }
}

// ═══════════════════════════════════════════════════════════════════════
//  Dual FFT backend
// ═══════════════════════════════════════════════════════════════════════

/// Internal backend: ordered for small sizes, unordered for large.
#[derive(Clone)]
enum FftBackend {
    Ordered(Arc<OrderedPlan>),
    Unordered(Arc<UnorderedPlan>),
}

impl FftBackend {
    fn fwd(&self, buf: &mut [c64], stack: &mut PodStack) {
        match self {
            Self::Ordered(p) => p.fwd(buf, stack),
            Self::Unordered(p) => p.fwd(buf, stack),
        }
    }
    fn inv(&self, buf: &mut [c64], stack: &mut PodStack) {
        match self {
            Self::Ordered(p) => p.inv(buf, stack),
            Self::Unordered(p) => p.inv(buf, stack),
        }
    }
    fn fft_scratch(&self) -> dyn_stack::StackReq {
        match self {
            Self::Ordered(p) => p.fft_scratch(),
            Self::Unordered(p) => p.fft_scratch(),
        }
    }
    fn algo_name(&self) -> String {
        match self {
            Self::Ordered(p) => format!("{:?} (ordered)", p.algo()),
            Self::Unordered(p) => {
                let (algo, base_n) = p.algo();
                format!("{:?} (unordered, base_n={base_n})", algo)
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════
//  NegacyclicFftPlan
// ═══════════════════════════════════════════════════════════════════════

/// Precomputed negacyclic FFT plan with twist factors.
///
/// Twist factors are stored as separate re/im arrays for SIMD-friendly
/// stride-1 access. Backward twist pre-multiplies the `1/n` IFFT
/// normalization to save one multiply per element in the hot path.
#[derive(Clone)]
pub struct NegacyclicFftPlan {
    poly_degree: usize,
    fft_size: usize,
    backend: FftBackend,
    fwd_re: ABox<[f64]>,
    fwd_im: ABox<[f64]>,
    bwd_re: ABox<[f64]>,
    bwd_im: ABox<[f64]>,
}

impl NegacyclicFftPlan {
    /// Create a plan for polynomials of degree `poly_degree` (power of 2, ≥ 2).
    ///
    /// - N ≤ 2048: uses ordered FFT backend (lowest overhead).
    /// - N > 2048: uses unordered FFT backend (recursive decomposition).
    pub fn new(poly_degree: usize) -> Self {
        assert!(
            poly_degree.is_power_of_two() && poly_degree >= 2,
            "poly_degree must be a power of 2 >= 2, got {poly_degree}"
        );
        let duration = std::time::Duration::from_millis(10);
        if poly_degree <= MAX_ORDERED_DEGREE {
            Self::build(
                poly_degree,
                FftBackend::Ordered(Arc::new(OrderedPlan::new(
                    poly_degree / 2,
                    OrderedMethod::Measure(duration),
                ))),
            )
        } else {
            Self::build(
                poly_degree,
                FftBackend::Unordered(Arc::new(UnorderedPlan::new(
                    poly_degree / 2,
                    UnorderedMethod::Measure(duration),
                ))),
            )
        }
    }

    pub fn with_algo(poly_degree: usize, algo: FftAlgo) -> Self {
        assert!(
            poly_degree.is_power_of_two() && poly_degree >= 2,
            "poly_degree must be a power of 2 >= 2, got {poly_degree}"
        );
        if poly_degree <= MAX_ORDERED_DEGREE {
            Self::build(
                poly_degree,
                FftBackend::Ordered(Arc::new(OrderedPlan::new(
                    poly_degree / 2,
                    OrderedMethod::UserProvided(algo),
                ))),
            )
        } else {
            // For unordered, choose a base_n that works.
            let fft_size = poly_degree / 2;
            let base_n = 1024.min(fft_size);
            Self::build(
                poly_degree,
                FftBackend::Unordered(Arc::new(UnorderedPlan::new(
                    fft_size,
                    UnorderedMethod::UserProvided {
                        base_algo: algo,
                        base_n,
                    },
                ))),
            )
        }
    }

    fn build(poly_degree: usize, backend: FftBackend) -> Self {
        let fft_size = poly_degree / 2;

        let mut fwd_re = avec![0.0f64; fft_size].into_boxed_slice();
        let mut fwd_im = avec![0.0f64; fft_size].into_boxed_slice();
        let mut bwd_re = avec![0.0f64; fft_size].into_boxed_slice();
        let mut bwd_im = avec![0.0f64; fft_size].into_boxed_slice();

        let unit = PI / poly_degree as f64;
        let inv_n = 1.0 / fft_size as f64;

        for k in 0..fft_size {
            let (s, c) = (k as f64 * unit).sin_cos();
            fwd_re[k] = c;
            fwd_im[k] = s;
            bwd_re[k] = c * inv_n;
            bwd_im[k] = -s * inv_n;
        }

        Self {
            poly_degree,
            fft_size,
            backend,
            fwd_re,
            fwd_im,
            bwd_re,
            bwd_im,
        }
    }

    #[inline]
    pub fn poly_degree(&self) -> usize {
        self.poly_degree
    }
    #[inline]
    pub fn fft_size(&self) -> usize {
        self.fft_size
    }
    pub fn algo_name(&self) -> String {
        self.backend.algo_name()
    }

    #[inline]
    pub fn alloc_fft_poly(&self) -> FftPoly {
        FftPoly::zero(self.fft_size)
    }

    #[inline]
    fn scratch_buffer(&self) -> PodBuffer {
        PodBuffer::try_new(self.backend.fft_scratch()).unwrap()
    }

    // ─── Forward Transforms ──────────────────────────────────────────

    pub fn forward_torus<T: Torus>(&self, coeffs: &[T]) -> FftPoly {
        let mut out = self.alloc_fft_poly();
        self.forward_torus_into(coeffs, &mut out);
        out
    }

    pub fn forward_torus_into<T: Torus>(&self, coeffs: &[T], out: &mut FftPoly) {
        let n = self.fft_size;
        debug_assert_eq!(coeffs.len(), self.poly_degree);
        debug_assert_eq!(out.data.len(), n);

        let (lo, hi) = coeffs.split_at(n);
        for k in 0..n {
            let re = lo[k].to_torus_f64();
            let im = hi[k].to_torus_f64();
            let w_re = self.fwd_re[k];
            let w_im = self.fwd_im[k];
            out.data[k] = c64::new(re.mul_add(w_re, -(im * w_im)), re.mul_add(w_im, im * w_re));
        }

        let mut scratch = self.scratch_buffer();
        self.backend.fwd(&mut out.data, PodStack::new(&mut scratch));
    }

    pub fn forward_integer<T: Torus>(&self, coeffs: &[T]) -> FftPoly {
        let mut out = self.alloc_fft_poly();
        self.forward_integer_into(coeffs, &mut out);
        out
    }

    pub fn forward_integer_into<T: Torus>(&self, coeffs: &[T], out: &mut FftPoly) {
        let n = self.fft_size;
        debug_assert_eq!(coeffs.len(), self.poly_degree);
        debug_assert_eq!(out.data.len(), n);

        let (lo, hi) = coeffs.split_at(n);
        for k in 0..n {
            let re = lo[k].to_signed_f64();
            let im = hi[k].to_signed_f64();
            let w_re = self.fwd_re[k];
            let w_im = self.fwd_im[k];
            out.data[k] = c64::new(re.mul_add(w_re, -(im * w_im)), re.mul_add(w_im, im * w_re));
        }

        let mut scratch = self.scratch_buffer();
        self.backend.fwd(&mut out.data, PodStack::new(&mut scratch));
    }

    // ─── Backward Transforms ─────────────────────────────────────────

    pub fn backward_torus<T: Torus>(&self, fourier: &FftPoly) -> Vec<T> {
        let mut out = vec![T::default(); self.poly_degree];
        self.backward_torus_into(fourier, &mut out);
        out
    }

    pub fn backward_torus_into<T: Torus>(&self, fourier: &FftPoly, out: &mut [T]) {
        let n = self.fft_size;
        debug_assert_eq!(fourier.data.len(), n);
        debug_assert_eq!(out.len(), self.poly_degree);

        let mut buf = avec![c64::new(0.0, 0.0); n].into_boxed_slice();
        buf.copy_from_slice(&fourier.data);

        let mut scratch = self.scratch_buffer();
        self.backend.inv(&mut buf, PodStack::new(&mut scratch));

        self.untwist_and_convert(&buf, out);
    }

    /// Inverse transform consuming `fourier` in-place (fastest: no copy).
    pub fn backward_torus_inplace<T: Torus>(&self, fourier: &mut FftPoly, out: &mut [T]) {
        let n = self.fft_size;
        debug_assert_eq!(fourier.data.len(), n);
        debug_assert_eq!(out.len(), self.poly_degree);

        let mut scratch = self.scratch_buffer();
        self.backend
            .inv(&mut fourier.data, PodStack::new(&mut scratch));

        self.untwist_and_convert(&fourier.data, out);
    }

    /// Untwist with FMA, then convert to torus integer.
    ///
    /// Single-pass reads each c64 element once. Separate re/im twist
    /// arrays give stride-1 SIMD loads for the twist factors.
    #[inline(always)]
    fn untwist_and_convert<T: Torus>(&self, buf: &[c64], out: &mut [T]) {
        let n = self.fft_size;
        for k in 0..n {
            let d_re = buf[k].re;
            let d_im = buf[k].im;
            let w_re = self.bwd_re[k];
            let w_im = self.bwd_im[k];
            out[k] = T::from_torus_f64(d_re.mul_add(w_re, -(d_im * w_im)));
            out[k + n] = T::from_torus_f64(d_re.mul_add(w_im, d_im * w_re));
        }
    }

    // ─── Pointwise Operations ────────────────────────────────────────

    pub fn pointwise_mul(&self, a: &FftPoly, b: &FftPoly) -> FftPoly {
        let mut out = self.alloc_fft_poly();
        self.pointwise_mul_into(&mut out, a, b);
        out
    }

    #[inline]
    pub fn pointwise_mul_into(&self, out: &mut FftPoly, a: &FftPoly, b: &FftPoly) {
        let n = self.fft_size;
        for k in 0..n {
            out.data[k] = a.data[k] * b.data[k];
        }
    }

    #[inline]
    pub fn pointwise_mul_accumulate(&self, out: &mut FftPoly, a: &FftPoly, b: &FftPoly) {
        let n = self.fft_size;
        for k in 0..n {
            out.data[k] += a.data[k] * b.data[k];
        }
    }

    // ─── High-level Convolution ──────────────────────────────────────

    pub fn negacyclic_convolution<T: Torus>(&self, a: &[T], b: &[T]) -> Vec<T> {
        let a_fft = self.forward_torus(a);
        let b_fft = self.forward_integer(b);
        let c_fft = self.pointwise_mul(&a_fft, &b_fft);
        self.backward_torus(&c_fft)
    }

    /// Zero-allocation negacyclic convolution using pre-computed key and scratch buffers.
    pub fn negacyclic_convolution_inplace<T: Torus>(
        &self,
        a: &[T],
        b_fft: &FftPoly,
        tmp: &mut FftPoly,
        out: &mut [T],
    ) {
        self.forward_torus_into(a, tmp);
        let n = self.fft_size;
        for k in 0..n {
            tmp.data[k] = tmp.data[k] * b_fft.data[k];
        }
        self.backward_torus_inplace(tmp, out);
    }
}

// ═══════════════════════════════════════════════════════════════════════
//  Testing utilities
// ═══════════════════════════════════════════════════════════════════════

pub fn naive_negacyclic_convolve<T: Torus>(a: &[T], b: &[T]) -> Vec<T> {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut res = vec![T::default(); n];
    for i in 0..n {
        for j in 0..n {
            let prod = a[i].wrapping_mul(b[j]);
            if i + j < n {
                res[i + j] = res[i + j].wrapping_add(prod);
            } else {
                res[i + j - n] = res[i + j - n].wrapping_sub(prod);
            }
        }
    }
    res
}

pub fn naive_negacyclic_convolve_u64(a: &[u64], b: &[u64]) -> Vec<u64> {
    naive_negacyclic_convolve(a, b)
}

// ═══════════════════════════════════════════════════════════════════════
//  Tests
// ═══════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    fn wrapping_distance_u64(a: u64, b: u64) -> u64 {
        let d = a.wrapping_sub(b);
        d.min(d.wrapping_neg())
    }
    fn wrapping_distance_u32(a: u32, b: u32) -> u64 {
        let d = a.wrapping_sub(b);
        d.min(d.wrapping_neg()) as u64
    }
    fn max_err_64(a: &[u64], b: &[u64]) -> u64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| wrapping_distance_u64(x, y))
            .max()
            .unwrap_or(0)
    }
    fn max_err_32(a: &[u32], b: &[u32]) -> u64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| wrapping_distance_u32(x, y))
            .max()
            .unwrap_or(0)
    }

    #[test]
    fn roundtrip_u64() {
        let plan = NegacyclicFftPlan::new(POLY_DEGREE);
        let a: Vec<u64> = (0..POLY_DEGREE).map(|_| fastrand::u64(..)).collect();
        let fft = plan.forward_torus(&a);
        let r: Vec<u64> = plan.backward_torus(&fft);
        assert!(max_err_64(&a, &r) < (1 << 20));
    }
    #[test]
    fn roundtrip_u32() {
        let plan = NegacyclicFftPlan::new(POLY_DEGREE);
        let a: Vec<u32> = (0..POLY_DEGREE).map(|_| fastrand::u32(..)).collect();
        let fft = plan.forward_torus(&a);
        let r: Vec<u32> = plan.backward_torus(&fft);
        assert!(max_err_32(&a, &r) < 4);
    }
    #[test]
    fn small_coeffs_u64() {
        let plan = NegacyclicFftPlan::new(POLY_DEGREE);
        let mut a = vec![0u64; POLY_DEGREE];
        let mut b = vec![0u64; POLY_DEGREE];
        a[0] = 1;
        a[1] = 2;
        a[2] = 3;
        a[3] = 4;
        b[0] = 5;
        b[1] = 6;
        b[2] = 7;
        b[3] = 8;
        assert_eq!(
            plan.negacyclic_convolution(&a, &b),
            naive_negacyclic_convolve(&a, &b)
        );
    }
    #[test]
    fn small_coeffs_u32() {
        let plan = NegacyclicFftPlan::new(POLY_DEGREE);
        let mut a = vec![0u32; POLY_DEGREE];
        let mut b = vec![0u32; POLY_DEGREE];
        a[0] = 1;
        a[1] = 2;
        a[2] = 3;
        a[3] = 4;
        b[0] = 5;
        b[1] = 6;
        b[2] = 7;
        b[3] = 8;
        assert_eq!(
            plan.negacyclic_convolution(&a, &b),
            naive_negacyclic_convolve(&a, &b)
        );
    }
    #[test]
    fn negacyclic_wraparound_u64() {
        let plan = NegacyclicFftPlan::new(POLY_DEGREE);
        let mut a = vec![0u64; POLY_DEGREE];
        let mut b = vec![0u64; POLY_DEGREE];
        a[POLY_DEGREE - 1] = 1;
        b[1] = 1;
        let r: Vec<u64> = plan.negacyclic_convolution(&a, &b);
        assert_eq!(r[0], u64::MAX);
        assert!(r[1..].iter().all(|&x| x == 0));
    }
    #[test]
    fn negacyclic_wraparound_u32() {
        let plan = NegacyclicFftPlan::new(POLY_DEGREE);
        let mut a = vec![0u32; POLY_DEGREE];
        let mut b = vec![0u32; POLY_DEGREE];
        a[POLY_DEGREE - 1] = 1;
        b[1] = 1;
        let r: Vec<u32> = plan.negacyclic_convolution(&a, &b);
        assert_eq!(r[0], u32::MAX);
        assert!(r[1..].iter().all(|&x| x == 0));
    }
    #[test]
    fn binary_key_u64() {
        let plan = NegacyclicFftPlan::new(POLY_DEGREE);
        let a: Vec<u64> = (0..POLY_DEGREE).map(|_| fastrand::u64(..)).collect();
        let b: Vec<u64> = (0..POLY_DEGREE).map(|_| fastrand::u64(0..2)).collect();
        assert!(
            max_err_64(
                &plan.negacyclic_convolution(&a, &b),
                &naive_negacyclic_convolve(&a, &b)
            ) < (1u64 << 25)
        );
    }
    #[test]
    fn binary_key_u32() {
        let plan = NegacyclicFftPlan::new(POLY_DEGREE);
        let a: Vec<u32> = (0..POLY_DEGREE).map(|_| fastrand::u32(..)).collect();
        let b: Vec<u32> = (0..POLY_DEGREE).map(|_| fastrand::u32(0..2)).collect();
        assert!(
            max_err_32(
                &plan.negacyclic_convolution(&a, &b),
                &naive_negacyclic_convolve(&a, &b)
            ) < 4
        );
    }
    #[test]
    fn ternary_key_u64() {
        let plan = NegacyclicFftPlan::new(POLY_DEGREE);
        let a: Vec<u64> = (0..POLY_DEGREE).map(|_| fastrand::u64(..)).collect();
        let b: Vec<u64> = (0..POLY_DEGREE)
            .map(|_| match fastrand::u8(0..3) {
                0 => 0,
                1 => 1,
                _ => u64::MAX,
            })
            .collect();
        assert!(
            max_err_64(
                &plan.negacyclic_convolution(&a, &b),
                &naive_negacyclic_convolve(&a, &b)
            ) < (1u64 << 25)
        );
    }
    #[test]
    fn ternary_key_u32() {
        let plan = NegacyclicFftPlan::new(POLY_DEGREE);
        let a: Vec<u32> = (0..POLY_DEGREE).map(|_| fastrand::u32(..)).collect();
        let b: Vec<u32> = (0..POLY_DEGREE)
            .map(|_| match fastrand::u8(0..3) {
                0 => 0,
                1 => 1,
                _ => u32::MAX,
            })
            .collect();
        assert!(
            max_err_32(
                &plan.negacyclic_convolution(&a, &b),
                &naive_negacyclic_convolve(&a, &b)
            ) < 4
        );
    }
    #[test]
    fn gadget_u64() {
        let plan = NegacyclicFftPlan::new(POLY_DEGREE);
        let a: Vec<u64> = (0..POLY_DEGREE).map(|_| fastrand::u64(..)).collect();
        let b: Vec<u64> = (0..POLY_DEGREE)
            .map(|_| fastrand::i16(-256..256) as i64 as u64)
            .collect();
        assert!(
            max_err_64(
                &plan.negacyclic_convolution(&a, &b),
                &naive_negacyclic_convolve(&a, &b)
            ) < (1u64 << 33)
        );
    }
    #[test]
    fn gadget_u32() {
        let plan = NegacyclicFftPlan::new(POLY_DEGREE);
        let a: Vec<u32> = (0..POLY_DEGREE).map(|_| fastrand::u32(..)).collect();
        let b: Vec<u32> = (0..POLY_DEGREE)
            .map(|_| fastrand::i16(-256..256) as i32 as u32)
            .collect();
        assert!(
            max_err_32(
                &plan.negacyclic_convolution(&a, &b),
                &naive_negacyclic_convolve(&a, &b)
            ) < 128
        );
    }
    #[test]
    fn inplace_u64() {
        let plan = NegacyclicFftPlan::new(POLY_DEGREE);
        let a: Vec<u64> = (0..POLY_DEGREE).map(|_| fastrand::u64(..)).collect();
        let b: Vec<u64> = (0..POLY_DEGREE).map(|_| fastrand::u64(0..2)).collect();
        let r1: Vec<u64> = plan.negacyclic_convolution(&a, &b);
        let b_fft = plan.forward_integer(&b);
        let mut tmp = plan.alloc_fft_poly();
        let mut r2 = vec![0u64; POLY_DEGREE];
        plan.negacyclic_convolution_inplace(&a, &b_fft, &mut tmp, &mut r2);
        assert_eq!(r1, r2);
    }
    #[test]
    fn inplace_u32() {
        let plan = NegacyclicFftPlan::new(POLY_DEGREE);
        let a: Vec<u32> = (0..POLY_DEGREE).map(|_| fastrand::u32(..)).collect();
        let b: Vec<u32> = (0..POLY_DEGREE).map(|_| fastrand::u32(0..2)).collect();
        let r1: Vec<u32> = plan.negacyclic_convolution(&a, &b);
        let b_fft = plan.forward_integer(&b);
        let mut tmp = plan.alloc_fft_poly();
        let mut r2 = vec![0u32; POLY_DEGREE];
        plan.negacyclic_convolution_inplace(&a, &b_fft, &mut tmp, &mut r2);
        assert_eq!(r1, r2);
    }
    #[test]
    fn degree_1024() {
        let plan = NegacyclicFftPlan::new(1024);
        let mut a = vec![0u64; 1024];
        let mut b = vec![0u64; 1024];
        a[1023] = 1;
        b[1] = 1;
        let r: Vec<u64> = plan.negacyclic_convolution(&a, &b);
        assert_eq!(r[0], u64::MAX);
    }
    #[test]
    fn degree_512() {
        let plan = NegacyclicFftPlan::new(512);
        let mut a = vec![0u64; 512];
        let mut b = vec![0u64; 512];
        a[0] = 7;
        b[0] = 11;
        let r: Vec<u64> = plan.negacyclic_convolution(&a, &b);
        assert_eq!(r[0], 77);
    }
    #[test]
    fn degree_4096_u64() {
        let plan = NegacyclicFftPlan::new(4096);
        let mut a = vec![0u64; 4096];
        let mut b = vec![0u64; 4096];
        a[4095] = 1;
        b[1] = 1;
        let r: Vec<u64> = plan.negacyclic_convolution(&a, &b);
        assert_eq!(r[0], u64::MAX);
        assert!(r[1..].iter().all(|&x| x == 0));
    }
    #[test]
    fn degree_4096_u32() {
        let plan = NegacyclicFftPlan::new(4096);
        let mut a = vec![0u32; 4096];
        let mut b = vec![0u32; 4096];
        a[4095] = 1;
        b[1] = 1;
        let r: Vec<u32> = plan.negacyclic_convolution(&a, &b);
        assert_eq!(r[0], u32::MAX);
        assert!(r[1..].iter().all(|&x| x == 0));
    }
    #[test]
    fn degree_4096_binary_key() {
        let n = 4096;
        let plan = NegacyclicFftPlan::new(n);
        let a: Vec<u64> = (0..n).map(|_| fastrand::u64(..)).collect();
        let b: Vec<u64> = (0..n).map(|_| fastrand::u64(0..2)).collect();
        let err = max_err_64(
            &plan.negacyclic_convolution(&a, &b),
            &naive_negacyclic_convolve(&a, &b),
        );
        assert!(err < (1u64 << 26), "error too large: {err}");
    }
    #[test]
    fn mul_accumulate_u64() {
        let plan = NegacyclicFftPlan::new(POLY_DEGREE);
        let a: Vec<u64> = (0..POLY_DEGREE).map(|_| fastrand::u64(..)).collect();
        let b: Vec<u64> = (0..POLY_DEGREE).map(|_| fastrand::u64(0..2)).collect();
        let c: Vec<u64> = (0..POLY_DEGREE).map(|_| fastrand::u64(..)).collect();
        let d: Vec<u64> = (0..POLY_DEGREE).map(|_| fastrand::u64(0..2)).collect();
        let af = plan.forward_torus(&a);
        let bf = plan.forward_integer(&b);
        let cf = plan.forward_torus(&c);
        let df = plan.forward_integer(&d);
        let mut acc = plan.alloc_fft_poly();
        plan.pointwise_mul_into(&mut acc, &af, &bf);
        plan.pointwise_mul_accumulate(&mut acc, &cf, &df);
        let result: Vec<u64> = plan.backward_torus(&acc);
        let ns: Vec<u64> = naive_negacyclic_convolve(&a, &b)
            .iter()
            .zip(&naive_negacyclic_convolve(&c, &d))
            .map(|(&x, &y)| x.wrapping_add(y))
            .collect();
        assert!(max_err_64(&result, &ns) < (1u64 << 26));
    }
}
