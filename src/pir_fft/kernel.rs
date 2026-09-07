//! AVX-512 matrix-vector multiplication kernel for q = 2^64.
//!
//! Computes `c[j] = Σ_k a[k] * b_t[j * b_rows + k] (mod 2^64)`.
//!
//! Uses the hi/lo 32-bit split technique:
//!   a = a_hi·2^32 + a_lo
//!   a*b = a_lo*b + (a_hi*b) << 32    (mod 2^64)
//!
//! This avoids the need for 64×64→128 multiplication while staying
//! within AVX-512's native `_mm512_mul_epu32` (32×32→64) instruction.
//! No Barrett reduction or CRT — wrapping u64 handles mod 2^64 naturally.

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
use std::arch::x86_64::*;

/// Trait for loading database elements into AVX-512 registers.
/// Supports u8, u16, u32 element types with zero-extension to 64-bit lanes.
#[cfg(target_feature = "avx512f")]
pub trait ToM512i {
    fn to_m512i(self) -> __m512i;
}

#[cfg(target_feature = "avx512f")]
mod m512_impl {
    use super::*;

    impl ToM512i for *const u8 {
        #[inline(always)]
        fn to_m512i(self) -> __m512i {
            unsafe {
                let x = _mm_loadl_epi64(self as *const _);
                _mm512_cvtepu8_epi64(x)
            }
        }
    }

    impl ToM512i for *const u16 {
        #[inline(always)]
        fn to_m512i(self) -> __m512i {
            unsafe { _mm512_cvtepu16_epi64(_mm_loadu_si128(self as *const _)) }
        }
    }

    impl ToM512i for *const u32 {
        #[inline(always)]
        fn to_m512i(self) -> __m512i {
            unsafe { _mm512_cvtepu32_epi64(_mm256_loadu_si256(self as *const _)) }
        }
    }
}

#[cfg(target_feature = "avx512f")]
/// 64-bit aligned array for AVX-512 store operations.
#[repr(C)]
#[repr(align(64))]
struct Aligned8([u64; 8]);

/// AVX-512 matrix-vector product: c[j] += Σ_k a[k] * b_t[j*b_rows + k]  (mod 2^64).
///
/// - `c`: output vector of length `b_cols`, accumulates results
/// - `a`: query vector of length `a_elems`
/// - `b_t`: transposed database, stored column-major: b_t[j * b_rows + k]
/// - `a_elems == b_rows`: inner dimension
/// - `b_cols`: number of output elements
///
/// The hi/lo split computes a_lo*b + (a_hi*b)<<32 to avoid 64-bit overflow
/// in intermediate SIMD lanes, then reduces across 8 lanes with wrapping add.
#[cfg(target_feature = "avx512f")]
pub fn dot_product_avx512_u64<T: Copy>(
    c: &mut [u64],
    a: &[u64],
    a_elems: usize,
    b_t: &[T],
    b_rows: usize,
    b_cols: usize,
) where
    *const T: ToM512i,
{
    assert_eq!(a_elems, b_rows);
    assert!(a.len() >= a_elems);
    assert!(c.len() >= b_cols);

    let mut simd_width = 8usize;
    while simd_width > a_elems && simd_width > 1 {
        simd_width /= 2;
    }

    let full_chunks = a_elems / simd_width;
    let chunk_size = 8192usize.min(full_chunks);
    let num_chunks = if chunk_size > 0 {
        full_chunks / chunk_size
    } else {
        0
    };

    unsafe {
        let b_ptr = b_t.as_ptr();

        for k_outer in 0..num_chunks {
            for j in 0..b_cols {
                let mut sum_lo = _mm512_setzero_si512();
                let mut sum_hi = _mm512_setzero_si512();

                for k_inner in 0..chunk_size {
                    let k = simd_width * (k_outer * chunk_size + k_inner);
                    let b_simd = b_ptr.add(j * b_rows + k).to_m512i();
                    let a_simd = _mm512_loadu_si512(a.as_ptr().add(k) as *const _);

                    let a_lo = a_simd;
                    let a_hi = _mm512_srli_epi64(a_simd, 32);

                    sum_lo = _mm512_add_epi64(sum_lo, _mm512_mul_epu32(a_lo, b_simd));
                    sum_hi = _mm512_add_epi64(sum_hi, _mm512_mul_epu32(a_hi, b_simd));
                }

                let mut vals_lo = Aligned8([0u64; 8]);
                let mut vals_hi = Aligned8([0u64; 8]);
                _mm512_store_si512(vals_lo.0.as_mut_ptr() as *mut _, sum_lo);
                _mm512_store_si512(vals_hi.0.as_mut_ptr() as *mut _, sum_hi);

                let res_lo: u64 = vals_lo.0.iter().copied().fold(0u64, u64::wrapping_add);
                let res_hi: u64 = vals_hi.0.iter().copied().fold(0u64, u64::wrapping_add);

                c[j] = c[j].wrapping_add(res_lo).wrapping_add(res_hi << 32);
            }
        }
    }
}

/// 8-lane horizontal sum (wrapping u64).
#[cfg(target_feature = "avx512f")]
#[inline(always)]
unsafe fn hsum_epi64(v: __m512i) -> u64 {
    let hi = _mm512_extracti64x4_epi64(v, 1);
    let lo = _mm512_castsi512_si256(v);
    let s256 = _mm256_add_epi64(lo, hi);
    let hi128 = _mm256_extracti128_si256(s256, 1);
    let lo128 = _mm256_castsi256_si128(s256);
    let s128 = _mm_add_epi64(lo128, hi128);
    let hi64 = _mm_unpackhi_epi64(s128, s128);
    let s64 = _mm_add_epi64(s128, hi64);
    _mm_cvtsi128_si64(s64) as u64
}

/// Optimized AVX-512 matrix-vector product with column tiling and native 64-bit multiply.
///
/// Uses `_mm512_mullo_epi64` (AVX-512DQ) for direct 64×64→64 multiply, eliminating
/// the hi/lo split. 8-column tiling provides enough independent accumulator chains
/// to hide the mullo latency (~15 cycles) while saturating the multiply throughput.
#[cfg(target_feature = "avx512f")]
pub fn dot_product_avx512_u64_v2<T: Copy>(
    c: &mut [u64],
    a: &[u64],
    a_elems: usize,
    b_t: &[T],
    b_rows: usize,
    b_cols: usize,
) where
    *const T: ToM512i,
{
    assert_eq!(a_elems, b_rows);
    assert!(a.len() >= a_elems);
    assert!(c.len() >= b_cols);

    const SIMD: usize = 8;
    let full_iters = a_elems / SIMD;
    const TILE: usize = 8;
    let j_tiles = b_cols / TILE;

    unsafe {
        let b_ptr = b_t.as_ptr();
        let a_ptr = a.as_ptr();

        for jt in 0..j_tiles {
            let j0 = jt * TILE;
            let mut s0 = _mm512_setzero_si512();
            let mut s1 = _mm512_setzero_si512();
            let mut s2 = _mm512_setzero_si512();
            let mut s3 = _mm512_setzero_si512();
            let mut s4 = _mm512_setzero_si512();
            let mut s5 = _mm512_setzero_si512();
            let mut s6 = _mm512_setzero_si512();
            let mut s7 = _mm512_setzero_si512();

            for ki in 0..full_iters {
                let k = ki * SIMD;
                let av = _mm512_loadu_si512(a_ptr.add(k) as *const _);

                let b0 = b_ptr.add((j0 + 0) * b_rows + k).to_m512i();
                let b1 = b_ptr.add((j0 + 1) * b_rows + k).to_m512i();
                let b2 = b_ptr.add((j0 + 2) * b_rows + k).to_m512i();
                let b3 = b_ptr.add((j0 + 3) * b_rows + k).to_m512i();
                let b4 = b_ptr.add((j0 + 4) * b_rows + k).to_m512i();
                let b5 = b_ptr.add((j0 + 5) * b_rows + k).to_m512i();
                let b6 = b_ptr.add((j0 + 6) * b_rows + k).to_m512i();
                let b7 = b_ptr.add((j0 + 7) * b_rows + k).to_m512i();

                s0 = _mm512_add_epi64(s0, _mm512_mullo_epi64(av, b0));
                s1 = _mm512_add_epi64(s1, _mm512_mullo_epi64(av, b1));
                s2 = _mm512_add_epi64(s2, _mm512_mullo_epi64(av, b2));
                s3 = _mm512_add_epi64(s3, _mm512_mullo_epi64(av, b3));
                s4 = _mm512_add_epi64(s4, _mm512_mullo_epi64(av, b4));
                s5 = _mm512_add_epi64(s5, _mm512_mullo_epi64(av, b5));
                s6 = _mm512_add_epi64(s6, _mm512_mullo_epi64(av, b6));
                s7 = _mm512_add_epi64(s7, _mm512_mullo_epi64(av, b7));
            }

            c[j0 + 0] = c[j0 + 0].wrapping_add(hsum_epi64(s0));
            c[j0 + 1] = c[j0 + 1].wrapping_add(hsum_epi64(s1));
            c[j0 + 2] = c[j0 + 2].wrapping_add(hsum_epi64(s2));
            c[j0 + 3] = c[j0 + 3].wrapping_add(hsum_epi64(s3));
            c[j0 + 4] = c[j0 + 4].wrapping_add(hsum_epi64(s4));
            c[j0 + 5] = c[j0 + 5].wrapping_add(hsum_epi64(s5));
            c[j0 + 6] = c[j0 + 6].wrapping_add(hsum_epi64(s6));
            c[j0 + 7] = c[j0 + 7].wrapping_add(hsum_epi64(s7));
        }

        for j in (j_tiles * TILE)..b_cols {
            let mut s = _mm512_setzero_si512();
            for ki in 0..full_iters {
                let k = ki * SIMD;
                let av = _mm512_loadu_si512(a_ptr.add(k) as *const _);
                let bv = b_ptr.add(j * b_rows + k).to_m512i();
                s = _mm512_add_epi64(s, _mm512_mullo_epi64(av, bv));
            }
            c[j] = c[j].wrapping_add(hsum_epi64(s));
        }
    }
}

/// Scalar fallback for testing: `c[j] = Σ_k a[k] * b_t[j*b_rows + k] (mod 2^64)`.
pub fn dot_product_scalar_u64(
    c: &mut [u64],
    a: &[u64],
    a_elems: usize,
    b_t: &[u16],
    b_rows: usize,
    b_cols: usize,
) {
    assert_eq!(a_elems, b_rows);
    for j in 0..b_cols {
        let mut acc = 0u64;
        for k in 0..a_elems {
            acc = acc.wrapping_add((b_t[j * b_rows + k] as u64).wrapping_mul(a[k]));
        }
        c[j] = c[j].wrapping_add(acc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn avx512_matches_scalar_u16() {
        let mut rng = ChaCha20Rng::seed_from_u64(42);
        let a_elems = 4096;
        let b_cols = 16;
        let b_rows = a_elems;

        let a: Vec<u64> = (0..a_elems).map(|_| rng.gen()).collect();
        let b_t: Vec<u16> = (0..b_rows * b_cols).map(|_| rng.gen()).collect();

        let mut c_scalar = vec![0u64; b_cols];
        dot_product_scalar_u64(&mut c_scalar, &a, a_elems, &b_t, b_rows, b_cols);

        let mut c_avx = vec![0u64; b_cols];
        dot_product_avx512_u64(&mut c_avx, &a, a_elems, &b_t, b_rows, b_cols);

        for j in 0..b_cols {
            assert_eq!(
                c_scalar[j], c_avx[j],
                "Mismatch at col {j}: scalar={:#x}, avx={:#x}",
                c_scalar[j], c_avx[j]
            );
        }
    }

    #[test]
    fn avx512_matches_scalar_u8() {
        let mut rng = ChaCha20Rng::seed_from_u64(77);
        let a_elems = 2048;
        let b_cols = 8;
        let b_rows = a_elems;

        let a: Vec<u64> = (0..a_elems).map(|_| rng.gen()).collect();
        let b_t_u8: Vec<u8> = (0..b_rows * b_cols).map(|_| rng.gen()).collect();
        // Also create u16 version for scalar reference
        let b_t_u16: Vec<u16> = b_t_u8.iter().map(|&x| x as u16).collect();

        let mut c_scalar = vec![0u64; b_cols];
        dot_product_scalar_u64(&mut c_scalar, &a, a_elems, &b_t_u16, b_rows, b_cols);

        let mut c_avx = vec![0u64; b_cols];
        dot_product_avx512_u64(&mut c_avx, &a, a_elems, &b_t_u8, b_rows, b_cols);

        for j in 0..b_cols {
            assert_eq!(
                c_scalar[j], c_avx[j],
                "Mismatch at col {j}: scalar={:#x}, avx={:#x}",
                c_scalar[j], c_avx[j]
            );
        }
    }

    #[test]
    fn v2_matches_scalar_u16() {
        let mut rng = ChaCha20Rng::seed_from_u64(123);
        let a_elems = 4096;
        let b_cols = 131; // non-multiple of 8 to test remainder
        let b_rows = a_elems;

        let a: Vec<u64> = (0..a_elems).map(|_| rng.gen()).collect();
        let b_t: Vec<u16> = (0..b_rows * b_cols).map(|_| rng.gen()).collect();

        let mut c_scalar = vec![0u64; b_cols];
        dot_product_scalar_u64(&mut c_scalar, &a, a_elems, &b_t, b_rows, b_cols);

        let mut c_v2 = vec![0u64; b_cols];
        dot_product_avx512_u64_v2(&mut c_v2, &a, a_elems, &b_t, b_rows, b_cols);

        for j in 0..b_cols {
            assert_eq!(
                c_scalar[j], c_v2[j],
                "V2 mismatch at col {j}: scalar={:#x}, v2={:#x}",
                c_scalar[j], c_v2[j]
            );
        }
    }

    #[test]
    fn v2_matches_v1() {
        let mut rng = ChaCha20Rng::seed_from_u64(456);
        let a_elems = 2048;
        let b_cols = 256;
        let b_rows = a_elems;

        let a: Vec<u64> = (0..a_elems).map(|_| rng.gen()).collect();
        let b_t: Vec<u16> = (0..b_rows * b_cols).map(|_| rng.gen()).collect();

        let mut c_v1 = vec![0u64; b_cols];
        dot_product_avx512_u64(&mut c_v1, &a, a_elems, &b_t, b_rows, b_cols);

        let mut c_v2 = vec![0u64; b_cols];
        dot_product_avx512_u64_v2(&mut c_v2, &a, a_elems, &b_t, b_rows, b_cols);

        for j in 0..b_cols {
            assert_eq!(
                c_v1[j], c_v2[j],
                "V1 vs V2 mismatch at col {j}: v1={:#x}, v2={:#x}",
                c_v1[j], c_v2[j]
            );
        }
    }

    #[test]
    fn accumulate_mode() {
        let mut rng = ChaCha20Rng::seed_from_u64(99);
        let a_elems = 512;
        let b_cols = 4;
        let b_rows = a_elems;

        let a: Vec<u64> = (0..a_elems).map(|_| rng.gen()).collect();
        let b_t: Vec<u16> = (0..b_rows * b_cols).map(|_| rng.gen()).collect();

        let mut c = vec![0u64; b_cols];
        dot_product_avx512_u64(&mut c, &a, a_elems, &b_t, b_rows, b_cols);
        let first = c.clone();

        // Calling again should accumulate (c += ...)
        dot_product_avx512_u64(&mut c, &a, a_elems, &b_t, b_rows, b_cols);
        for j in 0..b_cols {
            assert_eq!(
                c[j],
                first[j].wrapping_add(first[j]),
                "Accumulate failed at col {j}"
            );
        }
    }
}
