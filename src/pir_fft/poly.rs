//! Polynomial arithmetic in `Z_{2^64}[X]/(X^D + 1)`.
//!
//! All operations use wrapping u64 arithmetic — no modular reduction needed.

use super::params::D;

// ── Element-wise operations ──

/// `acc[i] += b[i]` with wrapping arithmetic.
#[inline]
pub fn poly_add_inplace(a: &mut [u64], b: &[u64]) {
    debug_assert_eq!(a.len(), b.len());
    for (x, &y) in a.iter_mut().zip(b) {
        *x = x.wrapping_add(y);
    }
}

/// `acc[i] -= b[i]` with wrapping arithmetic.
#[inline]
pub fn poly_sub_inplace(a: &mut [u64], b: &[u64]) {
    debug_assert_eq!(a.len(), b.len());
    for (x, &y) in a.iter_mut().zip(b) {
        *x = x.wrapping_sub(y);
    }
}

/// Returns -a (coefficient-wise negation).
#[inline]
pub fn poly_neg(a: &[u64]) -> Vec<u64> {
    a.iter().map(|&x| 0u64.wrapping_sub(x)).collect()
}

/// Returns a * scalar (coefficient-wise).
#[inline]
pub fn poly_scalar_mul(a: &[u64], scalar: u64) -> Vec<u64> {
    a.iter().map(|&x| x.wrapping_mul(scalar)).collect()
}

/// Coefficient-wise multiply-accumulate: `acc[i] += a[i] * b[i]`.
#[inline]
pub fn poly_coeff_mul_acc(acc: &mut [u64], a: &[u64], b: &[u64]) {
    debug_assert_eq!(acc.len(), a.len());
    debug_assert_eq!(acc.len(), b.len());
    for i in 0..acc.len() {
        acc[i] = acc[i].wrapping_add(a[i].wrapping_mul(b[i]));
    }
}

// ── Monomial / automorphism operations ──

/// Fused `X^k` polynomial accumulation in `Z[X]/(X^D+1)`.
///
/// Uses explicit AVX-512 when available for maximum throughput.
/// Falls back to auto-vectorizable scalar loops otherwise.
#[inline]
pub fn mono_mul_add_inplace(acc: &mut [u64], poly: &[u64], k: usize) {
    let d = poly.len();
    let r = k % d;
    let negate = (k / d) % 2 == 1;

    #[cfg(target_feature = "avx512f")]
    {
        use std::arch::x86_64::*;
        unsafe {
            let acc_ptr = acc.as_mut_ptr();
            let poly_ptr = poly.as_ptr();
            let seg1_len = d - r;
            let seg1_chunks = seg1_len / 8;
            let seg2_chunks = r / 8;

            if !negate {
                // Segment 1: acc[r..r+seg1_len] += poly[0..seg1_len]
                for c in 0..seg1_chunks {
                    let i = c * 8;
                    let av = _mm512_loadu_si512(acc_ptr.add(r + i) as *const _);
                    let pv = _mm512_loadu_si512(poly_ptr.add(i) as *const _);
                    _mm512_storeu_si512(acc_ptr.add(r + i) as *mut _, _mm512_add_epi64(av, pv));
                }
                for i in seg1_chunks * 8..seg1_len {
                    *acc_ptr.add(r + i) = (*acc_ptr.add(r + i)).wrapping_add(*poly_ptr.add(i));
                }
                // Segment 2: acc[0..r] -= poly[seg1_len..d]
                for c in 0..seg2_chunks {
                    let i = c * 8;
                    let av = _mm512_loadu_si512(acc_ptr.add(i) as *const _);
                    let pv = _mm512_loadu_si512(poly_ptr.add(seg1_len + i) as *const _);
                    _mm512_storeu_si512(acc_ptr.add(i) as *mut _, _mm512_sub_epi64(av, pv));
                }
                for i in seg2_chunks * 8..r {
                    *acc_ptr.add(i) = (*acc_ptr.add(i)).wrapping_sub(*poly_ptr.add(seg1_len + i));
                }
            } else {
                // Segment 1: acc[r..r+seg1_len] -= poly[0..seg1_len]
                for c in 0..seg1_chunks {
                    let i = c * 8;
                    let av = _mm512_loadu_si512(acc_ptr.add(r + i) as *const _);
                    let pv = _mm512_loadu_si512(poly_ptr.add(i) as *const _);
                    _mm512_storeu_si512(acc_ptr.add(r + i) as *mut _, _mm512_sub_epi64(av, pv));
                }
                for i in seg1_chunks * 8..seg1_len {
                    *acc_ptr.add(r + i) = (*acc_ptr.add(r + i)).wrapping_sub(*poly_ptr.add(i));
                }
                // Segment 2: acc[0..r] += poly[seg1_len..d]
                for c in 0..seg2_chunks {
                    let i = c * 8;
                    let av = _mm512_loadu_si512(acc_ptr.add(i) as *const _);
                    let pv = _mm512_loadu_si512(poly_ptr.add(seg1_len + i) as *const _);
                    _mm512_storeu_si512(acc_ptr.add(i) as *mut _, _mm512_add_epi64(av, pv));
                }
                for i in seg2_chunks * 8..r {
                    *acc_ptr.add(i) = (*acc_ptr.add(i)).wrapping_add(*poly_ptr.add(seg1_len + i));
                }
            }
        }
        return;
    }

    #[cfg(not(target_feature = "avx512f"))]
    {
        let (p_lo, p_hi) = poly.split_at(d - r);
        if !negate {
            for (a, &p) in acc[r..].iter_mut().zip(p_lo) {
                *a = a.wrapping_add(p);
            }
            for (a, &p) in acc[..r].iter_mut().zip(p_hi) {
                *a = a.wrapping_sub(p);
            }
        } else {
            for (a, &p) in acc[r..].iter_mut().zip(p_lo) {
                *a = a.wrapping_sub(p);
            }
            for (a, &p) in acc[..r].iter_mut().zip(p_hi) {
                *a = a.wrapping_add(p);
            }
        }
    }
}

/// Galois automorphism `X → X^k` in `Z_{2^64}[X]/(X^D+1)`.
/// Allocating version.
pub fn automorph(poly: &[u64], k: usize) -> Vec<u64> {
    let mut res = vec![0u64; poly.len()];
    automorph_into(poly, k, &mut res);
    res
}

/// Zero-allocation Galois automorphism `X → X^k` in `Z_{2^64}[X]/(X^D+1)`.
/// Uses compile-time constant D for bitwise optimization (D must be power of 2).
#[inline]
pub fn automorph_into(poly: &[u64], k: usize, out: &mut [u64]) {
    const D_MASK: usize = D - 1;
    const D_LOG2: usize = D.trailing_zeros() as usize;
    for i in 0..D {
        let target = i * k;
        let rem = target & D_MASK;
        let negate = (target >> D_LOG2) & 1;
        out[rem] = if negate == 0 {
            poly[i]
        } else {
            0u64.wrapping_sub(poly[i])
        };
    }
}

/// Pre-computed automorphism permutation table.
/// Stores (target_index, should_negate) for each source index.
pub struct AutomorphPerm {
    pub idx: Vec<u16>,
    pub neg: Vec<u8>,
}

impl AutomorphPerm {
    pub fn new(k: usize) -> Self {
        const D_MASK: usize = D - 1;
        const D_LOG2: usize = D.trailing_zeros() as usize;
        let mut idx = vec![0u16; D];
        let mut neg = vec![0u8; D];
        for i in 0..D {
            let target = i * k;
            idx[i] = (target & D_MASK) as u16;
            neg[i] = ((target >> D_LOG2) & 1) as u8;
        }
        AutomorphPerm { idx, neg }
    }

    /// Apply pre-computed automorphism. Avoids all runtime arithmetic.
    #[inline]
    pub fn apply(&self, poly: &[u64], out: &mut [u64]) {
        for i in 0..D {
            let rem = self.idx[i] as usize;
            let val = unsafe { *poly.get_unchecked(i) };
            unsafe {
                *out.get_unchecked_mut(rem) = if *self.neg.get_unchecked(i) == 0 {
                    val
                } else {
                    0u64.wrapping_sub(val)
                };
            }
        }
    }
}

// ── Encoding / decoding ──

/// Encode plaintext m ∈ [0, p) into upper bits of u64.
#[inline]
pub fn encode(m: u64, delta: u64) -> u64 {
    m.wrapping_mul(delta)
}

/// Decode plaintext from RLWE decryption result.
#[inline]
pub fn decode(mu: u64, delta: u64, p: u64) -> u64 {
    mu.wrapping_add(delta >> 1) / delta % p
}

/// Encode a vector of plaintexts.
pub fn encode_vec(ms: &[u64], delta: u64) -> Vec<u64> {
    ms.iter().map(|&m| encode(m, delta)).collect()
}

/// Decode a vector of ciphertext coefficients.
pub fn decode_vec(mus: &[u64], delta: u64, p: u64) -> Vec<u64> {
    mus.iter().map(|&mu| decode(mu, delta, p)).collect()
}

// ── Negacyclic permutation helpers ──

/// Apply the negacyclic permutation σ that maps `coeff[i]` to its output index.
/// Used in ring-packing preprocessing. The permutation for `Z_{2^64}[X]/(X^D+1)`
/// is σ(i) = (2*D - 1)^i mod (2*D) when working with group (Z/(2D))^*.
pub fn negacyclic_perm(n: usize) -> Vec<usize> {
    let g = 2 * n - 1;
    let m = 2 * n;
    let mut perm = Vec::with_capacity(n);
    let mut val = 1usize;
    for _ in 0..n {
        perm.push(val);
        val = (val * g) % m;
    }
    perm
}

/// Compute powers of the generator g = 2D-1 in Z/(2D).
pub fn gen_powers(d: usize, count: usize) -> Vec<usize> {
    let g = 2 * d - 1;
    let m = 2 * d;
    let mut pows = Vec::with_capacity(count);
    let mut val = 1usize;
    for _ in 0..count {
        pows.push(val);
        val = (val * g) % m;
    }
    pows
}

/// Compute g^{-i} mod 2D for i = 0..count.
pub fn gen_inv_powers(d: usize, count: usize) -> Vec<usize> {
    let g = 2 * d - 1;
    let m = 2 * d;
    // g^{-1} mod m: since g = 2D-1, g^2 = (2D-1)^2 = 4D^2 - 4D + 1 ≡ 1 (mod 2D)
    // so g^{-1} = g itself.
    let g_inv = g;
    let mut pows = Vec::with_capacity(count);
    let mut val = 1usize;
    for _ in 0..count {
        pows.push(val);
        val = (val * g_inv) % m;
    }
    pows
}

/// Allocate a zero polynomial of degree < D.
#[inline]
pub fn zero_poly() -> Vec<u64> {
    vec![0u64; D]
}
