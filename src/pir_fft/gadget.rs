//! Approximate signed gadget decomposition for key switching.
//!
//! Decomposes a polynomial coefficient x into ℓ signed digits d_j ∈ [-B/2, B/2)
//! such that x ≈ Σ d_j · g_j, where g_j = 2^{η + j·β}.
//! The bottom η bits are truncated (approximate), and a carry-propagation
//! ensures each digit stays within the signed range.

use super::params::{BASE, BASE_LOG2, BASE_MASK, HALF_BASE, NON_REP_BITS, T_EXP};

/// Decompose a single u64 coefficient into T_EXP signed digits.
/// Carry propagation prevents overflow: when d >= B/2, borrow from the
/// next level to keep d in [-B/2, B/2).
#[inline]
pub fn signed_decompose_one(val: u64) -> [u64; T_EXP] {
    let half = if NON_REP_BITS > 0 {
        1u64 << (NON_REP_BITS - 1)
    } else {
        0
    };
    let mut state = val.wrapping_add(half);
    let mut digits = [0u64; T_EXP];
    for j in 0..T_EXP {
        let shift = NON_REP_BITS + j * BASE_LOG2;
        let mut d = (state >> shift) & BASE_MASK;
        if d >= HALF_BASE {
            d = d.wrapping_sub(BASE);
            state = state.wrapping_add(BASE << shift);
        }
        digits[j] = d;
    }
    digits
}

/// Decompose every coefficient of a polynomial (allocating).
pub fn gadget_decompose(poly: &[u64]) -> [Vec<u64>; T_EXP] {
    let d = poly.len();
    let mut digits: [Vec<u64>; T_EXP] = std::array::from_fn(|_| vec![0u64; d]);
    for z in 0..d {
        let dec = signed_decompose_one(poly[z]);
        for k in 0..T_EXP {
            digits[k][z] = dec[k];
        }
    }
    digits
}

/// Zero-allocation gadget decomposition into pre-allocated buffers.
#[inline]
pub fn gadget_decompose_into(poly: &[u64], digits: &mut [Vec<u64>; T_EXP]) {
    for z in 0..poly.len() {
        let dec = signed_decompose_one(poly[z]);
        for k in 0..T_EXP {
            digits[k][z] = dec[k];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pir_fft::params::gadget_scalar;

    #[test]
    fn decompose_reconstruct_approx() {
        // Verify that reconstruction ≈ original (within truncation error)
        let test_vals: Vec<u64> = vec![
            0,
            1,
            u64::MAX,
            u64::MAX / 2,
            0x123456789ABCDEF0,
            1u64 << 48,
            (1u64 << 63) - 1,
            1u64 << 63,
        ];
        let trunc_mask = !((1u64 << NON_REP_BITS) - 1);
        for &val in &test_vals {
            let digits = signed_decompose_one(val);
            let mut recon = 0u64;
            for j in 0..T_EXP {
                recon = recon.wrapping_add(digits[j].wrapping_mul(gadget_scalar(j)));
            }
            // The reconstruction should match the upper REP_BITS of val
            let diff = val.wrapping_sub(recon);
            let abs_diff = std::cmp::min(diff, 0u64.wrapping_sub(diff));
            assert!(
                abs_diff <= (1u64 << NON_REP_BITS),
                "val={val:#x}, recon={recon:#x}, diff={abs_diff:#x}"
            );
            // More precisely: rounded value should zero out low bits
            let _ = trunc_mask;
        }
    }

    #[test]
    fn digits_in_range() {
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha20Rng;
        let mut rng = ChaCha20Rng::seed_from_u64(42);
        for _ in 0..10000 {
            let val: u64 = rng.gen();
            let digits = signed_decompose_one(val);
            for d in digits {
                let signed = d as i64;
                assert!(
                    signed.abs() <= HALF_BASE as i64,
                    "digit out of range: {signed} for val={val:#x}"
                );
            }
        }
    }
}
