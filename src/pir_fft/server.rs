//! NTPIR server-side computation for q = 2^64.
//!
//! Implements hint generation, LWE preprocessing for packing, rescaling,
//! base-31 decomposition, and the two-layer server computation.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
use std::arch::x86_64::*;

#[cfg(target_feature = "avx512f")]
use super::kernel::{dot_product_avx512_u64_v2, ToM512i};
use super::params::*;

// ═══════════════════════════════════════════════════════════════════════════
//  Modulus rescaling for q = 2^64
// ═══════════════════════════════════════════════════════════════════════════

/// Rescale a value from q_in to q_out = 2^64.
///
/// Computes ⌊a · 2^64 / q_in⌉ mod 2^64.
/// Used by client to recover ciphertext from compressed form.
#[inline]
pub fn rescale_to_u64(a: u64, q_in: u64) -> u64 {
    let q_in_i64 = q_in as i64;
    let mut signed = a as i64;
    if signed >= q_in_i64 / 2 {
        signed -= q_in_i64;
    }
    let val = (signed as i128) << 64;
    let half = (q_in as i128) / 2;
    let sign: i128 = if signed >= 0 { 1 } else { -1 };
    let rounded = (val + sign * half) / (q_in as i128);
    rounded as u64
}

// ═══════════════════════════════════════════════════════════════════════════
//  Negacyclic permutation (for converting LWE a-vector format)
// ═══════════════════════════════════════════════════════════════════════════

/// Apply the negacyclic permutation σ to `a[0], a[1], ..., a[n-1]`.
///
/// Under q = 2^64, negation is wrapping: -x = 0u64.wrapping_sub(x).
pub fn negacyclic_perm_u64(a: &[u64], shift: usize) -> Vec<u64> {
    let n = a.len();
    let mut out = vec![0u64; n];
    for i in 0..=shift {
        out[i] = a[shift - i];
    }
    for i in shift + 1..n {
        out[i] = 0u64.wrapping_sub(a[n - (i - shift)]);
    }
    out
}

#[cfg(any(test, not(target_feature = "avx512f")))]
fn decompose_s4_base31_scalar(
    packed: &[Vec<u64>],
    coeff_count: usize,
    num_groups: usize,
) -> Vec<u8> {
    assert_eq!(packed.len(), num_groups);
    assert!(packed
        .iter()
        .all(|ciphertext| ciphertext.len() >= coeff_count));
    assert!(P_SPP.pow(TAU as u32) >= Q_DECOMPOSE);

    let mut output = vec![0_u8; coeff_count * TAU * num_groups];
    for (group, ciphertext) in packed.iter().enumerate() {
        for (coefficient, &value) in ciphertext[..coeff_count].iter().enumerate() {
            let mut reduced = super::ntru::ntru_rescale_for_decompose(value, Q_DECOMPOSE);
            for digit in 0..TAU {
                output[(coefficient * TAU + digit) * num_groups + group] = (reduced % P_SPP) as u8;
                reduced /= P_SPP;
            }
            assert_eq!(reduced, 0);
        }
    }
    output
}

#[cfg(target_feature = "avx512f")]
fn decompose_s4_base31_avx512(
    packed: &[Vec<u64>],
    coeff_count: usize,
    num_groups: usize,
) -> Vec<u8> {
    assert_eq!(packed.len(), num_groups);
    assert!(packed
        .iter()
        .all(|ciphertext| ciphertext.len() >= coeff_count));
    assert!(P_SPP.pow(TAU as u32) >= Q_DECOMPOSE);

    const SHIFT: u32 = 64 - Q_DECOMPOSE_BITS as u32;
    let half = 1_u64 << (SHIFT - 1);
    let total = coeff_count * num_groups;

    // Rescale eight torus coefficients at a time.  The signed rounding rule
    // is identical to ntru_rescale_for_decompose: add half for nonnegative
    // inputs and subtract half for negative inputs before the logical shift.
    let mut rescaled = vec![0_u32; total];
    unsafe {
        let zero = _mm512_setzero_si512();
        let half_vector = _mm512_set1_epi64(half as i64);
        for (group, ciphertext) in packed.iter().enumerate() {
            let base = group * coeff_count;
            let full = coeff_count / 8;
            for chunk in 0..full {
                let coefficient = chunk * 8;
                let value =
                    _mm512_loadu_si512(ciphertext.as_ptr().add(coefficient) as *const __m512i);
                let negative = _mm512_cmp_epi64_mask::<{ _MM_CMPINT_LT }>(value, zero);
                let rounded_positive = _mm512_add_epi64(value, half_vector);
                let rounded_negative = _mm512_sub_epi64(value, half_vector);
                let rounded = _mm512_mask_blend_epi64(negative, rounded_positive, rounded_negative);
                let reduced = _mm512_srli_epi64::<{ SHIFT }>(rounded);
                let reduced_u32 = _mm512_cvtepi64_epi32(reduced);
                _mm256_storeu_si256(
                    rescaled.as_mut_ptr().add(base + coefficient) as *mut __m256i,
                    reduced_u32,
                );
            }
            for coefficient in (full * 8)..coeff_count {
                rescaled[base + coefficient] =
                    super::ntru::ntru_rescale_for_decompose(ciphertext[coefficient], Q_DECOMPOSE)
                        as u32;
            }
        }
    }

    // Transpose to coefficient-major order so that all groups belonging to
    // one output row are contiguous during digit extraction.
    let mut transposed = vec![0_u32; total];
    let tile = 32_usize;
    if num_groups % tile == 0 && coeff_count % tile == 0 {
        for group_outer in (0..num_groups).step_by(tile) {
            for coefficient_outer in (0..coeff_count).step_by(tile) {
                for group in group_outer..group_outer + tile {
                    for coefficient in coefficient_outer..coefficient_outer + tile {
                        unsafe {
                            *transposed.get_unchecked_mut(coefficient * num_groups + group) =
                                *rescaled.get_unchecked(group * coeff_count + coefficient);
                        }
                    }
                }
            }
        }
    } else {
        for group in 0..num_groups {
            for coefficient in 0..coeff_count {
                transposed[coefficient * num_groups + group] =
                    rescaled[group * coeff_count + coefficient];
            }
        }
    }
    drop(rescaled);

    // Extract one digit row at a time.  Division is exact integer division
    // by the constant P_SPP; contiguous rows allow LLVM to vectorize it.
    let mut output = vec![0_u8; coeff_count * TAU * num_groups];
    for coefficient in 0..coeff_count {
        let row_start = coefficient * num_groups;
        let reduced_row = &mut transposed[row_start..row_start + num_groups];
        for digit in 0..TAU {
            let output_start = (coefficient * TAU + digit) * num_groups;
            let output_row = &mut output[output_start..output_start + num_groups];
            for (reduced, output_digit) in reduced_row.iter_mut().zip(output_row) {
                let quotient = *reduced / P_SPP as u32;
                *output_digit = (*reduced - quotient * P_SPP as u32) as u8;
                *reduced = quotient;
            }
        }
        debug_assert!(reduced_row.iter().all(|&value| value == 0));
    }
    output
}

/// Rescale NTRU ciphertext coefficients to Q_DECOMPOSE and decompose them
/// into TAU base-31 digits.
///
/// The output entry for coefficient `j`, digit `k`, and ciphertext `g` is
/// stored at `((j * TAU + k) * num_groups + g)`.
pub fn decompose_s4_base31(packed: &[Vec<u64>], coeff_count: usize, num_groups: usize) -> Vec<u8> {
    #[cfg(target_feature = "avx512f")]
    {
        decompose_s4_base31_avx512(packed, coeff_count, num_groups)
    }
    #[cfg(not(target_feature = "avx512f"))]
    {
        decompose_s4_base31_scalar(packed, coeff_count, num_groups)
    }
}

/// Reconstruct one Q_DECOMPOSE coefficient from TAU base-31 digits.
pub fn reconstruct_s4_base31(digits: &[u8]) -> u64 {
    assert_eq!(digits.len(), TAU);
    let mut value = 0_u64;
    let mut radix = 1_u64;
    for &digit in digits {
        assert!((digit as u64) < P_SPP);
        value = (value + digit as u64 * radix) % Q_DECOMPOSE;
        radix *= P_SPP;
    }
    value
}

// ═══════════════════════════════════════════════════════════════════════════
//  Prep-pack: reorganize LWEs for ring packing
// ═══════════════════════════════════════════════════════════════════════════

/// An LWE ciphertext (a, b) where a ∈ Z_{2^64}^D and b ∈ Z_{2^64}.
pub struct LweCt {
    pub a: Vec<u64>,
    pub b: u64,
}

/// Prepare LWE ciphertexts for FFT ring packing.
///
/// Input: `combined` is a flat array of (D+1) × total_lwe values in row-major order.
///   Row 0..D-1: the a-vectors (hint polynomial coefficients), each row is one
///               coefficient index across all LWEs.
///   Row D: the b-values (zeros for offline, actual b for online).
///
/// If `apply_negacyclic_perm` is true, the negacyclic permutation σ is applied
/// to each extracted a-column. This is needed when the a-vectors come from a
/// PIR hint (inner-product structure) and must be converted to RLWE polynomial
/// form. When a-vectors are already RLWE polynomials (e.g., from `rlwe_encrypt`),
/// set this to false.
///
/// Layout: `result[group_idx]` is a vector of γ LWE ciphertexts.
pub fn prep_pack_many_lwes_fft(
    combined: &[u64],
    num_rlwe_outputs: usize,
    gamma: usize,
    apply_negacyclic_perm: bool,
) -> Vec<Vec<LweCt>> {
    let total_lwe = num_rlwe_outputs * gamma;
    assert_eq!(combined.len(), (D + 1) * total_lwe);

    let ratio = D / gamma;
    let num_poly_blocks = num_rlwe_outputs / ratio;

    let mut result = Vec::with_capacity(num_rlwe_outputs);

    for block in 0..num_poly_blocks {
        // Extract D+1 rows × D columns for this block
        let mut block_data = Vec::with_capacity((D + 1) * D);
        for row in 0..D + 1 {
            let start = row * total_lwe + block * D;
            block_data.extend_from_slice(&combined[start..start + D]);
        }

        let mut prepped: Vec<LweCt> = Vec::with_capacity(D);
        for i in 0..D {
            let mut a_col = Vec::with_capacity(D);
            for j in 0..D {
                a_col.push(block_data[j * D + i]);
            }
            let a = if apply_negacyclic_perm {
                negacyclic_perm_u64(&a_col, 0)
            } else {
                a_col
            };
            let b = block_data[D * D + i];
            prepped.push(LweCt { a, b });
        }

        // Split into ratio groups of gamma
        for _k in 0..ratio {
            let group: Vec<LweCt> = prepped.drain(..gamma).collect();
            result.push(group);
        }
    }

    result
}

// ═══════════════════════════════════════════════════════════════════════════
//  Hint generation
// ═══════════════════════════════════════════════════════════════════════════

/// Generate a pseudorandom query vector from a seed.
///
/// Returns `db_rows` random u64 values, simulating the RLWE a-polynomial
/// from the hint generation phase.
pub fn generate_pseudorandom_query(seed: [u8; 32], db_rows: usize) -> Vec<u64> {
    let mut rng = ChaCha20Rng::from_seed(seed);
    (0..db_rows).map(|_| rng.gen::<u64>()).collect()
}

/// Compute hint = DB^T · query (mod 2^64) using AVX-512 kernel.
///
/// - `db_t`: transposed database, `db_cols × db_rows` in column-major
/// - `query`: length `db_rows`
/// - Returns: length `db_cols`
#[cfg(target_feature = "avx512f")]
pub fn compute_hint_u64<T: Copy>(
    query: &[u64],
    db_t: &[T],
    db_rows: usize,
    db_cols: usize,
) -> Vec<u64>
where
    *const T: ToM512i,
{
    let mut result = vec![0u64; db_cols];
    dot_product_avx512_u64_v2(&mut result, query, db_rows, db_t, db_rows, db_cols);
    result
}

// ═══════════════════════════════════════════════════════════════════════════
//  Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::NegacyclicFftPlan;
    use crate::pir_fft::packing::*;
    use crate::pir_fft::rlwe::*;
    use rand::SeedableRng;

    #[test]
    fn negacyclic_perm_identity() {
        // σ with shift=0: out[0] = a[0], out[i] = -a[n-i] for i>0
        let a = vec![1, 2, 3, 4];
        let perm = negacyclic_perm_u64(&a, 0);
        assert_eq!(perm[0], 1);
        assert_eq!(perm[1], 0u64.wrapping_sub(4));
        assert_eq!(perm[2], 0u64.wrapping_sub(3));
        assert_eq!(perm[3], 0u64.wrapping_sub(2));
    }

    #[test]
    fn hint_gen_matches_scalar() {
        let mut rng = ChaCha20Rng::seed_from_u64(99);
        let db_rows = 64;
        let db_cols = 8;

        let query: Vec<u64> = (0..db_rows).map(|_| rng.gen()).collect();
        let db_t_u16: Vec<u16> = (0..db_rows * db_cols).map(|_| rng.gen()).collect();

        let hint = compute_hint_u64(&query, &db_t_u16, db_rows, db_cols);

        // Scalar reference
        let mut expected = vec![0u64; db_cols];
        for j in 0..db_cols {
            for k in 0..db_rows {
                expected[j] = expected[j]
                    .wrapping_add((db_t_u16[j * db_rows + k] as u64).wrapping_mul(query[k]));
            }
        }

        assert_eq!(hint, expected);
    }

    #[test]
    fn decompose_and_reconstruct_s4_base31() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x31_7);
        let coeff_count = 97;
        let num_groups = 5;
        let packed: Vec<Vec<u64>> = (0..num_groups)
            .map(|_| (0..coeff_count).map(|_| rng.gen()).collect())
            .collect();
        let digits = decompose_s4_base31(&packed, coeff_count, num_groups);

        for group in 0..num_groups {
            for coefficient in 0..coeff_count {
                let coefficient_digits: Vec<u8> = (0..TAU)
                    .map(|digit| digits[(coefficient * TAU + digit) * num_groups + group])
                    .collect();
                assert_eq!(
                    reconstruct_s4_base31(&coefficient_digits),
                    crate::pir_fft::ntru::ntru_rescale_for_decompose(
                        packed[group][coefficient],
                        Q_DECOMPOSE
                    )
                );
            }
        }
    }

    #[cfg(target_feature = "avx512f")]
    #[test]
    fn decompose_s4_base31_avx512_matches_scalar() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x31_512);
        let boundary_values = [
            0_u64,
            1,
            (1_u64 << 33) - 1,
            1_u64 << 33,
            (1_u64 << 63) - 1,
            1_u64 << 63,
            (1_u64 << 63) + (1_u64 << 33),
            u64::MAX,
        ];

        for &(coeff_count, num_groups) in &[(257_usize, 33_usize), (D, 32_usize), (D, 2_048_usize)]
        {
            let mut packed: Vec<Vec<u64>> = (0..num_groups)
                .map(|_| (0..coeff_count).map(|_| rng.gen()).collect())
                .collect();
            for (index, &value) in boundary_values.iter().enumerate() {
                packed[index % num_groups][index % coeff_count] = value;
            }

            let scalar = decompose_s4_base31_scalar(&packed, coeff_count, num_groups);
            let avx512 = decompose_s4_base31_avx512(&packed, coeff_count, num_groups);
            assert_eq!(scalar, avx512);
        }
    }

    #[test]
    fn prep_pack_format() {
        // Verify prep_pack produces correct number of groups and sizes
        let gamma = 64;
        let num_rlwe = 32; // = db_cols / gamma
        let total_lwe = num_rlwe * gamma;

        let mut rng = ChaCha20Rng::seed_from_u64(42);
        let combined: Vec<u64> = (0..(D + 1) * total_lwe).map(|_| rng.gen()).collect();

        let groups = prep_pack_many_lwes_fft(&combined, num_rlwe, gamma, false);

        assert_eq!(groups.len(), num_rlwe, "Should produce num_rlwe groups");
        for (idx, group) in groups.iter().enumerate() {
            assert_eq!(
                group.len(),
                gamma,
                "Group {idx} should have gamma={gamma} LWEs"
            );
            for lwe in group {
                assert_eq!(
                    lwe.a.len(),
                    D,
                    "Each LWE a-vector should have D coefficients"
                );
            }
        }
    }

    #[test]
    fn prep_pack_then_packing_roundtrip() {
        // Full chain: create D RLWE ciphertexts → store in combined format →
        // prep_pack → packing → decrypt.
        // Need total_lwe >= D for prep_pack block structure. Use gamma=64, num_rlwe=32.
        let plan = NegacyclicFftPlan::new(D);
        let mut rng = ChaCha20Rng::seed_from_u64(55);
        let s = gen_ternary_key(&mut rng);

        let gamma = 64;
        let num_rlwe = D / gamma; // = 32
        let total_lwe = num_rlwe * gamma; // = D = 2048

        // Create D LWE ciphertexts encrypting m_i
        let mut gold = Vec::with_capacity(total_lwe);
        let mut combined = vec![0u64; (D + 1) * total_lwe];

        for i in 0..total_lwe {
            let m = ((i * 7 + 3) as u64) % P;
            gold.push(m);

            let mut msg_poly = vec![0u64; D];
            msg_poly[0] = m.wrapping_mul(DELTA);
            let (ct_a, ct_b) = rlwe_encrypt(&s, &msg_poly, &plan, &mut rng);

            for j in 0..D {
                combined[j * total_lwe + i] = ct_a[j];
            }
            combined[D * total_lwe + i] = ct_b[0];
        }

        let groups = prep_pack_many_lwes_fft(&combined, num_rlwe, gamma, false);
        assert_eq!(groups.len(), num_rlwe);

        // Pack the first group and verify
        let group = &groups[0];
        let lwe_a: Vec<Vec<u64>> = group.iter().map(|lwe| lwe.a.clone()).collect();
        let lwe_b: Vec<u64> = group.iter().map(|lwe| lwe.b).collect();

        let (packed_a, packed_b) = inspir_partial_pack(gamma, &lwe_a, &lwe_b, &s, &plan, &mut rng);

        let dec = rlwe_decrypt(&s, &packed_a, &packed_b, &plan);
        for j in 0..gamma {
            let recovered = dec[j].wrapping_add(DELTA >> 1) >> (64 - P_LOG2) & (P - 1);
            assert_eq!(
                gold[j], recovered,
                "slot {j}: expected {}, got {recovered}",
                gold[j]
            );
        }
    }
}
