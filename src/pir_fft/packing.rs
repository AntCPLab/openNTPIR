//! FFT-based InspiRING ring packing (q = 2^64).
//!
//! Packs γ LWE ciphertexts into a single RLWE ciphertext via the trace-based
//! InspiRING protocol, using negacyclic FFT instead of NTT.
//!
//! # API structure
//!
//! - [`PackingKey`]: One-time setup — KSK + FFT precomputation
//! - [`packing_offline`]: Per-query offline phase (PREPROCESS + TRANSFORM + COLLAPSE)
//! - [`packing_online`]: Per-query online phase (Σ bold_t ⊙ y + b)
//! - [`inspir_partial_pack`]: Combined convenience wrapper

use crate::fft::{FftPoly, NegacyclicFftPlan};
use rand::Rng;

use super::gadget::*;
use super::params::*;
use super::poly::*;
use super::rlwe::*;

// ═══════════════════════════════════════════════════════════════════════════
//  Packing Key (one-time setup)
// ═══════════════════════════════════════════════════════════════════════════

/// Pre-computed material for ring packing. Generated once per secret key.
pub struct PackingKey {
    pub ksk_fft: KskFft,
    pub gen_pows: Vec<usize>,
    pub gamma: usize,
}

/// Generate a packing key for `gamma` LWE→RLWE packing.
///
/// Internally generates a KSK from s to σ_g(s) and pre-computes all
/// γ Galois rotations in FFT domain.
pub fn gen_packing_key(
    s: &[u64],
    gamma: usize,
    plan: &NegacyclicFftPlan,
    rng: &mut impl Rng,
) -> PackingKey {
    assert!(gamma <= D / 2);
    let gen = (2 * D / gamma) + 1;

    let mut gen_pows = vec![0usize; D];
    gen_pows[0] = 1;
    for i in 1..D {
        gen_pows[i] = (gen_pows[i - 1] * gen) % (2 * D);
    }

    let tau_s = automorph(s, gen);
    let ksk = gen_ksk(s, &tau_s, plan, rng);
    let ksk_fft = precompute_ksk_fft(&ksk, &gen_pows, gamma, plan);

    PackingKey {
        ksk_fft,
        gen_pows,
        gamma,
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Offline Phase: PREPROCESS + TRANSFORM + COLLAPSE
// ═══════════════════════════════════════════════════════════════════════════

/// Output of the offline phase — stored between offline and online.
pub struct PackingOfflineState {
    /// FFT-domain decomposed digits from COLLAPSE, used in ONLINE.
    pub bold_t_fft: Vec<[FftPoly; T_EXP]>,
    /// Packed a-row (mask part of the output RLWE ciphertext).
    pub packed_a: Vec<u64>,
}

/// Execute the offline phase of ring packing.
///
/// Steps:
/// 1. **PREPROCESS**: Right-shift lwe_a by log2(γ) to cancel the γ factor
/// 2. **TRANSFORM**: Cache-tiled monomial-mul-accumulate + automorphism
/// 3. **COLLAPSE**: Gadget decompose → FFT → fold a-part; store bold_t_fft
///
/// `lwe_a`: γ polynomials, each of length D (the a-row of each LWE).
pub fn packing_offline(
    lwe_a: &[Vec<u64>],
    pkey: &PackingKey,
    plan: &NegacyclicFftPlan,
) -> PackingOfflineState {
    let gamma = pkey.gamma;
    let log_gamma = gamma.trailing_zeros() as usize;

    // ── PREPROCESS: ÷γ into contiguous flat array ──
    let mut lwe_a_pp = vec![0u64; gamma * D];
    if log_gamma > 0 {
        for i in 0..gamma {
            let src = &lwe_a[i];
            let dst = &mut lwe_a_pp[i * D..(i + 1) * D];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s >> log_gamma;
            }
        }
    } else {
        for i in 0..gamma {
            lwe_a_pp[i * D..(i + 1) * D].copy_from_slice(&lwe_a[i]);
        }
    }

    // ── TRANSFORM (cache-tiled) ──
    let mut r_all: Vec<Vec<u64>> = (0..gamma).map(|_| vec![0u64; D]).collect();
    let tile = TRANSFORM_TILE.max(64).min(gamma);
    let mut g_inv_arr = vec![0usize; tile];
    let mut idx_arr = vec![0usize; tile];

    for i_start in (0..gamma).step_by(tile) {
        let i_end = (i_start + tile).min(gamma);
        let t_len = i_end - i_start;

        for t in 0..t_len {
            g_inv_arr[t] = pkey.gen_pows[(D - (i_start + t)) % D];
            idx_arr[t] = 0;
        }

        for j in 0..gamma {
            let pp = &lwe_a_pp[j * D..(j + 1) * D];
            for t in 0..t_len {
                mono_mul_add_inplace(&mut r_all[i_start + t], pp, idx_arr[t]);
                idx_arr[t] = (idx_arr[t] + g_inv_arr[t]) & (2 * D - 1);
            }
        }
    }

    // Automorph pass
    let mut auto_buf = vec![0u64; D];
    for i in 0..gamma {
        automorph_into(&r_all[i], pkey.gen_pows[i], &mut auto_buf);
        std::mem::swap(&mut r_all[i], &mut auto_buf);
    }

    // ── COLLAPSE ──
    let mut bold_t_fft: Vec<[FftPoly; T_EXP]> = (0..gamma.saturating_sub(1))
        .map(|_| std::array::from_fn(|_| plan.alloc_fft_poly()))
        .collect();
    let mut digit_bufs: [Vec<u64>; T_EXP] = std::array::from_fn(|_| vec![0u64; D]);
    let mut collapse_acc = plan.alloc_fft_poly();
    let mut acc_buf = vec![0u64; D];

    for i in (0..gamma.saturating_sub(1)).rev() {
        gadget_decompose_into(&r_all[i + 1], &mut digit_bufs);
        for k in 0..T_EXP {
            plan.forward_integer_into::<u64>(&digit_bufs[k], &mut bold_t_fft[i][k]);
        }
        collapse_acc.clear();
        fft_mul_acc_2layer(
            &mut collapse_acc,
            &bold_t_fft[i][0],
            &pkey.ksk_fft.w_fft[i][0],
            &bold_t_fft[i][1],
            &pkey.ksk_fft.w_fft[i][1],
        );
        plan.backward_torus_inplace::<u64>(&mut collapse_acc, &mut acc_buf);
        poly_add_inplace(&mut r_all[i], &acc_buf);
    }

    let packed_a = std::mem::take(&mut r_all[0]);

    PackingOfflineState {
        bold_t_fft,
        packed_a,
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Online Phase: Σ bold_t_fft ⊙ y_fft + b
// ═══════════════════════════════════════════════════════════════════════════

/// Execute the online phase of ring packing.
///
/// Combines the FFT-domain decomposition digits from COLLAPSE with the
/// y-part of the KSK, then adds the LWE b-values into the packed RLWE b-row.
///
/// `lwe_b`: γ scalar values (the b-component of each input LWE).
pub fn packing_online(
    lwe_b: &[u64],
    offline: &PackingOfflineState,
    pkey: &PackingKey,
    plan: &NegacyclicFftPlan,
) -> Vec<u64> {
    let gamma = pkey.gamma;
    let n = gamma.saturating_sub(1);

    let mut online_acc = plan.alloc_fft_poly();
    online_acc.clear();
    let mut online_sum = vec![0u64; D];
    let mut acc_buf = vec![0u64; D];
    let mut batch = 0usize;

    let mut idx = 0;
    while idx + 1 < n {
        fft_mul_acc_4layer(
            &mut online_acc,
            &offline.bold_t_fft[idx][0],
            &pkey.ksk_fft.y_fft[idx][0],
            &offline.bold_t_fft[idx][1],
            &pkey.ksk_fft.y_fft[idx][1],
            &offline.bold_t_fft[idx + 1][0],
            &pkey.ksk_fft.y_fft[idx + 1][0],
            &offline.bold_t_fft[idx + 1][1],
            &pkey.ksk_fft.y_fft[idx + 1][1],
        );
        batch += 2;
        idx += 2;
        if batch >= ONLINE_BATCH || idx >= n {
            plan.backward_torus_inplace::<u64>(&mut online_acc, &mut acc_buf);
            poly_add_inplace(&mut online_sum, &acc_buf);
            online_acc.clear();
            batch = 0;
        }
    }
    if idx < n {
        fft_mul_acc_2layer(
            &mut online_acc,
            &offline.bold_t_fft[idx][0],
            &pkey.ksk_fft.y_fft[idx][0],
            &offline.bold_t_fft[idx][1],
            &pkey.ksk_fft.y_fft[idx][1],
        );
        batch += 1;
    }
    if batch > 0 {
        plan.backward_torus_inplace::<u64>(&mut online_acc, &mut acc_buf);
        poly_add_inplace(&mut online_sum, &acc_buf);
    }

    let mut packed_b = vec![0u64; D];
    let copy_len = gamma.min(lwe_b.len()).min(D);
    packed_b[..copy_len].copy_from_slice(&lwe_b[..copy_len]);
    poly_add_inplace(&mut packed_b, &online_sum);

    packed_b
}

// ═══════════════════════════════════════════════════════════════════════════
//  Combined Convenience API
// ═══════════════════════════════════════════════════════════════════════════

/// Pack γ LWE ciphertexts into one RLWE ciphertext (combined offline+online).
///
/// Returns (packed_a, packed_b) where RLWE = (packed_a, packed_b) encrypts
/// the γ LWE plaintexts in the first γ coefficients.
pub fn inspir_partial_pack(
    gamma: usize,
    lwe_a: &[Vec<u64>],
    lwe_b: &[u64],
    s: &[u64],
    plan: &NegacyclicFftPlan,
    rng: &mut impl Rng,
) -> (Vec<u64>, Vec<u64>) {
    let pkey = gen_packing_key(s, gamma, plan, rng);
    let offline = packing_offline(lwe_a, &pkey, plan);
    let packed_a = offline.packed_a.clone();
    let packed_b = packing_online(lwe_b, &offline, &pkey, plan);
    (packed_a, packed_b)
}

// ═══════════════════════════════════════════════════════════════════════════
//  Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::NegacyclicFftPlan;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    fn encode_m(m: u64) -> u64 {
        m.wrapping_mul(DELTA)
    }
    fn decode_m(mu: u64) -> u64 {
        mu.wrapping_add(DELTA >> 1) >> (64 - P_LOG2) & (P - 1)
    }

    #[test]
    fn packing_roundtrip_small() {
        let plan = NegacyclicFftPlan::new(D);
        let mut rng = ChaCha20Rng::seed_from_u64(42);
        let s = gen_ternary_key(&mut rng);

        for &gamma in &[2, 4, 8, 16] {
            let mut lwe_a = Vec::with_capacity(gamma);
            let mut lwe_b = Vec::with_capacity(gamma);
            let mut gold = Vec::with_capacity(gamma);

            for i in 0..gamma {
                let m = (i as u64) % P;
                gold.push(m);
                let mut msg_poly = vec![0u64; D];
                msg_poly[0] = encode_m(m);
                let (a, b) = rlwe_encrypt(&s, &msg_poly, &plan, &mut rng);
                lwe_b.push(b[0]);
                lwe_a.push(a);
            }

            let (packed_a, packed_b) =
                inspir_partial_pack(gamma, &lwe_a, &lwe_b, &s, &plan, &mut rng);
            let dec = rlwe_decrypt(&s, &packed_a, &packed_b, &plan);

            for j in 0..gamma {
                let recovered = decode_m(dec[j]);
                assert_eq!(
                    gold[j], recovered,
                    "gamma={gamma}, slot {j}: expected {}, got {recovered}",
                    gold[j]
                );
            }
        }
    }

    #[test]
    fn packing_roundtrip_large() {
        let plan = NegacyclicFftPlan::new(D);
        let mut rng = ChaCha20Rng::seed_from_u64(99);
        let s = gen_ternary_key(&mut rng);
        let gamma = 1024;

        let mut lwe_a = Vec::with_capacity(gamma);
        let mut lwe_b = Vec::with_capacity(gamma);
        let mut gold = Vec::with_capacity(gamma);

        for i in 0..gamma {
            let m = (i as u64) % P;
            gold.push(m);
            let mut msg_poly = vec![0u64; D];
            msg_poly[0] = encode_m(m);
            let (a, b) = rlwe_encrypt(&s, &msg_poly, &plan, &mut rng);
            lwe_b.push(b[0]);
            lwe_a.push(a);
        }

        let (packed_a, packed_b) = inspir_partial_pack(gamma, &lwe_a, &lwe_b, &s, &plan, &mut rng);
        let dec = rlwe_decrypt(&s, &packed_a, &packed_b, &plan);

        let mut max_noise = 0.0f64;
        for j in 0..gamma {
            let recovered = decode_m(dec[j]);
            assert_eq!(
                gold[j], recovered,
                "slot {j}: expected {}, got {recovered}",
                gold[j]
            );
            let noise = dec[j].wrapping_sub(encode_m(gold[j])) as i64;
            let nb = if noise == 0 {
                0.0
            } else {
                (noise.unsigned_abs() as f64).log2()
            };
            if nb > max_noise {
                max_noise = nb;
            }
        }
        let remaining = (64 - P_LOG2) as f64 - max_noise;
        assert!(remaining > 0.0, "Noise budget exhausted: {remaining:.2}b");
        eprintln!("  γ={gamma}: max_noise={max_noise:.1}b, remaining={remaining:.1}b");
    }

    #[test]
    fn offline_online_split_matches_combined() {
        let plan = NegacyclicFftPlan::new(D);
        let mut rng = ChaCha20Rng::seed_from_u64(77);
        let s = gen_ternary_key(&mut rng);
        let gamma = 64;

        let mut lwe_a = Vec::with_capacity(gamma);
        let mut lwe_b = Vec::with_capacity(gamma);
        let mut gold = Vec::with_capacity(gamma);

        for i in 0..gamma {
            let m = (i as u64 * 7) % P;
            gold.push(m);
            let mut msg_poly = vec![0u64; D];
            msg_poly[0] = encode_m(m);
            let (a, b) = rlwe_encrypt(&s, &msg_poly, &plan, &mut rng);
            lwe_b.push(b[0]);
            lwe_a.push(a);
        }

        // Use the separated API
        let mut rng2 = ChaCha20Rng::seed_from_u64(77);
        let _ = gen_ternary_key(&mut rng2); // consume same random bytes for s
                                            // Generate LWEs with same rng state
        for _ in 0..gamma {
            let _ = gen_random_poly(&mut rng2);
            let _ = gen_small_error(&mut rng2);
        }

        let pkey = gen_packing_key(&s, gamma, &plan, &mut rng);
        let offline = packing_offline(&lwe_a, &pkey, &plan);
        let packed_b = packing_online(&lwe_b, &offline, &pkey, &plan);

        let dec = rlwe_decrypt(&s, &offline.packed_a, &packed_b, &plan);
        for j in 0..gamma {
            let recovered = decode_m(dec[j]);
            assert_eq!(
                gold[j], recovered,
                "split API: slot {j}: expected {}, got {recovered}",
                gold[j]
            );
        }
    }
}
