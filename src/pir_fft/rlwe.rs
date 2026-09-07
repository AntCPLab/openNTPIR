//! RLWE / LWE encryption primitives under q = 2^64.
//!
//! Provides:
//! - Ternary secret key generation
//! - RLWE encryption / decryption via negacyclic FFT convolution
//! - Key-switching key (KSK) generation and FFT pre-computation

use rand::Rng;
use std::sync::OnceLock;

use super::gaussian::{build_discrete_gaussian_cdf, sample_discrete_gaussian};
use super::params::*;
use super::poly::*;
use crate::fft::{FftPoly, NegacyclicFftPlan};

// ── Random sampling ──

/// Sample a ternary secret key s ∈ {-1, 0, 1}^D.
pub fn gen_ternary_key(rng: &mut impl Rng) -> Vec<u64> {
    (0..D)
        .map(|_| match rng.gen_range(0u32..3) {
            0 => 0u64.wrapping_sub(1), // -1
            1 => 0u64,
            _ => 1u64,
        })
        .collect()
}

/// Sample a uniform random polynomial in `Z_{2^64}[X]/(X^D+1)`.
pub fn gen_random_poly(rng: &mut impl Rng) -> Vec<u64> {
    (0..D).map(|_| rng.gen::<u64>()).collect()
}

/// Sample one coefficient from D_{Z,RLWE_NOISE_STD}.
pub fn sample_rlwe_error(rng: &mut impl Rng) -> i64 {
    static CDF: OnceLock<Vec<f64>> = OnceLock::new();
    let cdf = CDF.get_or_init(|| build_discrete_gaussian_cdf(RLWE_NOISE_STD));
    sample_discrete_gaussian(rng, cdf)
}

/// Sample an RLWE error polynomial coefficient-wise from D_{Z,RLWE_NOISE_STD}.
pub fn gen_small_error(rng: &mut impl Rng) -> Vec<u64> {
    (0..D).map(|_| sample_rlwe_error(rng) as u64).collect()
}

// ── RLWE encrypt / decrypt ──

/// Encrypt a message polynomial m under secret key s.
///
/// Returns (a', b) where:
///   a' = -a   (negated mask)
///   b  = s·a + e + m
///
/// Decryption: m + e = s·a' + b.
pub fn rlwe_encrypt(
    s: &[u64],
    msg_poly: &[u64],
    plan: &NegacyclicFftPlan,
    rng: &mut impl Rng,
) -> (Vec<u64>, Vec<u64>) {
    let a = gen_random_poly(rng);
    let e = gen_small_error(rng);
    let sa = plan.negacyclic_convolution::<u64>(s, &a);
    let mut b = sa;
    poly_add_inplace(&mut b, &e);
    poly_add_inplace(&mut b, msg_poly);
    (poly_neg(&a), b)
}

/// Decrypt an RLWE ciphertext (ct_a, ct_b) under secret s.
///
/// Returns s·ct_a + ct_b ≈ m (plus noise).
pub fn rlwe_decrypt(s: &[u64], ct_a: &[u64], ct_b: &[u64], plan: &NegacyclicFftPlan) -> Vec<u64> {
    let mut out = plan.negacyclic_convolution::<u64>(s, ct_a);
    poly_add_inplace(&mut out, ct_b);
    out
}

/// In-place RLWE decryption using pre-computed FFT of the secret key.
pub fn rlwe_decrypt_with_sfft(
    s_fft: &FftPoly,
    ct_a: &[u64],
    ct_b: &[u64],
    plan: &NegacyclicFftPlan,
    tmp: &mut FftPoly,
    out: &mut [u64],
) {
    plan.negacyclic_convolution_inplace::<u64>(ct_a, s_fft, tmp, out);
    poly_add_inplace(out, ct_b);
}

// ── Key-switching key (KSK) ──

/// A key-switching key from secret `tau_s` to secret `s`.
///
/// For j = 0..T_EXP:
///   y_j = -s·w_j + e_j + g_j · τ(s)
///
/// Key-switch: given an RLWE(τ(s), m), decompose the `a` part into digits,
/// then compute `Σ_j d_j · (w_j, y_j)` to get an RLWE(s, m).
pub struct Ksk {
    pub w: Vec<Vec<u64>>,
    pub y: Vec<Vec<u64>>,
}

/// Generate a KSK that converts RLWE ciphertexts from key `tau_s` to key `s`.
pub fn gen_ksk(s: &[u64], tau_s: &[u64], plan: &NegacyclicFftPlan, rng: &mut impl Rng) -> Ksk {
    let mut w = Vec::with_capacity(T_EXP);
    let mut y = Vec::with_capacity(T_EXP);
    for j in 0..T_EXP {
        let w_j = gen_random_poly(rng);
        let e_j = gen_small_error(rng);
        let neg_s_w = poly_neg(&plan.negacyclic_convolution::<u64>(s, &w_j));
        let gj_tau_s = poly_scalar_mul(tau_s, super::params::gadget_scalar(j));
        let mut y_j = neg_s_w;
        poly_add_inplace(&mut y_j, &e_j);
        poly_add_inplace(&mut y_j, &gj_tau_s);
        w.push(w_j);
        y.push(y_j);
    }
    Ksk { w, y }
}

// ── FFT-domain pre-computed KSK ──

/// All KSK rotations pre-computed in FFT domain.
/// `w_fft[i][j]`, `y_fft[i][j]`: FFT of σ_{g^i}(w_j), σ_{g^i}(y_j).
pub struct KskFft {
    pub w_fft: Vec<[FftPoly; T_EXP]>,
    pub y_fft: Vec<[FftPoly; T_EXP]>,
}

/// Pre-compute KSK in FFT domain for all rotations specified by `gen_pows`.
/// Reuses a single rotated buffer to avoid allocations.
pub fn precompute_ksk_fft(
    ksk: &Ksk,
    gen_pows: &[usize],
    gamma: usize,
    plan: &NegacyclicFftPlan,
) -> KskFft {
    let mut w_fft: Vec<[FftPoly; T_EXP]> = (0..gamma)
        .map(|_| std::array::from_fn(|_| plan.alloc_fft_poly()))
        .collect();
    let mut y_fft: Vec<[FftPoly; T_EXP]> = (0..gamma)
        .map(|_| std::array::from_fn(|_| plan.alloc_fft_poly()))
        .collect();

    let mut rotated = vec![0u64; D];
    for i in 0..gamma {
        let gp = gen_pows[i];
        for k in 0..T_EXP {
            automorph_into(&ksk.w[k], gp, &mut rotated);
            plan.forward_torus_into::<u64>(&rotated, &mut w_fft[i][k]);
            automorph_into(&ksk.y[k], gp, &mut rotated);
            plan.forward_torus_into::<u64>(&rotated, &mut y_fft[i][k]);
        }
    }

    KskFft { w_fft, y_fft }
}

// ── FFT-domain helpers ──

/// Pointwise multiply-accumulate in FFT domain: acc += a ⊙ b.
#[inline]
pub fn fft_mul_acc(acc: &mut FftPoly, a: &FftPoly, b: &FftPoly) {
    for (dst, (&x, &y)) in acc.data.iter_mut().zip(a.data.iter().zip(b.data.iter())) {
        *dst += x * y;
    }
}

/// Fused 2-layer multiply-accumulate: acc += a0⊙b0 + a1⊙b1.
/// Single pass halves write traffic and improves ILP.
#[inline]
pub fn fft_mul_acc_2layer(
    acc: &mut FftPoly,
    a0: &FftPoly,
    b0: &FftPoly,
    a1: &FftPoly,
    b1: &FftPoly,
) {
    for i in 0..acc.data.len() {
        unsafe {
            let dst = acc.data.get_unchecked_mut(i);
            *dst += *a0.data.get_unchecked(i) * *b0.data.get_unchecked(i)
                + *a1.data.get_unchecked(i) * *b1.data.get_unchecked(i);
        }
    }
}

/// Fused 4-layer multiply-accumulate for ONLINE batching.
#[inline]
pub fn fft_mul_acc_4layer(
    acc: &mut FftPoly,
    a0: &FftPoly,
    b0: &FftPoly,
    a1: &FftPoly,
    b1: &FftPoly,
    a2: &FftPoly,
    b2: &FftPoly,
    a3: &FftPoly,
    b3: &FftPoly,
) {
    for i in 0..acc.data.len() {
        unsafe {
            let dst = acc.data.get_unchecked_mut(i);
            *dst += *a0.data.get_unchecked(i) * *b0.data.get_unchecked(i)
                + *a1.data.get_unchecked(i) * *b1.data.get_unchecked(i)
                + *a2.data.get_unchecked(i) * *b2.data.get_unchecked(i)
                + *a3.data.get_unchecked(i) * *b3.data.get_unchecked(i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::NegacyclicFftPlan;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn rlwe_encrypt_decrypt_roundtrip() {
        let plan = NegacyclicFftPlan::new(D);
        let mut rng = ChaCha20Rng::seed_from_u64(42);

        let s = gen_ternary_key(&mut rng);
        let mut msg = vec![0u64; D];
        for i in 0..D {
            msg[i] = encode((i as u64) % P, DELTA);
        }

        let (ct_a, ct_b) = rlwe_encrypt(&s, &msg, &plan, &mut rng);
        let decrypted = rlwe_decrypt(&s, &ct_a, &ct_b, &plan);

        for i in 0..D {
            let original = (i as u64) % P;
            let recovered = decode(decrypted[i], DELTA, P);
            assert_eq!(
                original, recovered,
                "Mismatch at coeff {i}: expected {original}, got {recovered}"
            );
        }
    }

    #[test]
    fn ksk_switch_preserves_message() {
        let plan = NegacyclicFftPlan::new(D);
        let mut rng = ChaCha20Rng::seed_from_u64(123);

        let s = gen_ternary_key(&mut rng);
        let s2 = gen_ternary_key(&mut rng);

        let ksk = gen_ksk(&s, &s2, &plan, &mut rng);

        // Encrypt under s2
        let mut msg = vec![0u64; D];
        msg[0] = encode(42, DELTA);
        msg[1] = encode(100, DELTA);

        let (ct_a, ct_b) = rlwe_encrypt(&s2, &msg, &plan, &mut rng);

        // Key-switch: decompose ct_a, multiply with KSK
        use super::super::gadget::gadget_decompose;
        let digits = gadget_decompose(&ct_a);
        let mut new_a = vec![0u64; D];
        let mut new_b = ct_b.clone();
        for j in 0..T_EXP {
            let dj_wj = plan.negacyclic_convolution::<u64>(&digits[j], &ksk.w[j]);
            let dj_yj = plan.negacyclic_convolution::<u64>(&digits[j], &ksk.y[j]);
            poly_add_inplace(&mut new_a, &dj_wj);
            poly_add_inplace(&mut new_b, &dj_yj);
        }

        // Decrypt under s
        let decrypted = rlwe_decrypt(&s, &new_a, &new_b, &plan);
        assert_eq!(decode(decrypted[0], DELTA, P), 42);
        assert_eq!(decode(decrypted[1], DELTA, P), 100);
    }
}
