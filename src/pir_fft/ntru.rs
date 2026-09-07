//! NTRU encryption primitives following ntru-cbs design.
//!
//! - Scalar: u64, non-native modulus q = 2^NTRU_LOG_Q (q = 2^45 by default)
//! - Storage: values in MSBs of u64 (×TORUS_SCALING) for torus representation
//! - Poly inverse: almost_inverse_mod_two + Hensel lifting (naive O(n²) mul)
//! - Encrypt: naive O(n²) mul (f^{-1} has large coefficients)
//! - Decrypt: naive O(n²) mul (torus × small integer secret is exact)
//! - Key switch: FFT (small decomposition digits × torus KSK ciphertexts)
//!
//! Reference: <https://github.com/smilecjf/ntru-cbs>

use rand::Rng;
use std::sync::OnceLock;

use super::gaussian::{build_discrete_gaussian_cdf, sample_discrete_gaussian};
use super::params::{D, P_LOG2};
use crate::fft::{FftPoly, NegacyclicFftPlan};

// ═══════════════════════════════════════════════════════════════════
//  NTRU parameters (matching ntru-cbs STD128B2)
// ═══════════════════════════════════════════════════════════════════

/// Log2 of the NTRU ciphertext modulus.
pub const NTRU_LOG_Q: usize = 45;

/// Scaling factor to place values in the MSBs of u64.
/// torus_scaling = 2^{64 - NTRU_LOG_Q}.
pub const TORUS_SCALING: u64 = 1u64 << (64 - NTRU_LOG_Q);

/// Plaintext modulus used by the packed NTRU intermediates.
pub const NTRU_MSG_BITS: usize = P_LOG2 as usize;
pub const NTRU_MSG_MOD: u64 = 1u64 << NTRU_MSG_BITS;

/// Encoding scale Δ = 2^{NTRU_LOG_Q - NTRU_MSG_BITS}, stored in MSBs as Δ_torus = Δ · torus_scaling.
pub const NTRU_DELTA_TORUS: u64 = 1u64 << (64 - NTRU_MSG_BITS);

/// Noise standard deviation (in modular integer space, before torus scaling).
pub const NTRU_NOISE_STD: f64 = 23.0;

/// Standard deviation of the coefficient-wise discrete Gaussian NTRU secret.
pub const NTRU_SECRET_STD: f64 = 23.0;

/// Noise std for NGS key generation (used in gen_ngs_n).
/// Separated from NTRU_NOISE_STD to allow independent tuning.
pub const NGS_NOISE_STD: f64 = 23.0;

// ── Key-switching decomposition parameters ──

/// Decomposition base log for key switching.
///
/// With L=3 and base log 12, the decomposition covers 36 of the 45
/// significant NTRU bits. This choice balances the approximate-decomposition
/// residual against the NGS encryption noise in the SPP HomAut path.
pub const KS_BASE_LOG: usize = 12;

/// Decomposition level count for all key switching operations.
///
/// Three levels are used consistently by automorphism and collapse keys.
pub const KS_LEVEL: usize = 3;

// ═══════════════════════════════════════════════════════════════════
//  Polynomial arithmetic helpers (negacyclic ring, u64 wrapping)
// ═══════════════════════════════════════════════════════════════════

/// Naive negacyclic polynomial multiplication (exact, O(n²)).
/// Used only for polynomial inversion (one-time client-side).
fn naive_poly_mul(a: &[u64], b: &[u64]) -> Vec<u64> {
    let n = a.len();
    let mut res = vec![0u64; n];
    for i in 0..n {
        if a[i] == 0 {
            continue;
        }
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

/// Apply mod 2^power to each coefficient.
fn poly_mod_pow2(poly: &mut [u64], power: usize) {
    if power >= 64 {
        return;
    }
    let mask = (1u64 << power) - 1;
    for x in poly.iter_mut() {
        *x &= mask;
    }
}

/// Negate each coefficient mod 2^power.
fn poly_neg_mod_pow2(poly: &mut [u64], power: usize) {
    if power >= 64 {
        for x in poly.iter_mut() {
            *x = x.wrapping_neg();
        }
    } else {
        let m = 1u64 << power;
        for x in poly.iter_mut() {
            *x = x.wrapping_neg() & (m - 1);
        }
    }
}

#[inline]
fn poly_scalar_mul(a: &[u64], s: u64) -> Vec<u64> {
    a.iter().map(|&x| x.wrapping_mul(s)).collect()
}

/// Galois automorphism X → X^k in Z[X]/(X^D+1).
fn automorph_u64(poly: &[u64], k: usize) -> Vec<u64> {
    let n = poly.len();
    let mut out = vec![0u64; n];
    let n_mask = n - 1;
    let n_log2 = n.trailing_zeros() as usize;
    for i in 0..n {
        let target = i * k;
        let rem = target & n_mask;
        let negate = (target >> n_log2) & 1;
        out[rem] = if negate == 0 {
            poly[i]
        } else {
            0u64.wrapping_sub(poly[i])
        };
    }
    out
}

// ═══════════════════════════════════════════════════════════════════
//  Polynomial inverse mod 2^power  (ported from ntru-cbs)
// ═══════════════════════════════════════════════════════════════════

/// Compute `f^{-1} mod 2` in Z_2[X]/(X^N+1) using the binary GCD algorithm.
///
/// Ported from ntru-cbs `almost_inverse_mod_two`. Works in the extended ring
/// of size N+1 to handle the modulus polynomial X^N+1.
///
/// Returns `Some(inv)` if invertible, `None` otherwise.
fn almost_inverse_mod_two(input: &[u64]) -> Option<Vec<u64>> {
    let n = input.len();
    let nn = n + 1; // extended polynomial size for ring Z[X]/(X^{N+1}+1)

    let mut a = vec![0u64; nn];
    let mut b = vec![0u64; nn];
    let mut c = vec![0u64; nn];
    let mut g = vec![0u64; nn];
    let mut k = 0usize;

    for i in 0..n {
        a[i] = input[i] & 1;
    }
    b[0] = 1;
    g[0] = 1;
    g[n] = 1;

    while !a.iter().all(|&x| x == 0) {
        // While a[0] == 0: div a by X, mul c by X (in extended ring Z[X]/(X^{nn}+1))
        while a[0] == 0 {
            // a ← a / X in Z[X]/(X^{nn}+1): [a₀,a₁,...] → [a₁,a₂,...,a_{nn-1},-a₀]
            // Since a[0]=0: → [a₁,a₂,...,a_{nn-1}, 0]
            for i in 0..nn - 1 {
                a[i] = a[i + 1];
            }
            a[nn - 1] = 0;

            // c ← c * X in Z[X]/(X^{nn}+1): [c₀,...,c_{nn-1}] → [-c_{nn-1},c₀,...,c_{nn-2}]
            // mod 2: -c = c, so → [c_{nn-1},c₀,...,c_{nn-2}]
            let last = c[nn - 1];
            for i in (1..nn).rev() {
                c[i] = c[i - 1];
            }
            c[0] = last & 1;

            k += 1;
        }

        // Check if a == 1
        if a[0] == 1 && a[1..].iter().all(|&x| x == 0) {
            let mut output = vec![0u64; n];
            output.copy_from_slice(&b[..n]);
            // Divide output by X^k in Z_2[X]/(X^N+1):
            // In this ring mod 2, X^{-1} = -X^{N-1} = X^{N-1} (mod 2).
            // X^{-k}: rotate left by k positions.
            if k > 0 {
                let k_mod = k % (2 * n); // X^{2N} = 1 in Z[X]/(X^N+1)
                rotate_left_negacyclic_mod2(&mut output, k_mod);
            }
            return Some(output);
        }

        // Compare degrees
        let deg_a = highest_nonzero_idx(&a);
        let deg_g = highest_nonzero_idx(&g);
        if deg_a < deg_g {
            std::mem::swap(&mut a, &mut g);
            std::mem::swap(&mut b, &mut c);
        }

        // a ← a + g mod 2, b ← b + c mod 2
        for i in 0..nn {
            a[i] = (a[i] ^ g[i]) & 1;
        }
        for i in 0..nn {
            b[i] = (b[i] ^ c[i]) & 1;
        }
    }

    None
}

fn highest_nonzero_idx(p: &[u64]) -> usize {
    for i in (1..p.len()).rev() {
        if p[i] != 0 {
            return i;
        }
    }
    0
}

/// Rotate left by k positions in Z_2[X]/(X^N+1).
///
/// Division by X^k: coefficient at position i moves to position (i-k) mod N,
/// with sign (-1)^floor((i-k+N)/N) which is 1 mod 2.
/// So it's: position (i-k) mod N, with negation if i < k (wraps around).
/// Mod 2, negation is identity, so it's a simple rotation.
fn rotate_left_negacyclic_mod2(poly: &mut [u64], k: usize) {
    let n = poly.len();
    if k == 0 {
        return;
    }
    let k = k % n;
    if k == 0 {
        // k = n means X^N = -1, so multiply all by -1 = 1 mod 2 → identity
        return;
    }
    let mut tmp = vec![0u64; n];
    for i in 0..n {
        // X^{-k} * X^i = X^{i-k}
        // if i >= k: position i-k, sign +1
        // if i < k: position i-k+N = i+N-k, sign -1 (from X^N = -1)
        // mod 2: -1 = 1, so always just rotate
        let target = if i >= k { i - k } else { i + n - k };
        // But we need to track the sign for correctness even mod 2
        // X^{-k} · X^i = X^{i-k} if i >= k (no wrap, sign +1)
        // X^{-k} · X^i = -X^{i-k+N} if i < k (one wrap, sign -1 = 1 mod 2)
        tmp[target] = poly[i] & 1;
    }
    poly.copy_from_slice(&tmp);
}

/// Compute polynomial inverse mod 2^power using almost_inverse_mod_two + Hensel lifting.
///
/// Follows ntru-cbs `polynomial_inverse_mod_power_of_two` exactly.
pub fn polynomial_inverse_mod_pow2(input: &[u64], power: usize) -> Option<Vec<u64>> {
    assert!(power > 0 && power <= 64);

    let inv_mod2 = almost_inverse_mod_two(input)?;
    let n = input.len();
    let mut output = inv_mod2;

    let mut buf1 = vec![0u64; n];
    let mut buf2 = vec![0u64; n];

    // Hensel lifting: from mod 2 to mod 2^power, one bit at a time.
    // At step i, output is correct mod 2^i. We compute:
    //   buf1 = input * output (mod 2^{i+1})
    //   buf1[0] -= 2
    //   buf1 = -buf1 (mod 2^{i+1})
    //   buf2 = output * buf1 (mod 2^{i+1})
    //   output = buf2 (mod 2^{i+1})
    for i in 1..power {
        buf1 = naive_poly_mul(input, &output);

        if i < 63 {
            let cur_mod_bits = i + 1;
            buf1[0] = buf1[0].wrapping_sub(2);
            poly_neg_mod_pow2(&mut buf1, cur_mod_bits);
            buf2 = naive_poly_mul(&output, &buf1);
            poly_mod_pow2(&mut buf2, cur_mod_bits);
            output.copy_from_slice(&buf2);
        } else {
            // Last iteration: native 64-bit, no mod reduction needed
            buf1[0] = buf1[0].wrapping_sub(2);
            for x in buf1.iter_mut() {
                *x = x.wrapping_neg();
            }
            buf2 = naive_poly_mul(&output, &buf1);
            output.copy_from_slice(&buf2);
        }
    }

    Some(output)
}

// ═══════════════════════════════════════════════════════════════════
//  Conversion helpers between modular integer and torus domains
// ═══════════════════════════════════════════════════════════════════

const Q_MASK: u64 = (1u64 << NTRU_LOG_Q) - 1;

/// Convert modular integer (bottom NTRU_LOG_Q bits) → torus (MSBs of u64).
#[inline]
fn mod_to_torus(v: u64) -> u64 {
    (v & Q_MASK).wrapping_mul(TORUS_SCALING)
}

fn poly_mod_to_torus(poly: &[u64]) -> Vec<u64> {
    poly.iter().map(|&x| mod_to_torus(x)).collect()
}

// ═══════════════════════════════════════════════════════════════════
//  Random sampling
// ═══════════════════════════════════════════════════════════════════

fn sample_noise_std(rng: &mut impl Rng, std: f64) -> i64 {
    static CDF: OnceLock<Vec<f64>> = OnceLock::new();
    debug_assert_eq!(std, NTRU_NOISE_STD);
    let cdf = CDF.get_or_init(|| build_discrete_gaussian_cdf(NTRU_NOISE_STD));
    sample_discrete_gaussian(rng, cdf)
}

/// Sample a small signed polynomial coefficient-wise from a discrete Gaussian.
/// Negative coefficients use their two's-complement u64 encoding.
/// This centered representation is essential when f multiplies torus values
/// containing low FFT-rounding bits; reducing f modulo 2^NTRU_LOG_Q here would
/// spuriously amplify those low bits by a factor close to 2^NTRU_LOG_Q.
fn gen_gaussian_key_signed(rng: &mut impl Rng, std: f64) -> Vec<u64> {
    (0..D).map(|_| sample_noise_std(rng, std) as u64).collect()
}

/// Sample one coefficient from the discrete Gaussian used by the NTRU/NGS
/// layer.
pub fn sample_ntru_error(rng: &mut impl Rng) -> i64 {
    sample_noise_std(rng, NTRU_NOISE_STD)
}

#[cfg(test)]
fn gen_noise_poly_mod(rng: &mut impl Rng) -> Vec<u64> {
    gen_noise_poly_mod_std(rng, NTRU_NOISE_STD)
}

fn gen_noise_poly_mod_std(rng: &mut impl Rng, std: f64) -> Vec<u64> {
    (0..D)
        .map(|_| {
            let e = sample_noise_std(rng, std);
            (e as u64) & Q_MASK
        })
        .collect()
}

// ═══════════════════════════════════════════════════════════════════
//  NTRU secret key
// ═══════════════════════════════════════════════════════════════════

pub struct NtruSecretKey {
    /// Secret key f (small signed discrete-Gaussian coefficients encoded in u64).
    pub f: Vec<u64>,
    /// f^{-1} mod 2^NTRU_LOG_Q (modular integer form).
    pub f_inv: Vec<u64>,
}

/// Generate f <- D_{Z,NTRU_SECRET_STD}^D conditioned on invertibility modulo
/// 2^NTRU_LOG_Q.
pub fn gen_ntru_secret_key(rng: &mut impl Rng) -> NtruSecretKey {
    loop {
        let f = gen_gaussian_key_signed(rng, NTRU_SECRET_STD);
        if let Some(f_inv) = polynomial_inverse_mod_pow2(&f, NTRU_LOG_Q) {
            return NtruSecretKey { f, f_inv };
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
//  NTRU encrypt / decrypt
// ═══════════════════════════════════════════════════════════════════

/// Encrypt: ct = (mu + noise) · f^{-1} mod q.
///
/// Input `mu_mod`: plaintext polynomial in modular integer form (coefficients < 2^NTRU_LOG_Q).
/// Output: ciphertext in **torus** form (values in MSBs of u64).
///
/// Uses naive O(n²) multiplication because f^{-1} has large coefficients.
pub fn ntru_encrypt(sk: &NtruSecretKey, mu_mod: &[u64], rng: &mut impl Rng) -> Vec<u64> {
    ntru_encrypt_std(sk, mu_mod, rng, NTRU_NOISE_STD)
}

pub fn ntru_encrypt_std(
    sk: &NtruSecretKey,
    mu_mod: &[u64],
    rng: &mut impl Rng,
    noise_std: f64,
) -> Vec<u64> {
    let noise = gen_noise_poly_mod_std(rng, noise_std);
    let mut payload = noise;
    // payload = mu + noise mod q
    for (p, &m) in payload.iter_mut().zip(mu_mod) {
        *p = p.wrapping_add(m) & Q_MASK;
    }

    // ct_mod = f_inv * payload mod q (naive mul; wrapping u64 preserves bottom NTRU_LOG_Q bits)
    let mut ct = naive_poly_mul(&sk.f_inv, &payload);
    poly_mod_pow2(&mut ct, NTRU_LOG_Q);

    // Convert to torus
    poly_mod_to_torus(&ct)
}

/// Decrypt: dec = ct · f.
///
/// Input: ciphertext in torus form.
/// Output: decrypted values in torus form.
///
/// Uses naive O(n²) multiplication. The coefficients of f are stored modulo q;
/// wrapping u64 arithmetic therefore computes
/// (ct_mod · f mod q) · TORUS_SCALING exactly, including negative coefficients.
pub fn ntru_decrypt(sk: &NtruSecretKey, ct_torus: &[u64]) -> Vec<u64> {
    naive_poly_mul(ct_torus, &sk.f)
}

// ═══════════════════════════════════════════════════════════════════
//  Encoding / Decoding
// ═══════════════════════════════════════════════════════════════════

/// Encoding scale Δ in modular integer space.
const DELTA_MOD: u64 = 1u64 << (NTRU_LOG_Q - NTRU_MSG_BITS);

/// Encode message m ∈ [0, NTRU_MSG_MOD) to modular integer form.
#[inline]
pub fn ntru_encode_mod(m: u64) -> u64 {
    m.wrapping_mul(DELTA_MOD) & Q_MASK
}

/// Encode message m ∈ [0, NTRU_MSG_MOD) to torus form.
#[inline]
pub fn ntru_encode_torus(m: u64) -> u64 {
    m.wrapping_mul(NTRU_DELTA_TORUS)
}

/// Decode from torus decryption result.
#[inline]
pub fn ntru_decode(mu_torus: u64) -> u64 {
    mu_torus.wrapping_add(NTRU_DELTA_TORUS >> 1) / NTRU_DELTA_TORUS % NTRU_MSG_MOD
}

// ═══════════════════════════════════════════════════════════════════
//  Signed gadget decomposition for key switching
// ═══════════════════════════════════════════════════════════════════

/// Gadget scalar for level j in **modular integer** space.
/// g_j = q / B^{j+1} = 2^{NTRU_LOG_Q - (j+1)*KS_BASE_LOG}.
#[inline]
pub fn ks_gadget_mod(j: usize) -> u64 {
    let shift = NTRU_LOG_Q as i32 - ((j + 1) * KS_BASE_LOG) as i32;
    if shift >= 0 {
        1u64 << shift
    } else {
        0
    }
}

/// Gadget scalar for level j in **torus** space.
#[inline]
pub fn ks_gadget_torus(j: usize) -> u64 {
    1u64 << (64 - (j + 1) * KS_BASE_LOG)
}

/// Signed decomposition of a single torus u64 value into KS_LEVEL digits.
///
/// val ≈ Σ_j d_j · g_j_torus where |d_j| < B/2.
#[inline]
pub fn ks_decompose_one(val: u64) -> [i64; KS_LEVEL] {
    let base = 1u64 << KS_BASE_LOG;
    let half = base >> 1;
    let mask = base - 1;
    let mut state = val;
    let mut digits = [0i64; KS_LEVEL];

    for j in (0..KS_LEVEL).rev() {
        let shift = 64 - (j + 1) * KS_BASE_LOG;
        let mut d = (state >> shift) & mask;
        if d >= half {
            d = d.wrapping_sub(base);
            state = state.wrapping_add(base << shift);
        }
        digits[j] = d as i64;
    }
    digits
}

/// Decompose a polynomial (torus) into KS_LEVEL digit polynomials.
pub fn ks_decompose_poly(poly: &[u64]) -> Vec<Vec<i64>> {
    ks_decompose_poly_n(poly, KS_LEVEL)
}

/// Decompose torus value into `level_count` signed digits.
#[inline]
pub fn ks_decompose_one_n(val: u64, level_count: usize) -> Vec<i64> {
    let base = 1u64 << KS_BASE_LOG;
    let half = base >> 1;
    let mask = base - 1;
    let mut state = val;
    let mut digits = vec![0i64; level_count];

    for j in (0..level_count).rev() {
        let shift = 64 - (j + 1) * KS_BASE_LOG;
        let mut d = (state >> shift) & mask;
        if d >= half {
            d = d.wrapping_sub(base);
            state = state.wrapping_add(base << shift);
        }
        digits[j] = d as i64;
    }
    digits
}

/// Decompose polynomial (torus) into `level_count` digit polynomials.
pub fn ks_decompose_poly_n(poly: &[u64], level_count: usize) -> Vec<Vec<i64>> {
    let n = poly.len();
    let mut digits: Vec<Vec<i64>> = (0..level_count).map(|_| vec![0i64; n]).collect();
    for z in 0..n {
        let dec = ks_decompose_one_n(poly[z], level_count);
        for k in 0..level_count {
            digits[k][z] = dec[k];
        }
    }
    digits
}

// ═══════════════════════════════════════════════════════════════════
//  NGS ciphertext (NTRU Gadget Samples) for key switching
// ═══════════════════════════════════════════════════════════════════

/// NGS ciphertext: variable number of NTRU ciphertexts (in torus form).
pub struct NgsCiphertext {
    pub cts: Vec<Vec<u64>>,
}

/// NGS in FFT domain.
pub struct NgsFft {
    pub cts_fft: Vec<FftPoly>,
}

/// Generate NGS encrypting `msg_mod` with `level_count` levels.
///
/// NGS_{f}(msg) = { NTRU_{f}(g_j · msg) }_{j=0}^{level_count-1}
pub fn gen_ngs_n(
    sk: &NtruSecretKey,
    msg_mod: &[u64],
    level_count: usize,
    rng: &mut impl Rng,
) -> NgsCiphertext {
    let mut cts = Vec::with_capacity(level_count);
    for j in 0..level_count {
        let g_j = ks_gadget_mod(j);
        let mut scaled = poly_scalar_mul(msg_mod, g_j);
        poly_mod_pow2(&mut scaled, NTRU_LOG_Q);
        let ct = ntru_encrypt_std(sk, &scaled, rng, NGS_NOISE_STD);
        cts.push(ct);
    }
    NgsCiphertext { cts }
}

/// Generate NGS with default (approximate) level count.
pub fn gen_ngs(sk: &NtruSecretKey, msg_mod: &[u64], rng: &mut impl Rng) -> NgsCiphertext {
    gen_ngs_n(sk, msg_mod, KS_LEVEL, rng)
}

/// Convert NGS to FFT domain for fast key switching.
pub fn ngs_to_fft(ngs: &NgsCiphertext, plan: &NegacyclicFftPlan) -> NgsFft {
    let cts_fft = ngs
        .cts
        .iter()
        .map(|ct| {
            let mut fft = plan.alloc_fft_poly();
            plan.forward_torus_into::<u64>(ct, &mut fft);
            fft
        })
        .collect();
    NgsFft { cts_fft }
}

// ═══════════════════════════════════════════════════════════════════
//  NTRU key switching (FFT-based)
// ═══════════════════════════════════════════════════════════════════

/// Generate KSK from sk_in to sk_out: NGS_{f_out}(f_in).
///
/// Encrypts the source secret key f_in under the target key f_out.
/// After key switching: result · f_out = f_in · Σ g_j d_j ≈ f_in · ct_in = m + e.
pub fn gen_ksk(sk_in: &NtruSecretKey, sk_out: &NtruSecretKey, rng: &mut impl Rng) -> NgsCiphertext {
    gen_ngs(sk_out, &sk_in.f, rng)
}

/// Key switch ct (torus) using the given FFT-domain NGS.
///
/// `result_torus = Σ_j decompose_j(ct) ⊛ KSK_fft[j]`
/// where ⊛ is the (integer × torus) negacyclic convolution.
/// Uses `ksk_fft.cts_fft.len()` levels automatically.
pub fn ntru_key_switch(ct_torus: &[u64], ksk_fft: &NgsFft, plan: &NegacyclicFftPlan) -> Vec<u64> {
    use super::rlwe::fft_mul_acc_2layer;

    let level_count = ksk_fft.cts_fft.len();
    let base = 1u64 << KS_BASE_LOG;
    let half = base >> 1;
    let mask = base - 1;

    let mut acc = plan.alloc_fft_poly();
    acc.clear();

    if level_count == 2 {
        let mut d0_buf = vec![0u64; D];
        let mut d1_buf = vec![0u64; D];
        for z in 0..ct_torus.len().min(D) {
            let mut state = ct_torus[z];
            let shift1 = 64 - 2 * KS_BASE_LOG;
            let mut d1 = (state >> shift1) & mask;
            if d1 >= half {
                d1 = d1.wrapping_sub(base);
                state = state.wrapping_add(base << shift1);
            }
            d1_buf[z] = d1;
            let shift0 = 64 - KS_BASE_LOG;
            let mut d0 = (state >> shift0) & mask;
            if d0 >= half {
                d0 = d0.wrapping_sub(base);
            }
            d0_buf[z] = d0;
        }
        let mut d0_fft = plan.alloc_fft_poly();
        let mut d1_fft = plan.alloc_fft_poly();
        plan.forward_integer_into::<u64>(&d0_buf, &mut d0_fft);
        plan.forward_integer_into::<u64>(&d1_buf, &mut d1_fft);
        fft_mul_acc_2layer(
            &mut acc,
            &d0_fft,
            &ksk_fft.cts_fft[0],
            &d1_fft,
            &ksk_fft.cts_fft[1],
        );
    } else {
        let digits = ks_decompose_poly_n(ct_torus, level_count);
        let mut digit_fft = plan.alloc_fft_poly();
        for k in 0..level_count {
            let digit_u64: Vec<u64> = digits[k].iter().map(|&d| d as u64).collect();
            plan.forward_integer_into::<u64>(&digit_u64, &mut digit_fft);
            for (a, (&d, &n)) in acc
                .data
                .iter_mut()
                .zip(digit_fft.data.iter().zip(ksk_fft.cts_fft[k].data.iter()))
            {
                *a += d * n;
            }
        }
    }

    let mut result = vec![0u64; D];
    plan.backward_torus_inplace::<u64>(&mut acc, &mut result);
    result
}

// ═══════════════════════════════════════════════════════════════════
//  NTRU homomorphic automorphism
// ═══════════════════════════════════════════════════════════════════

/// Generate automorphism key for X → X^k.
///
/// Encrypts f(X^k) under f(X). No polynomial inversion needed for f(X^k).
pub fn gen_auto_key(sk: &NtruSecretKey, auto_index: usize, rng: &mut impl Rng) -> NgsCiphertext {
    let f_auto = automorph_u64(&sk.f, auto_index);
    gen_ngs(sk, &f_auto, rng)
}

/// Homomorphic automorphism: X → X^k.
pub fn ntru_automorphism(
    ct_torus: &[u64],
    auto_index: usize,
    auto_ksk_fft: &NgsFft,
    plan: &NegacyclicFftPlan,
) -> Vec<u64> {
    let ct_perm = automorph_u64(ct_torus, auto_index);
    ntru_key_switch(&ct_perm, auto_ksk_fft, plan)
}

/// Multiply an NTRU ciphertext by a small centered plaintext polynomial.
///
/// The ciphertext is a torus polynomial, whereas `plaintext` contains signed
/// integer coefficients represented in two's complement. The argument order
/// is therefore significant for the FFT backend.
pub fn ntru_mul_plaintext(
    ct_torus: &[u64],
    plaintext: &[u64],
    plan: &NegacyclicFftPlan,
) -> Vec<u64> {
    assert_eq!(ct_torus.len(), D);
    assert_eq!(plaintext.len(), D);
    plan.negacyclic_convolution::<u64>(ct_torus, plaintext)
}

/// Sum products whose ciphertext and plaintext operands are already in the
/// Fourier domain.
///
/// This evaluates the same ring sum as repeated calls to
/// [`ntru_mul_plaintext`], while reusing the forward transforms and applying
/// a single inverse transform to the accumulated result.
pub fn ntru_mul_plaintext_sum_fft(
    ciphertexts_fft: &[FftPoly],
    plaintexts_fft: &[FftPoly],
    plan: &NegacyclicFftPlan,
) -> Vec<u64> {
    assert_eq!(ciphertexts_fft.len(), plaintexts_fft.len());
    assert!(!ciphertexts_fft.is_empty());

    let mut accumulator = plan.alloc_fft_poly();
    for (ciphertext_fft, plaintext_fft) in ciphertexts_fft.iter().zip(plaintexts_fft) {
        plan.pointwise_mul_accumulate(&mut accumulator, ciphertext_fft, plaintext_fft);
    }

    let mut result = vec![0_u64; D];
    plan.backward_torus_inplace(&mut accumulator, &mut result);
    result
}

/// Modulus-switch a torus coefficient from 2^64 to 2^63 and lift its
/// canonical residue back to the 2^64 torus.
///
/// This operation divides the encoded message and its error by two. It is
/// the normalization used before the trace-like sum in each upper
/// PackRLWEs merge.
#[inline]
fn mod_switch_raise_half(value: u64) -> u64 {
    const HALF_MODULUS_MASK: u64 = (1u64 << 63) - 1;
    ((value >> 1).wrapping_add(value & 1)) & HALF_MODULUS_MASK
}

fn poly_mod_switch_raise_half(poly: &[u64]) -> Vec<u64> {
    poly.iter()
        .map(|&coefficient| mod_switch_raise_half(coefficient))
        .collect()
}

/// Upper-tree PackRLWEs merge with per-level modulus switching.
pub fn ntru_ms_pack(
    cts: &[Vec<u64>],
    start_level: usize,
    auto_keys: &std::collections::HashMap<usize, NgsFft>,
    plan: &NegacyclicFftPlan,
) -> Vec<u64> {
    assert!(
        !cts.is_empty() && cts.len().is_power_of_two(),
        "ntru_ms_pack requires a nonempty power-of-two number of ciphertexts"
    );
    assert!(
        cts.iter().all(|ciphertext| ciphertext.len() == D),
        "each NTRU ciphertext must have ring degree D"
    );

    let mut current = cts.to_vec();
    let log_count = current.len().trailing_zeros() as usize;

    for local_level in 0..log_count {
        let absolute_level = start_level + local_level;
        let exponent = absolute_level + 1;
        assert!(exponent <= D.trailing_zeros() as usize);

        let auto_index = (1usize << exponent) + 1;
        let shift = D >> exponent;
        let auto_key = auto_keys
            .get(&auto_index)
            .unwrap_or_else(|| panic!("missing NTRU automorphism key {auto_index}"));

        let mut next = Vec::with_capacity(current.len() / 2);
        for pair in current.chunks_exact(2) {
            let shifted_right = poly_mul_x_pow(&pair[1], shift);
            let difference: Vec<u64> = pair[0]
                .iter()
                .zip(&shifted_right)
                .map(|(&left, &right)| left.wrapping_sub(right))
                .collect();
            let normalized = poly_mod_switch_raise_half(&difference);
            let automorphed = ntru_automorphism(&normalized, auto_index, auto_key, plan);

            let merged: Vec<u64> = normalized
                .iter()
                .zip(&automorphed)
                .zip(&shifted_right)
                .map(|((&left, &aut), &right)| left.wrapping_add(aut).wrapping_add(right))
                .collect();
            next.push(merged);
        }
        current = next;
    }

    current.pop().unwrap()
}

/// Multiply polynomial by X^shift in the negacyclic ring Z[X]/(X^D+1).
fn poly_mul_x_pow(poly: &[u64], shift: usize) -> Vec<u64> {
    let n = poly.len();
    let shift = shift % (2 * n);
    let mut out = vec![0u64; n];
    for i in 0..n {
        let src = (i + 2 * n - shift) % (2 * n);
        if src < n {
            out[i] = poly[src];
        } else {
            out[i] = 0u64.wrapping_sub(poly[src - n]);
        }
    }
    out
}

/// Generate an NGS encryption of 1 for RLWE-to-NTRU conversion.
pub fn gen_aux_ngs_level(sk: &NtruSecretKey, rng: &mut impl Rng, level: usize) -> NgsCiphertext {
    let mut one_mod = vec![0u64; D];
    one_mod[0] = 1;
    gen_ngs_n(sk, &one_mod, level, rng)
}

use super::params::P;

/// Decrypt a packed NTRU ciphertext and decode messages with the PIR plaintext
/// modulus P = 2^{P_LOG2}.
///
/// After NTRU packing at q=2^45, the torus encoding is Δ_torus = 2^{64-P_LOG2} = 2^48.
/// This matches the original RLWE encoding because the modswitch preserves the
/// torus representation.
pub fn ntru_pir_decrypt_decode(sk: &NtruSecretKey, ct_torus: &[u64], num_slots: usize) -> Vec<u64> {
    let dec = ntru_decrypt(sk, ct_torus);
    let delta_torus = 1u64 << (64 - P_LOG2);
    (0..num_slots)
        .map(|i| dec[i].wrapping_add(delta_torus >> 1) >> (64 - P_LOG2) & (P - 1))
        .collect()
}

/// Rescale a torus-form NTRU coefficient to Q_DECOMPOSE for the second layer.
///
/// The torus value v_torus represents v_mod/2^45 = v_torus/2^64. This function
/// computes round(v_mod · Q_DECOMPOSE / 2^45), which equals
/// round(v_torus · Q_DECOMPOSE / 2^64).
#[inline]
pub fn ntru_rescale_for_decompose(v_torus: u64, q_decompose: u64) -> u64 {
    let signed = v_torus as i64;
    let val = (signed as i128) * (q_decompose as i128);
    let half: i128 = 1i128 << 63;
    let rounded = if signed >= 0 {
        (val + half) >> 64
    } else {
        (val - half) >> 64
    };
    let q = q_decompose as i128;
    ((rounded % q + q) % q) as u64
}

// ═══════════════════════════════════════════════════════════════════
//  Tests
// ═══════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    // ── Polynomial inverse ──

    #[test]
    fn almost_inverse_mod_two_works() {
        let mut rng = ChaCha20Rng::seed_from_u64(42);
        let mut found = 0;
        for _ in 0..20 {
            let f = gen_noise_poly_mod(&mut rng);
            if let Some(inv) = almost_inverse_mod_two(&f) {
                // Verify: f * inv ≡ 1 mod 2 in Z_2[X]/(X^D+1)
                let product = naive_poly_mul(&f, &inv);
                assert_eq!(product[0] & 1, 1, "constant term must be 1 mod 2");
                for i in 1..D {
                    assert_eq!(product[i] & 1, 0, "coeff[{i}] must be 0 mod 2");
                }
                found += 1;
                if found >= 3 {
                    break;
                }
            }
        }
        assert!(
            found >= 3,
            "should find at least 3 invertible keys in 20 tries, found {found}"
        );
    }

    #[test]
    fn polynomial_inverse_mod_pow2_works() {
        let mut rng = ChaCha20Rng::seed_from_u64(100);
        let power = NTRU_LOG_Q;
        let mut found = 0;
        for _ in 0..20 {
            let f = gen_noise_poly_mod(&mut rng);
            if let Some(inv) = polynomial_inverse_mod_pow2(&f, power) {
                let mut product = naive_poly_mul(&f, &inv);
                if power < 64 {
                    poly_mod_pow2(&mut product, power);
                }
                assert_eq!(product[0], 1, "constant term must be 1 mod 2^{power}");
                for i in 1..D {
                    assert_eq!(product[i], 0, "coeff[{i}] must be 0 mod 2^{power}");
                }
                found += 1;
                if found >= 3 {
                    break;
                }
            }
        }
        assert!(
            found >= 3,
            "should find at least 3 invertible keys, found {found}"
        );
    }

    // ── Key generation ──

    #[test]
    fn ntru_keygen_works() {
        let mut rng = ChaCha20Rng::seed_from_u64(1);
        let sk = gen_ntru_secret_key(&mut rng);
        let mut product = naive_poly_mul(&sk.f, &sk.f_inv);
        poly_mod_pow2(&mut product, NTRU_LOG_Q);
        assert_eq!(product[0], 1);
        for i in 1..D {
            assert_eq!(product[i], 0);
        }
    }

    // ── Encrypt / Decrypt ──

    #[test]
    fn ntru_encrypt_decrypt_scalar() {
        let mut rng = ChaCha20Rng::seed_from_u64(2);
        let sk = gen_ntru_secret_key(&mut rng);

        for m_val in [0, 1, 2, 7, 15, 255, 1024, 32767, NTRU_MSG_MOD - 1] {
            let mut mu_mod = vec![0u64; D];
            mu_mod[0] = ntru_encode_mod(m_val);
            let ct = ntru_encrypt(&sk, &mu_mod, &mut rng);
            let dec = ntru_decrypt(&sk, &ct);
            let recovered = ntru_decode(dec[0]);
            assert_eq!(m_val, recovered, "m={m_val}, dec[0]={:#018x}", dec[0]);
        }
    }

    #[test]
    fn ntru_encrypt_decrypt_poly() {
        let mut rng = ChaCha20Rng::seed_from_u64(3);
        let sk = gen_ntru_secret_key(&mut rng);

        let mut mu_mod = vec![0u64; D];
        for i in 0..64 {
            mu_mod[i] = ntru_encode_mod((i as u64) % NTRU_MSG_MOD);
        }
        let ct = ntru_encrypt(&sk, &mu_mod, &mut rng);
        let dec = ntru_decrypt(&sk, &ct);
        for i in 0..64 {
            let expected = (i as u64) % NTRU_MSG_MOD;
            let recovered = ntru_decode(dec[i]);
            assert_eq!(expected, recovered, "slot {i}");
        }
    }

    // ── Key switching ──

    #[test]
    fn ntru_key_switch_works() {
        let plan = NegacyclicFftPlan::new(D);
        let mut rng = ChaCha20Rng::seed_from_u64(4);
        let sk1 = gen_ntru_secret_key(&mut rng);
        let sk2 = gen_ntru_secret_key(&mut rng);

        let m_val = 7u64;
        let mut mu_mod = vec![0u64; D];
        mu_mod[0] = ntru_encode_mod(m_val);
        let ct1 = ntru_encrypt(&sk1, &mu_mod, &mut rng);

        let dec1 = ntru_decrypt(&sk1, &ct1);
        assert_eq!(ntru_decode(dec1[0]), m_val, "pre-switch");

        let ksk = gen_ksk(&sk1, &sk2, &mut rng);
        let ksk_fft = ngs_to_fft(&ksk, &plan);
        let ct2 = ntru_key_switch(&ct1, &ksk_fft, &plan);
        let dec2 = ntru_decrypt(&sk2, &ct2);
        assert_eq!(ntru_decode(dec2[0]), m_val, "post-switch");
    }

    // ── Automorphism ──

    #[test]
    fn ntru_automorphism_works() {
        let plan = NegacyclicFftPlan::new(D);
        let mut rng = ChaCha20Rng::seed_from_u64(5);
        let sk = gen_ntru_secret_key(&mut rng);

        let mut mu_mod = vec![0u64; D];
        for i in 0..16 {
            mu_mod[i] = ntru_encode_mod(((i + 1) as u64) % NTRU_MSG_MOD);
        }
        let ct = ntru_encrypt(&sk, &mu_mod, &mut rng);

        let auto_idx = 3usize;
        let ak = gen_auto_key(&sk, auto_idx, &mut rng);
        let ak_fft = ngs_to_fft(&ak, &plan);
        let ct_auto = ntru_automorphism(&ct, auto_idx, &ak_fft, &plan);

        let dec = ntru_decrypt(&sk, &ct_auto);
        let mu_torus = poly_mod_to_torus(&mu_mod);
        let mu_auto = automorph_u64(&mu_torus, auto_idx);
        for i in 0..D {
            let expected = ntru_decode(mu_auto[i]);
            let recovered = ntru_decode(dec[i]);
            if expected != 0 || recovered != 0 {
                assert_eq!(expected, recovered, "auto slot {i}");
            }
        }
    }
}
