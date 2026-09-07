//! FFT-friendly PIR parameters for q = 2^64.
//!
//! All RLWE/LWE arithmetic is wrapping u64 — no Barrett reduction, no CRT.

/// Ring polynomial degree (must be power of two).
pub const D: usize = 2048;
pub const D_LOG2: usize = 11; // log2(D)

/// Ciphertext modulus q = 2^64 (implicit via wrapping u64).
pub const Q_BITS: u32 = 64;

/// Plaintext modulus.
pub const P_LOG2: u32 = 16;
pub const P: u64 = 1u64 << P_LOG2;

/// Encoding scale factor Δ = ⌊q/p⌋ = 2^(64-16) = 2^48.
pub const DELTA: u64 = 1u64 << (Q_BITS - P_LOG2);

// ── Approximate signed gadget decomposition parameters ──

/// Number of decomposition levels.
pub const T_EXP: usize = 2;
/// Bits per digit.
pub const BASE_LOG2: usize = 16;
/// Digit base B = 2^β.
pub const BASE: u64 = 1u64 << BASE_LOG2;
pub const HALF_BASE: u64 = BASE >> 1;
pub const BASE_MASK: u64 = BASE - 1;
/// Total represented bits = ℓ × β.
pub const REP_BITS: usize = T_EXP * BASE_LOG2; // 32
/// Non-represented (truncated) bits = 64 − ℓβ.
pub const NON_REP_BITS: usize = Q_BITS as usize - REP_BITS; // 32

// ── Noise ──

/// Standard deviation of the coefficient-wise discrete Gaussian used for
/// LWE/RLWE encryption errors and RLWE key-switching-key errors.
pub const RLWE_NOISE_STD: f64 = 4.1e3;

// ── Optimization tuning ──

/// Cache-tiling block size for TRANSFORM phase.
pub const TRANSFORM_TILE: usize = 32;
/// Batched backward-FFT interval for ONLINE accumulation.
pub const ONLINE_BATCH: usize = 256;

// ── Intermediate modulus for digit decomposition ──

/// Intermediate modulus q' for rescaling NTRU ciphertext coefficients
/// before decomposition.
pub const Q_DECOMPOSE_BITS: usize = 30;
pub const Q_DECOMPOSE: u64 = 1u64 << Q_DECOMPOSE_BITS;

/// Plaintext modulus used by SPP.
pub const P_SPP: u64 = 31;

/// Number of base-31 digits representing one coefficient modulo Q_DECOMPOSE.
pub const TAU: usize = 7;

/// Gadget scalar g_j = 2^{η + j·β}.
#[inline]
pub const fn gadget_scalar(j: usize) -> u64 {
    1u64 << (NON_REP_BITS + j * BASE_LOG2)
}
