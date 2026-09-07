//! NTPIR
//!
//! This crate implements the NTPIR protocol, which replaces RLWE with NTRU
//! as the intermediate ciphertext format in the Double PIR paradigm.
//!
//! Key components:
//!   - Pack-then-Switch: LWE → RLWE (InspiRING) → NTRU (key switch)
//!   - Split-Point Picking (SPP): fused column selection + response packing
//!   - FFT arithmetic over Z_{2^64} with approximate gadget decomposition

/// AVX-512 FFT negacyclic convolution over Z_{2^64}
pub mod fft;
/// FFT-based PIR modules (NTPIR core implementation)
pub mod pir_fft;
