//! Verify a genuine NTRU encryption of a p_SPP = 31 unit-vector query.
//!
//! This test deliberately stops before HomAut/MS-Pack.  It checks that the
//! Gaussian, invertible NTRU secret and numerator encoding
//! Delta_SPP = floor(2^45 / 31) are internally consistent.

use ntpir::pir_fft::ntru::{
    gen_ntru_secret_key, ntru_decrypt, ntru_encrypt, NTRU_LOG_Q, NTRU_NOISE_STD,
};
use ntpir::pir_fft::params::D;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;

const P_SPP: u64 = 31;
const QUERY_LEN: usize = 256;
const QUERY_POSITIONS: [usize; 8] = [0, 1, 17, 73, 127, 191, 254, 255];

fn q_n() -> u64 {
    1_u64 << NTRU_LOG_Q
}

fn q_mask() -> u64 {
    q_n() - 1
}

fn delta_spp() -> u64 {
    q_n() / P_SPP
}

fn torus_to_mod_q(value: u64) -> u64 {
    value >> (64 - NTRU_LOG_Q)
}

fn centered_mod_q(value: u64) -> i64 {
    let reduced = value & q_mask();
    if reduced >= q_n() / 2 {
        reduced as i64 - q_n() as i64
    } else {
        reduced as i64
    }
}

fn decode_mod_31(phase: u64) -> u64 {
    let numerator = (phase as u128) * (P_SPP as u128) + (q_n() as u128 / 2);
    ((numerator / q_n() as u128) as u64) % P_SPP
}

fn main() {
    assert_eq!(q_n(), P_SPP * delta_spp() + 1);

    let mut rng = ChaCha20Rng::seed_from_u64(0x4e54_5049_5233_31);
    let sk = gen_ntru_secret_key(&mut rng);

    let centered_secret: Vec<i64> =
        sk.f.iter()
            .map(|&coefficient| centered_mod_q(coefficient))
            .collect();
    assert!(
        centered_secret
            .iter()
            .any(|coefficient| coefficient.abs() > 1),
        "the NTRU secret unexpectedly has only binary/ternary coefficients"
    );
    let mean = centered_secret.iter().map(|&x| x as f64).sum::<f64>() / D as f64;
    let second_moment = centered_secret
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        / D as f64;
    let empirical_std = (second_moment - mean * mean).sqrt();
    assert!(
        (18.0..=28.0).contains(&empirical_std),
        "unexpected empirical secret standard deviation: {empirical_std}"
    );

    let mut global_max_noise = 0_i64;
    for &selected in &QUERY_POSITIONS {
        let mut message = vec![0_u64; D];
        message[selected] = delta_spp();

        let ciphertext = ntru_encrypt(&sk, &message, &mut rng);
        let phase_torus = ntru_decrypt(&sk, &ciphertext);

        for (index, &coefficient) in phase_torus.iter().enumerate() {
            let phase = torus_to_mod_q(coefficient);
            let expected_message = u64::from(index == selected);
            let expected_phase = expected_message * delta_spp();
            let noise = centered_mod_q(phase.wrapping_sub(expected_phase));
            global_max_noise = global_max_noise.max(noise.abs());

            if index < QUERY_LEN {
                assert_eq!(
                    decode_mod_31(phase),
                    expected_message,
                    "query decode mismatch: selected={selected}, coefficient={index}"
                );
            } else {
                assert_eq!(
                    decode_mod_31(phase),
                    0,
                    "non-query coefficient decoded nonzero: selected={selected}, coefficient={index}"
                );
            }
        }
    }

    println!(
        "PASS Gaussian NTRU secret: D={D}, target sigma={NTRU_NOISE_STD}, empirical sigma={empirical_std:.3}"
    );
    println!(
        "PASS genuine p_SPP=31 NTRU unit queries: {} positions, Delta_SPP={}, max |noise|={}",
        QUERY_POSITIONS.len(),
        delta_spp(),
        global_max_noise
    );
}
