//! Verify the three-level NTRU PackRLWEs merge used in SPP Phase 3.

use std::collections::HashMap;

use ntpir::fft::NegacyclicFftPlan;
use ntpir::pir_fft::ntru::{
    gen_auto_key, gen_ntru_secret_key, ngs_to_fft, ntru_decrypt, ntru_encrypt, ntru_ms_pack,
    NgsFft, NTRU_LOG_Q, TORUS_SCALING,
};
use ntpir::pir_fft::params::D;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;

const P_SPP: u64 = 31;
const U: usize = 8;
const BETA: usize = 8;
const BASE_MESSAGES: [u64; BETA] = [0, 1, 15, 16, 30, 7, 24, 12];
const NUM_TRIALS: usize = 10;

fn q_n() -> u64 {
    1_u64 << NTRU_LOG_Q
}

fn delta_spp_mod() -> u64 {
    q_n() / P_SPP
}

fn delta_spp_torus() -> u64 {
    delta_spp_mod() * TORUS_SCALING
}

fn decode_mod_31_torus(phase: u64) -> u64 {
    ((((phase as u128) * (P_SPP as u128) + (1_u128 << 63)) >> 64) as u64) % P_SPP
}

fn bit_reverse(mut value: usize, bits: usize) -> usize {
    let mut reversed = 0;
    for _ in 0..bits {
        reversed = (reversed << 1) | (value & 1);
        value >>= 1;
    }
    reversed
}

fn assert_decodes(
    label: &str,
    secret_key: &ntpir::pir_fft::ntru::NtruSecretKey,
    ciphertext: &[u64],
    expected: &[(usize, u64)],
    require_other_coefficients_zero: bool,
) -> u64 {
    let phase = ntru_decrypt(secret_key, ciphertext);
    let mut expected_by_coefficient = vec![0_u64; D];
    let mut is_payload = vec![false; D];
    for &(coefficient, message) in expected {
        expected_by_coefficient[coefficient] = message;
        is_payload[coefficient] = true;
    }

    let mut max_noise = 0_u64;
    for (coefficient, (&actual_phase, &message)) in
        phase.iter().zip(&expected_by_coefficient).enumerate()
    {
        if !is_payload[coefficient] && !require_other_coefficients_zero {
            continue;
        }
        let recovered = decode_mod_31_torus(actual_phase);
        assert_eq!(
            recovered, message,
            "{label}: coefficient {coefficient}, expected {message}, recovered {recovered}"
        );

        let expected_phase = delta_spp_torus().wrapping_mul(message);
        let noise = actual_phase.wrapping_sub(expected_phase) as i64;
        max_noise = max_noise.max(noise.unsigned_abs());
    }
    max_noise
}

fn main() {
    assert_eq!(q_n(), P_SPP * delta_spp_mod() + 1);

    let plan = NegacyclicFftPlan::new(D);
    let auto_indices = [513_usize, 1025, 2049];
    let mut global_one_level_noise = 0_u64;
    let mut global_three_level_noise = 0_u64;

    for trial in 0..NUM_TRIALS {
        let mut rng = ChaCha20Rng::seed_from_u64(0x4e54_5255_4d53_5031_u64 ^ trial as u64);
        let secret_key = gen_ntru_secret_key(&mut rng);

        let mut auto_keys: HashMap<usize, NgsFft> = HashMap::new();
        for auto_index in auto_indices {
            let key = gen_auto_key(&secret_key, auto_index, &mut rng);
            auto_keys.insert(auto_index, ngs_to_fft(&key, &plan));
        }

        let messages: Vec<u64> = BASE_MESSAGES
            .iter()
            .map(|&message| (message + 3 * trial as u64) % P_SPP)
            .collect();
        let mut ciphertexts = Vec::with_capacity(BETA);
        for &message in &messages {
            let mut plaintext = vec![0_u64; D];
            plaintext[0] = delta_spp_mod() * message;
            ciphertexts.push(ntru_encrypt(&secret_key, &plaintext, &mut rng));
        }

        let one_level = ntru_ms_pack(&ciphertexts[..2], U, &auto_keys, &plan);
        global_one_level_noise = global_one_level_noise.max(assert_decodes(
            "one-level PackRLWEs merge",
            &secret_key,
            &one_level,
            &[(0, messages[0]), (4, messages[1])],
            false,
        ));

        let three_levels = ntru_ms_pack(&ciphertexts, U, &auto_keys, &plan);
        let expected: Vec<(usize, u64)> = messages
            .iter()
            .enumerate()
            .map(|(index, &message)| (bit_reverse(index, 3), message))
            .collect();
        global_three_level_noise = global_three_level_noise.max(assert_decodes(
            "three-level PackRLWEs merge",
            &secret_key,
            &three_levels,
            &expected,
            true,
        ));
    }

    println!(
        "PASS one-level payloads over {NUM_TRIALS} trials: max |noise| = 2^{:.2}",
        (global_one_level_noise as f64).log2()
    );
    println!(
        "PASS SPP upper tree over {NUM_TRIALS} trials: u={U}, beta={BETA}, automorphisms={auto_indices:?}, max |noise| = 2^{:.2}",
        (global_three_level_noise as f64).log2()
    );
}
