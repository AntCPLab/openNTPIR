//! End-to-end validation of one p_SPP=31 NTRU SPP response block.
//!
//! The test covers a genuine encrypted unit query, the shared HomAut calls,
//! the plaintext z-tree, multiplication of every z-polynomial in the root
//! node by alpha^{-1} modulo 31, all plaintext-ciphertext products, and the
//! PackRLWEs merge for the upper levels.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use ntpir::fft::{FftPoly, NegacyclicFftPlan};
use ntpir::pir_fft::ntru::{
    gen_auto_key, gen_aux_ngs_level, gen_ngs, gen_ntru_secret_key, ngs_to_fft, ntru_automorphism,
    ntru_decrypt, ntru_encrypt, ntru_key_switch, ntru_ms_pack, ntru_mul_plaintext,
    ntru_mul_plaintext_sum_fft, ntru_pir_decrypt_decode, ntru_rescale_for_decompose, NgsFft,
    KS_LEVEL, NTRU_LOG_Q, TORUS_SCALING,
};
use ntpir::pir_fft::packing::{gen_packing_key, packing_offline, packing_online};
use ntpir::pir_fft::params::{D, DELTA, P, P_SPP as P_SPP_U64, Q_DECOMPOSE, TAU};
use ntpir::pir_fft::rlwe::{gen_ternary_key, rlwe_encrypt};
use ntpir::pir_fft::server::{decompose_s4_base31, reconstruct_s4_base31, rescale_to_u64};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use std::hint::black_box;

const P_SPP: i64 = P_SPP_U64 as i64;
const HALF_P_SPP: i64 = 15;

#[derive(Clone, Copy)]
struct Configuration {
    c: usize,
    alpha: usize,
    beta: usize,
    expected_automorphisms: usize,
}

fn configuration() -> Configuration {
    let c = std::env::var("SPP_C")
        .ok()
        .map(|value| value.parse().expect("SPP_C must be an integer"))
        .unwrap_or(256);
    let default_alpha: usize = match c {
        16 => 8,
        64 => 16,
        128 | 256 | 512 | 1024 => 32,
        2048 => 64,
        _ => panic!("SPP_C must be one of 16, 64, 128, 256, 512, 1024, 2048"),
    };
    let alpha = std::env::var("SPP_ALPHA")
        .ok()
        .map(|value| {
            value
                .parse::<usize>()
                .expect("SPP_ALPHA must be an integer")
        })
        .unwrap_or(default_alpha);
    assert!(alpha.is_power_of_two());
    assert!(alpha <= c && c % alpha == 0);
    let beta = c / alpha;
    assert!(beta.is_power_of_two());

    Configuration {
        c,
        alpha,
        beta,
        expected_automorphisms: (alpha - 1) + 2 * (beta - 1),
    }
}

fn h(config: Configuration) -> usize {
    (D / config.c).trailing_zeros() as usize
}

fn lower_levels(config: Configuration) -> usize {
    config.alpha.trailing_zeros() as usize
}

fn u(config: Configuration) -> usize {
    h(config) + lower_levels(config)
}

fn query_column(config: Configuration) -> usize {
    let column = std::env::var("SPP_COLUMN")
        .ok()
        .map(|value| value.parse().expect("SPP_COLUMN must be an integer"))
        .unwrap_or_else(|| 73.min(config.c - 1));
    assert!(column < config.c, "SPP_COLUMN must be smaller than SPP_C");
    column
}

fn mod_p(value: i64) -> i64 {
    value.rem_euclid(P_SPP)
}

fn q_n() -> u64 {
    1_u64 << NTRU_LOG_Q
}

fn delta_spp_mod() -> u64 {
    q_n() / P_SPP as u64
}

fn delta_spp_torus() -> u64 {
    delta_spp_mod() * TORUS_SCALING
}

fn decode_mod_31_torus(phase: u64) -> u64 {
    ((((phase as u128) * (P_SPP as u128) + (1_u128 << 63)) >> 64) as u64) % P_SPP as u64
}

fn centered_mod_p(value: i64) -> i64 {
    let reduced = mod_p(value);
    if reduced > HALF_P_SPP {
        reduced - P_SPP
    } else {
        reduced
    }
}

fn inverse_mod_p(value: usize) -> i64 {
    (1..P_SPP)
        .find(|candidate| mod_p(value as i64 * candidate) == 1)
        .expect("alpha must be invertible modulo p_SPP")
}

fn scale_poly(poly: &[i64], scalar: i64) -> Vec<i64> {
    poly.iter()
        .map(|&coefficient| mod_p(coefficient * scalar))
        .collect()
}

fn poly_add(left: &[i64], right: &[i64]) -> Vec<i64> {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| mod_p(a + b))
        .collect()
}

fn poly_sub(left: &[i64], right: &[i64]) -> Vec<i64> {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| mod_p(a - b))
        .collect()
}

fn poly_mul_x_pow(poly: &[i64], shift: usize) -> Vec<i64> {
    let mut output = vec![0_i64; D];
    for (index, &coefficient) in poly.iter().enumerate() {
        let target = (index + shift) % (2 * D);
        if target < D {
            output[target] = mod_p(output[target] + coefficient);
        } else {
            output[target - D] = mod_p(output[target - D] - coefficient);
        }
    }
    output
}

fn automorph(poly: &[i64], index: usize) -> Vec<i64> {
    let mut output = vec![0_i64; D];
    for (coefficient_index, &coefficient) in poly.iter().enumerate() {
        let target = (coefficient_index * index) % (2 * D);
        if target < D {
            output[target] = mod_p(output[target] + coefficient);
        } else {
            output[target - D] = mod_p(output[target - D] - coefficient);
        }
    }
    output
}

fn build_input_polynomials(config: Configuration) -> Vec<Vec<i64>> {
    let rows_per_polynomial = D / config.c;
    let mut polynomials = Vec::with_capacity(config.c);

    for packed_row in 0..config.c {
        let mut polynomial = vec![0_i64; D];
        for row_offset in 0..rows_per_polynomial {
            let row = packed_row * rows_per_polynomial + row_offset;
            let mut encoded_row = vec![0_i64; D];
            for column in 0..config.c {
                let value = ((17 * row + 13 * column + 5) % P_SPP as usize) as i64 - HALF_P_SPP;
                if column == 0 {
                    encoded_row[0] = mod_p(value);
                } else {
                    encoded_row[D - column] = mod_p(-value);
                }
            }
            polynomial = poly_add(
                &polynomial,
                &poly_mul_x_pow(&encoded_row, row_offset * config.c),
            );
        }
        polynomials.push(polynomial);
    }
    polynomials
}

fn build_input_polynomials_from_matrix(
    matrix: &[Vec<i64>],
    config: Configuration,
) -> Vec<Vec<i64>> {
    assert_eq!(matrix.len(), D);
    assert!(matrix.iter().all(|row| row.len() == config.c));
    let rows_per_polynomial = D / config.c;
    let mut polynomials = Vec::with_capacity(config.c);

    for packed_row in 0..config.c {
        let mut polynomial = vec![0_i64; D];
        for row_offset in 0..rows_per_polynomial {
            let row = packed_row * rows_per_polynomial + row_offset;
            let mut encoded_row = vec![0_i64; D];
            for column in 0..config.c {
                let value = mod_p(matrix[row][column]);
                if column == 0 {
                    encoded_row[0] = value;
                } else {
                    encoded_row[D - column] = mod_p(-value);
                }
            }
            polynomial = poly_add(
                &polynomial,
                &poly_mul_x_pow(&encoded_row, row_offset * config.c),
            );
        }
        polynomials.push(polynomial);
    }
    polynomials
}

fn direct_lower_pack(mut current: Vec<Vec<i64>>, config: Configuration) -> Vec<i64> {
    for level in 0..lower_levels(config) {
        let exponent = h(config) + level + 1;
        let shift = D >> exponent;
        let auto_index = (1_usize << exponent) + 1;
        let mut next = Vec::with_capacity(current.len() / 2);
        for pair in current.chunks_exact(2) {
            let shifted_right = poly_mul_x_pow(&pair[1], shift);
            let sum = poly_add(&pair[0], &shifted_right);
            let difference = poly_sub(&pair[0], &shifted_right);
            next.push(poly_add(&sum, &automorph(&difference, auto_index)));
        }
        current = next;
    }
    current.pop().unwrap()
}

fn normalized_upper_pack(mut current: Vec<Vec<i64>>, config: Configuration) -> Vec<i64> {
    const INV_TWO_MOD_31: i64 = 16;
    for level in 0..config.beta.trailing_zeros() as usize {
        let exponent = u(config) + level + 1;
        let shift = D >> exponent;
        let auto_index = (1_usize << exponent) + 1;
        let mut next = Vec::with_capacity(current.len() / 2);
        for pair in current.chunks_exact(2) {
            let shifted_right = poly_mul_x_pow(&pair[1], shift);
            let difference = poly_sub(&pair[0], &shifted_right);
            let auto_difference = automorph(&difference, auto_index);
            let normalized_trace: Vec<i64> = difference
                .iter()
                .zip(&auto_difference)
                .map(|(&left, &right)| mod_p((left + right) * INV_TWO_MOD_31))
                .collect();
            next.push(poly_add(&normalized_trace, &shifted_right));
        }
        current = next;
    }
    current.pop().unwrap()
}

fn gal_elements(config: Configuration) -> Vec<usize> {
    let mut elements = vec![1_usize];
    for level in 0..lower_levels(config) {
        let auto_index = (1_usize << (h(config) + level + 1)) + 1;
        let previous_length = elements.len();
        for index in 0..previous_length {
            elements.push((elements[index] * auto_index) % (2 * D));
        }
    }
    assert_eq!(elements.len(), config.alpha);
    elements
}

fn z_tree_for_group(
    input_polynomials: &[Vec<i64>],
    output_group: usize,
    config: Configuration,
) -> HashMap<usize, Vec<i64>> {
    let mut bank: Vec<HashMap<usize, Vec<i64>>> = (0..config.alpha)
        .map(|index| {
            HashMap::from([(
                1_usize,
                input_polynomials[index * config.beta + output_group].clone(),
            )])
        })
        .collect();

    for level in 0..lower_levels(config) {
        let exponent = h(config) + level + 1;
        let shift = D >> exponent;
        let auto_index = (1_usize << exponent) + 1;
        let mut next = Vec::with_capacity(bank.len() / 2);
        for pair in bank.chunks_exact(2) {
            let mut merged = HashMap::new();
            for (&gamma, left) in &pair[0] {
                let right = pair[1].get(&gamma).unwrap();
                let shifted_right = poly_mul_x_pow(right, shift);
                assert!(merged
                    .insert(gamma, poly_add(left, &shifted_right))
                    .is_none());
                assert!(merged
                    .insert(
                        (gamma * auto_index) % (2 * D),
                        automorph(&poly_sub(left, &shifted_right), auto_index),
                    )
                    .is_none());
            }
            next.push(merged);
        }
        bank = next;
    }
    let mut result = bank.pop().unwrap();
    assert_eq!(result.len(), config.alpha);
    let alpha_inverse = inverse_mod_p(config.alpha);
    for polynomial in result.values_mut() {
        *polynomial = scale_poly(polynomial, alpha_inverse);
    }
    result
}

fn centered_plaintext(poly: &[i64]) -> Vec<u64> {
    poly.iter()
        .map(|&coefficient| centered_mod_p(coefficient) as u64)
        .collect()
}

fn benchmark_table3(
    config: Configuration,
    query: &[u64],
    gal: &[usize],
    auto_keys: &HashMap<usize, NgsFft>,
    plan: &NegacyclicFftPlan,
    block_count: usize,
    iterations: usize,
    warmup: usize,
) {
    let offline_iterations = std::env::var("NTPIR_TABLE3_OFFLINE_ITERS")
        .ok()
        .map(|value| {
            value
                .parse::<usize>()
                .expect("NTPIR_TABLE3_OFFLINE_ITERS must be an integer")
        })
        .unwrap_or(1);
    let mut offline_z_tree_total = Duration::ZERO;
    for _ in 0..offline_iterations {
        let offline_start = Instant::now();
        for _ in 0..block_count {
            let block_input_polynomials = build_input_polynomials(config);
            for output_group in 0..config.beta {
                black_box(z_tree_for_group(
                    &block_input_polynomials,
                    output_group,
                    config,
                ));
            }
        }
        offline_z_tree_total += offline_start.elapsed();
    }

    let z_groups_by_block: Vec<Vec<Vec<FftPoly>>> = (0..block_count)
        .map(|_| {
            let block_input_polynomials = build_input_polynomials(config);
            (0..config.beta)
                .map(|output_group| {
                    let z_tree = z_tree_for_group(&block_input_polynomials, output_group, config);
                    gal.iter()
                        .map(|auto_index| {
                            let polynomial = centered_plaintext(
                                z_tree
                                    .get(auto_index)
                                    .expect("z-tree must contain every query automorphism"),
                            );
                            plan.forward_integer(&polynomial)
                        })
                        .collect()
                })
                .collect()
        })
        .collect();

    let mut phase_one_total = Duration::ZERO;
    let mut phase_two_total = Duration::ZERO;
    let mut phase_three_total = Duration::ZERO;

    for round in 0..(warmup + iterations) {
        let phase_one_start = Instant::now();
        let mut query_images_fft = Vec::with_capacity(gal.len());
        for &auto_index in gal {
            let image = if auto_index == 1 {
                query.to_vec()
            } else {
                ntru_automorphism(query, auto_index, auto_keys.get(&auto_index).unwrap(), plan)
            };
            query_images_fft.push(plan.forward_torus(&image));
        }
        let phase_one_time = phase_one_start.elapsed();

        let phase_two_start = Instant::now();
        let mut blocks = Vec::with_capacity(block_count);
        for z_groups in &z_groups_by_block {
            let mut block = Vec::with_capacity(config.beta);
            for group in z_groups {
                block.push(ntru_mul_plaintext_sum_fft(&query_images_fft, group, plan));
            }
            blocks.push(block);
        }
        let phase_two_time = phase_two_start.elapsed();

        let phase_three_start = Instant::now();
        for block in &blocks {
            black_box(ntru_ms_pack(block, u(config), auto_keys, plan));
        }
        let phase_three_time = phase_three_start.elapsed();

        if round >= warmup {
            phase_one_total += phase_one_time;
            phase_two_total += phase_two_time;
            phase_three_total += phase_three_time;
        }
    }

    let denominator = iterations as f64;
    let offline_z_tree_ms =
        offline_z_tree_total.as_secs_f64() * 1_000.0 / offline_iterations as f64;
    let phase_one_ms = phase_one_total.as_secs_f64() * 1_000.0 / denominator;
    let phase_two_ms = phase_two_total.as_secs_f64() * 1_000.0 / denominator;
    let phase_three_ms = phase_three_total.as_secs_f64() * 1_000.0 / denominator;
    let z_tree_ms = phase_one_ms + phase_two_ms;
    let total_ms = z_tree_ms + phase_three_ms;

    println!(
        "TABLE3 c={} alpha={} beta={} blocks={} levels={} base=2^{} \
         iterations={} warmup={} automorphisms={} plaintext_products={}",
        config.c,
        config.alpha,
        config.beta,
        block_count,
        KS_LEVEL,
        ntpir::pir_fft::ntru::KS_BASE_LOG,
        iterations,
        warmup,
        (config.alpha - 1) + block_count * (config.beta - 1),
        block_count * config.c,
    );
    println!(
        "RESULT_TABLE3,c={},offline_z_tree_ms={:.6},phase1_ms={:.6},\
         phase2_ms={:.6},online_accum_ms={:.6},phase3_ms={:.6},online_total_ms={:.6}",
        config.c,
        offline_z_tree_ms,
        phase_one_ms,
        phase_two_ms,
        z_tree_ms,
        phase_three_ms,
        total_ms,
    );
}

fn naive_torus_times_integer(torus: &[u64], integer: &[u64]) -> Vec<u64> {
    let mut output = vec![0_u64; D];
    for (left_index, &left) in torus.iter().enumerate() {
        for (right_index, &right) in integer.iter().enumerate() {
            let product = left.wrapping_mul(right);
            let target = left_index + right_index;
            if target < D {
                output[target] = output[target].wrapping_add(product);
            } else {
                output[target - D] = output[target - D].wrapping_sub(product);
            }
        }
    }
    output
}

fn multiply_by_monomial(poly: &[i64], monomial: &[i64]) -> Vec<i64> {
    let nonzero: Vec<(usize, i64)> = monomial
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, coefficient)| coefficient != 0)
        .collect();
    assert_eq!(nonzero.len(), 1);
    let (shift, scalar) = nonzero[0];
    poly_mul_x_pow(poly, shift)
        .into_iter()
        .map(|coefficient| mod_p(coefficient * scalar))
        .collect()
}

fn evaluate_noise_and_correctness(
    secret_key: &ntpir::pir_fft::ntru::NtruSecretKey,
    ciphertext: &[u64],
    expected: &[i64],
    plaintext_scale: u64,
) -> (usize, u64, f64) {
    let phase = ntru_decrypt(secret_key, ciphertext);
    let phase_scale = delta_spp_torus().wrapping_mul(plaintext_scale);
    let mut max_noise = 0_u64;
    let mut squared_noise = 0_f64;
    let mut correct = 0_usize;

    for (&actual_phase, &expected_message) in phase.iter().zip(expected) {
        let expected_residue = mod_p(expected_message) as u64;
        let recovered = decode_mod_31_torus(actual_phase);
        correct += usize::from(recovered == expected_residue);

        let expected_centered = centered_mod_p(expected_message);
        let expected_phase = phase_scale.wrapping_mul(expected_centered as u64);
        let noise = actual_phase.wrapping_sub(expected_phase) as i64;
        max_noise = max_noise.max(noise.unsigned_abs());
        squared_noise += (noise as f64) * (noise as f64);
    }
    (
        correct,
        max_noise,
        (squared_noise / expected.len() as f64).sqrt(),
    )
}

fn spp_response(
    input_polynomials: &[Vec<i64>],
    query_message: &[i64],
    query_images_fft: &[FftPoly],
    auto_keys: &HashMap<usize, NgsFft>,
    plan: &NegacyclicFftPlan,
    config: Configuration,
) -> (Vec<u64>, Vec<i64>) {
    let gal = gal_elements(config);
    assert_eq!(query_images_fft.len(), gal.len());
    let mut lower_ciphertexts = Vec::with_capacity(config.beta);
    let mut lower_plaintexts = Vec::with_capacity(config.beta);

    for output_group in 0..config.beta {
        let z_tree = z_tree_for_group(input_polynomials, output_group, config);
        let z_polynomials_fft: Vec<FftPoly> = gal
            .iter()
            .map(|auto_index| {
                let polynomial = centered_plaintext(
                    z_tree
                        .get(auto_index)
                        .expect("z-tree must contain every query automorphism"),
                );
                plan.forward_integer(&polynomial)
            })
            .collect();
        let accumulator = ntru_mul_plaintext_sum_fft(query_images_fft, &z_polynomials_fft, plan);
        let mut via_z_plaintext = vec![0_i64; D];
        for (&auto_index, z_polynomial) in &z_tree {
            via_z_plaintext = poly_add(
                &via_z_plaintext,
                &multiply_by_monomial(z_polynomial, &automorph(query_message, auto_index)),
            );
        }

        let group: Vec<Vec<i64>> = (0..config.alpha)
            .map(|index| input_polynomials[index * config.beta + output_group].clone())
            .collect();
        let direct_leaves: Vec<Vec<i64>> = group
            .iter()
            .map(|polynomial| multiply_by_monomial(polynomial, query_message))
            .collect();
        let expected = scale_poly(
            &direct_lower_pack(direct_leaves, config),
            inverse_mod_p(config.alpha),
        );
        assert_eq!(
            via_z_plaintext, expected,
            "plaintext z-tree mismatch in group {output_group}"
        );
        lower_ciphertexts.push(accumulator);
        lower_plaintexts.push(expected);
    }

    let response = ntru_ms_pack(&lower_ciphertexts, u(config), auto_keys, plan);
    let expected = normalized_upper_pack(lower_plaintexts, config);
    (response, expected)
}

fn spp_expected_output(
    input_polynomials: &[Vec<i64>],
    query_message: &[i64],
    config: Configuration,
) -> Vec<i64> {
    let mut lower_plaintexts = Vec::with_capacity(config.beta);
    for output_group in 0..config.beta {
        let group: Vec<Vec<i64>> = (0..config.alpha)
            .map(|index| input_polynomials[index * config.beta + output_group].clone())
            .collect();
        let direct_leaves: Vec<Vec<i64>> = group
            .iter()
            .map(|polynomial| multiply_by_monomial(polynomial, query_message))
            .collect();
        lower_plaintexts.push(scale_poly(
            &direct_lower_pack(direct_leaves, config),
            inverse_mod_p(config.alpha),
        ));
    }
    normalized_upper_pack(lower_plaintexts, config)
}

fn spp_output_row_permutation(
    selected_column: usize,
    query_message: &[i64],
    config: Configuration,
) -> Vec<usize> {
    let mut output_digits = vec![vec![0_i64; D]; 3];
    let mut radix = 1_usize;
    for digit_index in 0..3 {
        let mut matrix = vec![vec![0_i64; config.c]; D];
        for row in 0..D {
            matrix[row][selected_column] = ((row / radix) % P_SPP as usize) as i64;
        }
        let input_polynomials = build_input_polynomials_from_matrix(&matrix, config);
        output_digits[digit_index] = spp_expected_output(&input_polynomials, query_message, config);
        radix *= P_SPP as usize;
    }

    let mut permutation = vec![0_usize; D];
    for output_row in 0..D {
        let mut input_row = 0_usize;
        let mut radix = 1_usize;
        for digit in &output_digits {
            input_row += mod_p(digit[output_row]) as usize * radix;
            radix *= P_SPP as usize;
        }
        assert!(input_row < D);
        permutation[output_row] = input_row;
    }
    let mut sorted = permutation.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..D).collect::<Vec<_>>());
    permutation
}

fn verify_complete_pipeline() {
    let config = configuration();
    assert_eq!(config.alpha * config.beta, config.c);
    assert_eq!(TAU, 7);
    assert!((P_SPP as u64).pow(TAU as u32) >= Q_DECOMPOSE);

    let plan = NegacyclicFftPlan::new(D);
    let trial = std::env::args()
        .nth(1)
        .map(|value| value.parse::<u64>().expect("trial must be an integer"))
        .unwrap_or(0);
    let mut rng = ChaCha20Rng::seed_from_u64(0x2219_31_7_3_12 ^ trial);

    let rlwe_secret = gen_ternary_key(&mut rng);
    let ntru_secret = gen_ntru_secret_key(&mut rng);
    let gamma: usize = std::env::var("NTPIR_GAMMA")
        .ok()
        .map(|value| value.parse().expect("NTPIR_GAMMA must be an integer"))
        .unwrap_or(64);
    assert!(gamma.is_power_of_two() && gamma <= D / 2);
    let messages: Vec<u64> = (0..gamma).map(|i| (17 * i as u64 + 3) % P).collect();

    let packing_key = gen_packing_key(&rlwe_secret, gamma, &plan, &mut rng);
    let mut lwe_a = Vec::with_capacity(gamma);
    let mut lwe_b = Vec::with_capacity(gamma);
    for &message in &messages {
        let mut plaintext = vec![0_u64; D];
        plaintext[0] = message.wrapping_mul(DELTA);
        let (a, b) = rlwe_encrypt(&rlwe_secret, &plaintext, &plan, &mut rng);
        lwe_a.push(a);
        lwe_b.push(b[0]);
    }
    let offline = packing_offline(&lwe_a, &packing_key, &plan);
    let packed_b = packing_online(&lwe_b, &offline, &packing_key, &plan);
    let packed_a = offline.packed_a;

    let conversion_b = ngs_to_fft(&gen_aux_ngs_level(&ntru_secret, &mut rng, KS_LEVEL), &plan);
    let conversion_a = ngs_to_fft(&gen_ngs(&ntru_secret, &rlwe_secret, &mut rng), &plan);
    let switched_b = ntru_key_switch(&packed_b, &conversion_b, &plan);
    let switched_a = ntru_key_switch(&packed_a, &conversion_a, &plan);
    let selected_ciphertext: Vec<u64> = switched_b
        .iter()
        .zip(&switched_a)
        .map(|(&b, &a)| b.wrapping_add(a))
        .collect();
    assert_eq!(
        ntru_pir_decrypt_decode(&ntru_secret, &selected_ciphertext, gamma),
        messages,
        "Stage 2 output failed before decomposition"
    );

    let selected_column = query_column(config);
    let mut intermediate_ciphertexts: Vec<Vec<u64>> = (0..config.c)
        .map(|_| (0..D).map(|_| rng.gen::<u64>()).collect())
        .collect();
    intermediate_ciphertexts[selected_column] = selected_ciphertext;

    let gal = gal_elements(config);
    let mut required_indices = gal.clone();
    for level in 0..config.beta.trailing_zeros() as usize {
        required_indices.push((1_usize << (u(config) + level + 1)) + 1);
    }
    required_indices.sort_unstable();
    required_indices.dedup();
    let mut auto_keys = HashMap::new();
    for auto_index in required_indices.into_iter().filter(|&index| index != 1) {
        auto_keys.insert(
            auto_index,
            ngs_to_fft(&gen_auto_key(&ntru_secret, auto_index, &mut rng), &plan),
        );
    }

    let mut query_plaintext = vec![0_u64; D];
    query_plaintext[selected_column] = delta_spp_mod();
    let query = ntru_encrypt(&ntru_secret, &query_plaintext, &mut rng);
    let mut query_message = vec![0_i64; D];
    query_message[selected_column] = 1;
    let output_row_permutation =
        spp_output_row_permutation(selected_column, &query_message, config);
    let mut query_images_fft = Vec::with_capacity(gal.len());
    for &auto_index in &gal {
        let image = if auto_index == 1 {
            query.clone()
        } else {
            ntru_automorphism(
                &query,
                auto_index,
                auto_keys.get(&auto_index).unwrap(),
                &plan,
            )
        };
        query_images_fft.push(plan.forward_torus(&image));
    }

    let decomposed = decompose_s4_base31(&intermediate_ciphertexts, D, config.c);
    let mut base_digits = vec![vec![vec![0_i64; config.c]; D]; TAU];
    for digit in 0..TAU {
        for coefficient in 0..D {
            for column in 0..config.c {
                base_digits[digit][coefficient][column] =
                    decomposed[(coefficient * TAU + digit) * config.c + column] as i64;
            }
        }
    }

    let selected_rescaled: Vec<u64> = intermediate_ciphertexts[selected_column]
        .iter()
        .map(|&value| ntru_rescale_for_decompose(value, Q_DECOMPOSE))
        .collect();
    let mut recovered_digits = vec![vec![0_u8; TAU]; D];
    let mut max_spp_noise = 0_u64;
    for (digit_index, matrix) in base_digits.iter().enumerate() {
        let input_polynomials = build_input_polynomials_from_matrix(matrix, config);
        let (response, expected) = spp_response(
            &input_polynomials,
            &query_message,
            &query_images_fft,
            &auto_keys,
            &plan,
            config,
        );
        let selected_digit: Vec<i64> = matrix.iter().map(|row| row[selected_column]).collect();
        for output_row in 0..D {
            assert_eq!(
                expected[output_row], selected_digit[output_row_permutation[output_row]],
                "SPP coefficient order mismatch for digit {digit_index}, output row {output_row}"
            );
        }
        let (correct, noise, _) =
            evaluate_noise_and_correctness(&ntru_secret, &response, &expected, 1);
        assert_eq!(correct, D, "SPP failed for base-31 digit {digit_index}");
        max_spp_noise = max_spp_noise.max(noise);
        let phase = ntru_decrypt(&ntru_secret, &response);
        for output_row in 0..D {
            let input_row = output_row_permutation[output_row];
            let digit = decode_mod_31_torus(phase[output_row]);
            recovered_digits[input_row][digit_index] = digit as u8;
        }
    }
    let reconstructed: Vec<u64> = recovered_digits
        .iter()
        .map(|digits| reconstruct_s4_base31(digits))
        .collect();
    assert_eq!(
        reconstructed, selected_rescaled,
        "base-31 reconstruction did not recover the selected q' ciphertext"
    );

    let reconstructed_torus: Vec<u64> = reconstructed
        .iter()
        .map(|&value| rescale_to_u64(value, Q_DECOMPOSE))
        .collect();
    let recovered = ntru_pir_decrypt_decode(&ntru_secret, &reconstructed_torus, gamma);
    assert_eq!(
        recovered, messages,
        "final decode failed after q' reconstruction"
    );
    println!(
        "complete Stage 2--4 and final decode: trial={trial}, c={}, column={}, alpha={}, beta={}, {gamma}/{gamma} messages correct; p_SPP={P_SPP}, tau={TAU}, NTRU levels={KS_LEVEL}, base=2^{}; max SPP |noise|=2^{:.2}",
        config.c,
        selected_column,
        config.alpha,
        config.beta,
        ntpir::pir_fft::ntru::KS_BASE_LOG,
        (max_spp_noise as f64).log2(),
    );
}

fn main() {
    if std::env::var_os("NTPIR_COMPLETE").is_some() {
        verify_complete_pipeline();
        return;
    }

    let config = configuration();
    assert_eq!(config.alpha * config.beta, config.c);
    assert!(config.alpha.is_power_of_two());
    assert!(config.beta.is_power_of_two());
    assert_eq!(
        (config.alpha - 1) + 2 * (config.beta - 1),
        config.expected_automorphisms,
    );
    assert_eq!(q_n(), P_SPP as u64 * delta_spp_mod() + 1);

    let plan = NegacyclicFftPlan::new(D);
    let trial = std::env::args()
        .nth(1)
        .map(|value| value.parse::<u64>().expect("trial must be an integer"))
        .unwrap_or(0);
    let mut rng = ChaCha20Rng::seed_from_u64(0x4e54_5049_525f_4532 ^ trial);
    let secret_key = gen_ntru_secret_key(&mut rng);
    let input_polynomials = build_input_polynomials(config);
    let gal = gal_elements(config);

    let mut required_indices = gal.clone();
    for level in 0..config.beta.trailing_zeros() as usize {
        required_indices.push((1_usize << (u(config) + level + 1)) + 1);
    }
    required_indices.sort_unstable();
    required_indices.dedup();
    let evaluation_key_count = required_indices.iter().filter(|&&index| index != 1).count();

    let mut auto_keys: HashMap<usize, NgsFft> = HashMap::new();
    let keygen_start = Instant::now();
    for auto_index in required_indices.iter().copied().filter(|&index| index != 1) {
        let key = gen_auto_key(&secret_key, auto_index, &mut rng);
        auto_keys.insert(auto_index, ngs_to_fft(&key, &plan));
    }
    let keygen_time = keygen_start.elapsed();

    let mut query_plaintext = vec![0_u64; D];
    query_plaintext[query_column(config)] = delta_spp_mod();
    let query = ntru_encrypt(&secret_key, &query_plaintext, &mut rng);
    if let Ok(value) = std::env::var("NTPIR_TABLE3_ITERS") {
        let iterations = value
            .parse::<usize>()
            .expect("NTPIR_TABLE3_ITERS must be an integer");
        let block_count = std::env::var("NTPIR_TABLE3_BLOCKS")
            .ok()
            .map(|value| {
                value
                    .parse::<usize>()
                    .expect("NTPIR_TABLE3_BLOCKS must be an integer")
            })
            .unwrap_or(2);
        let warmup = std::env::var("NTPIR_TABLE3_WARMUP")
            .ok()
            .map(|value| {
                value
                    .parse::<usize>()
                    .expect("NTPIR_TABLE3_WARMUP must be an integer")
            })
            .unwrap_or(10);
        benchmark_table3(
            config,
            &query,
            &gal,
            &auto_keys,
            &plan,
            block_count,
            iterations,
            warmup,
        );
        return;
    }
    let mut query_message = vec![0_i64; D];
    query_message[query_column(config)] = 1;

    let mut query_images = HashMap::new();
    let mut independently_encrypted_images = HashMap::new();
    let mut query_image_correct = 0_usize;
    let mut query_image_max_noise = 0_u64;
    let mut phase_one_time = Duration::ZERO;
    for &auto_index in &gal {
        let expected_image = automorph(&query_message, auto_index);
        let image = if auto_index == 1 {
            query.clone()
        } else {
            let operation_start = Instant::now();
            let result = ntru_automorphism(
                &query,
                auto_index,
                auto_keys.get(&auto_index).unwrap(),
                &plan,
            );
            phase_one_time += operation_start.elapsed();
            result
        };
        let (correct, max_noise, _) =
            evaluate_noise_and_correctness(&secret_key, &image, &expected_image, 1);
        query_image_correct += correct;
        query_image_max_noise = query_image_max_noise.max(max_noise);
        query_images.insert(auto_index, image);

        let encrypted_plaintext: Vec<u64> = expected_image
            .iter()
            .map(|&coefficient| {
                delta_spp_mod().wrapping_mul(centered_mod_p(coefficient) as u64) & (q_n() - 1)
            })
            .collect();
        independently_encrypted_images.insert(
            auto_index,
            ntru_encrypt(&secret_key, &encrypted_plaintext, &mut rng),
        );
    }
    let query_images_fft: Vec<FftPoly> = gal
        .iter()
        .map(|auto_index| plan.forward_torus(query_images.get(auto_index).unwrap()))
        .collect();
    let independently_encrypted_images_fft: Vec<FftPoly> = gal
        .iter()
        .map(|auto_index| {
            plan.forward_torus(independently_encrypted_images.get(auto_index).unwrap())
        })
        .collect();

    let mut phase_two_ciphertexts = Vec::with_capacity(config.beta);
    let mut phase_two_plaintexts = Vec::with_capacity(config.beta);
    let mut phase_two_max_noise = 0_u64;
    let mut phase_two_squared_noise = 0_f64;
    let mut phase_two_correct = 0_usize;
    let mut independent_phase_two_correct = 0_usize;
    let mut independent_phase_two_max_noise = 0_u64;
    let mut phase_two_time = Duration::ZERO;
    let diagnostic_z_tree = z_tree_for_group(&input_polynomials, 0, config);
    let (&diagnostic_index, diagnostic_z) = diagnostic_z_tree.iter().next().unwrap();
    let diagnostic_centered_z = centered_plaintext(diagnostic_z);
    let diagnostic_expected =
        multiply_by_monomial(diagnostic_z, &automorph(&query_message, diagnostic_index));
    let diagnostic_image = independently_encrypted_images
        .get(&diagnostic_index)
        .unwrap();
    let diagnostic_fft_product =
        ntru_mul_plaintext(diagnostic_image, &diagnostic_centered_z, &plan);
    let diagnostic_exact_product =
        naive_torus_times_integer(diagnostic_image, &diagnostic_centered_z);
    let (diagnostic_fft_correct, diagnostic_fft_max_noise, _) = evaluate_noise_and_correctness(
        &secret_key,
        &diagnostic_fft_product,
        &diagnostic_expected,
        1,
    );
    let (diagnostic_exact_correct, diagnostic_exact_max_noise, _) = evaluate_noise_and_correctness(
        &secret_key,
        &diagnostic_exact_product,
        &diagnostic_expected,
        1,
    );

    for output_group in 0..config.beta {
        let z_tree = z_tree_for_group(&input_polynomials, output_group, config);
        let z_polynomials_fft: Vec<FftPoly> = gal
            .iter()
            .map(|auto_index| {
                let polynomial = centered_plaintext(
                    z_tree
                        .get(auto_index)
                        .expect("z-tree must contain every query automorphism"),
                );
                plan.forward_integer(&polynomial)
            })
            .collect();
        let operation_start = Instant::now();
        let accumulator = ntru_mul_plaintext_sum_fft(&query_images_fft, &z_polynomials_fft, &plan);
        phase_two_time += operation_start.elapsed();
        let independent_accumulator = ntru_mul_plaintext_sum_fft(
            &independently_encrypted_images_fft,
            &z_polynomials_fft,
            &plan,
        );
        let mut via_z_plaintext = vec![0_i64; D];
        for (&auto_index, z_polynomial) in &z_tree {
            via_z_plaintext = poly_add(
                &via_z_plaintext,
                &multiply_by_monomial(z_polynomial, &automorph(&query_message, auto_index)),
            );
        }

        let group: Vec<Vec<i64>> = (0..config.alpha)
            .map(|index| input_polynomials[index * config.beta + output_group].clone())
            .collect();
        let direct_leaves: Vec<Vec<i64>> = group
            .iter()
            .map(|polynomial| multiply_by_monomial(polynomial, &query_message))
            .collect();
        let expected = scale_poly(
            &direct_lower_pack(direct_leaves, config),
            inverse_mod_p(config.alpha),
        );
        assert_eq!(
            via_z_plaintext, expected,
            "plaintext z-tree mismatch in group {output_group}"
        );
        if output_group == 0 {
            let independent_phase = ntru_decrypt(&secret_key, &independent_accumulator);
            let sample: Vec<(u64, u64)> = independent_phase
                .iter()
                .zip(&expected)
                .take(16)
                .map(|(&phase, &message)| (mod_p(message) as u64, decode_mod_31_torus(phase)))
                .collect();
            println!("group-0 expected/recovered sample: {sample:?}");
        }
        let (correct, max_noise, rms_noise) =
            evaluate_noise_and_correctness(&secret_key, &accumulator, &expected, 1);
        phase_two_correct += correct;
        phase_two_max_noise = phase_two_max_noise.max(max_noise);
        phase_two_squared_noise += rms_noise * rms_noise * D as f64;
        let (independent_correct, independent_max_noise, _) =
            evaluate_noise_and_correctness(&secret_key, &independent_accumulator, &expected, 1);
        independent_phase_two_correct += independent_correct;
        independent_phase_two_max_noise =
            independent_phase_two_max_noise.max(independent_max_noise);
        phase_two_ciphertexts.push(accumulator);
        phase_two_plaintexts.push(expected);
    }

    let phase_three_start = Instant::now();
    let response = ntru_ms_pack(&phase_two_ciphertexts, u(config), &auto_keys, &plan);
    let phase_three_time = phase_three_start.elapsed();
    let expected_response = normalized_upper_pack(phase_two_plaintexts, config);
    let (final_correct, final_max_noise, final_rms_noise) =
        evaluate_noise_and_correctness(&secret_key, &response, &expected_response, 1);

    let decision_radius_log2 = 64.0 - (2.0 * P_SPP as f64).log2();
    let phase_two_rms = (phase_two_squared_noise / (config.beta * D) as f64).sqrt();
    println!(
        "SPP phase 2: {phase_two_correct}/{} coefficients correct, RMS noise=2^{:.2}, max |noise|=2^{:.2}",
        config.beta * D,
        phase_two_rms.log2(),
        (phase_two_max_noise as f64).log2(),
    );
    println!(
        "shared query images: {query_image_correct}/{} coefficients correct, max |noise|=2^{:.2}",
        config.alpha * D,
        (query_image_max_noise as f64).log2(),
    );
    println!(
        "phase 2 with independently encrypted images: {independent_phase_two_correct}/{} coefficients correct, max |noise|=2^{:.2}",
        config.beta * D,
        (independent_phase_two_max_noise as f64).log2(),
    );
    println!(
        "single dense z product: FFT {diagnostic_fft_correct}/{D} correct (max noise 2^{:.2}); exact {diagnostic_exact_correct}/{D} correct (max noise 2^{:.2})",
        (diagnostic_fft_max_noise as f64).log2(),
        (diagnostic_exact_max_noise as f64).log2(),
    );
    println!(
        "complete p_SPP=31 NTRU SPP block: c={}, alpha={}, beta={}, alpha^(-1)={} (mod 31), trial={trial}, {final_correct}/{D} coefficients correct, RMS noise=2^{:.2}, max |noise|=2^{:.2}, max-noise margin={:.2} bits",
        config.c,
        config.alpha,
        config.beta,
        inverse_mod_p(config.alpha),
        final_rms_noise.log2(),
        (final_max_noise as f64).log2(),
        decision_radius_log2 - (final_max_noise as f64).log2()
    );
    let evaluation_key_bytes =
        evaluation_key_count * ntpir::pir_fft::ntru::KS_LEVEL * D * std::mem::size_of::<u64>();
    println!(
        "TIMING trial={trial} levels={} base=2^{} keygen_ms={:.3} phase1_ms={:.3} phase2_ms={:.3} phase3_ms={:.3} online_ms={:.3} eval_keys={} eval_key_bytes={}",
        ntpir::pir_fft::ntru::KS_LEVEL,
        ntpir::pir_fft::ntru::KS_BASE_LOG,
        keygen_time.as_secs_f64() * 1000.0,
        phase_one_time.as_secs_f64() * 1000.0,
        phase_two_time.as_secs_f64() * 1000.0,
        phase_three_time.as_secs_f64() * 1000.0,
        (phase_one_time + phase_two_time + phase_three_time).as_secs_f64()
            * 1000.0,
        evaluation_key_count,
        evaluation_key_bytes,
    );
}
