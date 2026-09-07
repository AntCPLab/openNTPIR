#![cfg(target_feature = "avx512f")]

use std::collections::HashMap;
use std::hint::black_box;
use std::time::Instant;

use ntpir::fft::{FftPoly, NegacyclicFftPlan};
use ntpir::pir_fft::kernel::dot_product_avx512_u64_v2;
use ntpir::pir_fft::ntru::{
    gen_auto_key, gen_aux_ngs_level, gen_ngs, gen_ntru_secret_key, ngs_to_fft, ntru_automorphism,
    ntru_encrypt, ntru_key_switch, ntru_ms_pack, ntru_mul_plaintext_sum_fft, NgsFft, KS_LEVEL,
    NTRU_LOG_Q,
};
use ntpir::pir_fft::packing::{gen_packing_key, packing_offline, packing_online};
use ntpir::pir_fft::params::{D, P_LOG2, P_SPP, TAU};
use ntpir::pir_fft::rlwe::gen_ternary_key;
use ntpir::pir_fft::server::decompose_s4_base31;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

#[derive(Clone, Copy)]
struct EndToEndConfiguration {
    db_rows: usize,
    db_cols: usize,
    gamma: usize,
    c: usize,
    alpha: usize,
    beta: usize,
}

fn end_to_end_configuration() -> EndToEndConfiguration {
    let database_mib = std::env::var("NTPIR_DATABASE_MIB")
        .ok()
        .map(|value| {
            value
                .parse()
                .expect("NTPIR_DATABASE_MIB must be an integer")
        })
        .unwrap_or_else(|| {
            std::env::var("NTPIR_DATABASE_GIB")
                .ok()
                .map(|value| {
                    value
                        .parse::<usize>()
                        .expect("NTPIR_DATABASE_GIB must be an integer")
                        * 1024
                })
                .unwrap_or(8192)
        });
    let db_rows = std::env::var("NTPIR_NT")
        .ok()
        .map(|value| value.parse().expect("NTPIR_NT must be an integer"))
        .unwrap_or(8192);
    let database_len = database_mib
        .checked_mul(1 << 19)
        .expect("database size must fit usize");
    assert_eq!(database_len % db_rows, 0);
    let db_cols = database_len / db_rows;
    let gamma = std::env::var("NTPIR_GAMMA")
        .ok()
        .map(|value| value.parse().expect("NTPIR_GAMMA must be an integer"))
        .unwrap_or_else(|| match (database_mib, db_rows) {
            (1024, 4_096) => 64,
            (1024, 8_192) => 128,
            (1024, 16_384) => 64,
            (1024, 32_768) => 64,
            (8192, 8_192) => 256,
            (8192, 16_384) => 128,
            (8192, 32_768) => 128,
            (8192, 65_536) => 128,
            _ => panic!("unsupported database size and NTPIR_NT combination"),
        });
    assert_eq!(db_cols % gamma, 0);
    let c = db_cols / gamma;
    let alpha = std::env::var("NTPIR_ALPHA")
        .ok()
        .map(|value| value.parse().expect("NTPIR_ALPHA must be an integer"))
        .unwrap_or(32);
    let beta = c / alpha;
    assert!(alpha.is_power_of_two());
    assert_eq!(alpha * beta, c);
    assert!(beta.is_power_of_two());
    EndToEndConfiguration {
        db_rows,
        db_cols,
        gamma,
        c,
        alpha,
        beta,
    }
}

fn h(config: EndToEndConfiguration) -> usize {
    (D / config.c).trailing_zeros() as usize
}

fn u(config: EndToEndConfiguration) -> usize {
    h(config) + config.alpha.trailing_zeros() as usize
}

fn gal_elements(config: EndToEndConfiguration) -> Vec<usize> {
    let mut elements = vec![1_usize];
    for level in 0..config.alpha.trailing_zeros() as usize {
        let auto_index = (1_usize << (h(config) + level + 1)) + 1;
        let previous_length = elements.len();
        for index in 0..previous_length {
            elements.push((elements[index] * auto_index) % (2 * D));
        }
    }
    assert_eq!(elements.len(), config.alpha);
    elements
}

struct PreparedSpp {
    query: Vec<u64>,
    gal: Vec<usize>,
    auto_keys: HashMap<usize, NgsFft>,
    z_groups_by_block: Vec<Vec<Vec<FftPoly>>>,
}

fn prepare_spp(
    config: EndToEndConfiguration,
    ntru_secret: &ntpir::pir_fft::ntru::NtruSecretKey,
    plan: &NegacyclicFftPlan,
    rng: &mut impl Rng,
) -> PreparedSpp {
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
            ngs_to_fft(&gen_auto_key(ntru_secret, auto_index, rng), plan),
        );
    }

    let mut query_plaintext = vec![0_u64; D];
    query_plaintext[73.min(config.c - 1)] = (1_u64 << NTRU_LOG_Q) / P_SPP;
    let query = ntru_encrypt(ntru_secret, &query_plaintext, rng);

    let z_groups_by_block = (0..TAU)
        .map(|_| {
            (0..config.beta)
                .map(|_| {
                    (0..config.alpha)
                        .map(|_| {
                            let polynomial: Vec<u64> = (0..D)
                                .map(|_| {
                                    let coefficient = rng.gen_range(-15_i64..=15_i64);
                                    coefficient as u64
                                })
                                .collect();
                            plan.forward_integer(&polynomial)
                        })
                        .collect()
                })
                .collect()
        })
        .collect();

    PreparedSpp {
        query,
        gal,
        auto_keys,
        z_groups_by_block,
    }
}

fn run_spp(
    prepared: &PreparedSpp,
    config: EndToEndConfiguration,
    plan: &NegacyclicFftPlan,
) -> (f64, f64, f64) {
    let phase_one_start = Instant::now();
    let query_images_fft: Vec<FftPoly> = prepared
        .gal
        .iter()
        .map(|&auto_index| {
            let image = if auto_index == 1 {
                prepared.query.clone()
            } else {
                ntru_automorphism(
                    &prepared.query,
                    auto_index,
                    prepared.auto_keys.get(&auto_index).unwrap(),
                    plan,
                )
            };
            plan.forward_torus(&image)
        })
        .collect();
    let phase_one_ms = phase_one_start.elapsed().as_secs_f64() * 1_000.0;

    let phase_two_start = Instant::now();
    let blocks: Vec<Vec<Vec<u64>>> = prepared
        .z_groups_by_block
        .iter()
        .map(|z_groups| {
            z_groups
                .iter()
                .map(|group| ntru_mul_plaintext_sum_fft(&query_images_fft, group, plan))
                .collect()
        })
        .collect();
    let phase_two_ms = phase_two_start.elapsed().as_secs_f64() * 1_000.0;

    let phase_three_start = Instant::now();
    for block in &blocks {
        black_box(ntru_ms_pack(block, u(config), &prepared.auto_keys, plan));
    }
    let phase_three_ms = phase_three_start.elapsed().as_secs_f64() * 1_000.0;
    (phase_one_ms, phase_two_ms, phase_three_ms)
}

fn main() {
    assert_eq!(P_SPP, 31);
    assert_eq!(TAU, 7);

    let config = end_to_end_configuration();
    let iterations = std::env::var("NTPIR_BENCH_ITERS")
        .ok()
        .map(|value| value.parse().expect("NTPIR_BENCH_ITERS must be an integer"))
        .unwrap_or(5);
    let warmup = std::env::var("NTPIR_BENCH_WARMUP")
        .ok()
        .map(|value| {
            value
                .parse()
                .expect("NTPIR_BENCH_WARMUP must be an integer")
        })
        .unwrap_or(1);
    assert!(iterations > 0);

    let plan = NegacyclicFftPlan::new(D);
    let mut rng = ChaCha20Rng::seed_from_u64(0x2219_0005 ^ config.db_rows as u64);

    let database_len = config
        .db_rows
        .checked_mul(config.db_cols)
        .expect("database dimensions must fit usize");
    eprintln!(
        "PREPARE N/t={} db_cols={} gamma={} c={} alpha={} beta={} database_u16={}",
        config.db_rows,
        config.db_cols,
        config.gamma,
        config.c,
        config.alpha,
        config.beta,
        database_len,
    );
    let mut database = vec![0_u16; database_len];
    for (index, value) in database.iter_mut().enumerate() {
        *value = ((index as u64)
            .wrapping_mul(0x9e37_79b9)
            .wrapping_add(0x7f4a_7c15)
            >> 16) as u16;
    }

    let rlwe_secret = gen_ternary_key(&mut rng);
    let packing_key = gen_packing_key(&rlwe_secret, config.gamma, &plan, &mut rng);
    let a_crs: Vec<Vec<u64>> = (0..config.gamma)
        .map(|_| (0..D).map(|_| rng.gen()).collect())
        .collect();
    let offline_start = Instant::now();
    let packing_offline_data: Vec<_> = (0..config.c)
        .map(|_| packing_offline(&a_crs, &packing_key, &plan))
        .collect();
    let offline_ms = offline_start.elapsed().as_secs_f64() * 1_000.0;

    let ntru_secret = gen_ntru_secret_key(&mut rng);
    let conversion_b = ngs_to_fft(&gen_aux_ngs_level(&ntru_secret, &mut rng, KS_LEVEL), &plan);
    let conversion_a = ngs_to_fft(&gen_ngs(&ntru_secret, &rlwe_secret, &mut rng), &plan);
    let prepared_spp = prepare_spp(config, &ntru_secret, &plan, &mut rng);

    let query: Vec<u64> = (0..config.db_rows)
        .map(|index| {
            if index == 123 {
                1_u64 << (64 - P_LOG2)
            } else {
                0
            }
        })
        .collect();

    let mut measured = Vec::with_capacity(iterations);
    for round in 0..(warmup + iterations) {
        let online_start = Instant::now();

        let mut intermediate = vec![0_u64; config.db_cols];
        let start = Instant::now();
        dot_product_avx512_u64_v2(
            &mut intermediate,
            &query,
            config.db_rows,
            &database,
            config.db_rows,
            config.db_cols,
        );
        let matmul_ms = start.elapsed().as_secs_f64() * 1_000.0;

        let start = Instant::now();
        let mut packed_ntru = Vec::with_capacity(config.c);
        for group in 0..config.c {
            let begin = group * config.gamma;
            let end = begin + config.gamma;
            let packed_b = packing_online(
                &intermediate[begin..end],
                &packing_offline_data[group],
                &packing_key,
                &plan,
            );
            let packed_a = &packing_offline_data[group].packed_a;
            let switched_b = ntru_key_switch(&packed_b, &conversion_b, &plan);
            let switched_a = ntru_key_switch(packed_a, &conversion_a, &plan);
            packed_ntru.push(
                switched_b
                    .iter()
                    .zip(&switched_a)
                    .map(|(&b, &a)| b.wrapping_add(a))
                    .collect::<Vec<_>>(),
            );
        }
        let pack_ks_ms = start.elapsed().as_secs_f64() * 1_000.0;

        let start = Instant::now();
        black_box(decompose_s4_base31(&packed_ntru, D, config.c));
        let decompose_ms = start.elapsed().as_secs_f64() * 1_000.0;

        let (phase_one_ms, phase_two_ms, phase_three_ms) = run_spp(&prepared_spp, config, &plan);
        let spp_ms = phase_one_ms + phase_two_ms + phase_three_ms;
        let online_ms = online_start.elapsed().as_secs_f64() * 1_000.0;

        eprintln!(
            "ROUND N/t={} index={} warmup={} matmul_ms={:.6} pack_ks_ms={:.6} \
             decompose_ms={:.6} spp_phase1_ms={:.6} spp_phase2_ms={:.6} \
             spp_phase3_ms={:.6} spp_ms={:.6} online_ms={:.6}",
            config.db_rows,
            round,
            round < warmup,
            matmul_ms,
            pack_ks_ms,
            decompose_ms,
            phase_one_ms,
            phase_two_ms,
            phase_three_ms,
            spp_ms,
            online_ms,
        );

        if round >= warmup {
            measured.push((
                matmul_ms,
                pack_ks_ms,
                decompose_ms,
                phase_one_ms,
                phase_two_ms,
                phase_three_ms,
                spp_ms,
                online_ms,
            ));
        }
    }

    let means = (0..8)
        .map(|column| {
            measured
                .iter()
                .map(|row| match column {
                    0 => row.0,
                    1 => row.1,
                    2 => row.2,
                    3 => row.3,
                    4 => row.4,
                    5 => row.5,
                    6 => row.6,
                    7 => row.7,
                    _ => unreachable!(),
                })
                .sum::<f64>()
                / measured.len() as f64
        })
        .collect::<Vec<_>>();

    println!(
        "RESULT_END_TO_END,N/t={},gamma={},c={},alpha={},beta={},iterations={},offline_ms={:.6},\
         matmul_ms={:.6},pack_ks_ms={:.6},decompose_ms={:.6},\
         spp_phase1_ms={:.6},spp_phase2_ms={:.6},spp_phase3_ms={:.6},\
         spp_ms={:.6},online_ms={:.6}",
        config.db_rows,
        config.gamma,
        config.c,
        config.alpha,
        config.beta,
        iterations,
        offline_ms,
        means[0],
        means[1],
        means[2],
        means[3],
        means[4],
        means[5],
        means[6],
        means[7],
    );
}
