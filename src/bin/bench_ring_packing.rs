//! Benchmark the current Pack-then-Switch implementation at
//! gamma = 64, 256, 1024.
//! Measures the RLWE packing and RLWE-to-NTRU conversion components and
//! reports their combined cost for a fixed workload of 2,048 LWE ciphertexts.

use ntpir::fft::NegacyclicFftPlan;
use ntpir::pir_fft::ntru::{
    gen_ngs, gen_ntru_secret_key, ngs_to_fft, ntru_key_switch, KS_BASE_LOG, KS_LEVEL,
};
use ntpir::pir_fft::packing::{gen_packing_key, packing_offline, packing_online};
use ntpir::pir_fft::params::*;
use ntpir::pir_fft::rlwe::{gen_ternary_key, rlwe_encrypt};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use std::hint::black_box;
use std::time::Duration;
use std::time::Instant;

#[inline]
fn encode_m(m: u64) -> u64 {
    m.wrapping_mul(DELTA)
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn scaled_ms(elapsed: Duration, iters: usize, groups: usize) -> f64 {
    elapsed.as_secs_f64() * 1_000.0 * groups as f64 / iters as f64
}

fn main() {
    let iters = env_usize("NTPIR_BENCH_ITERS", 500);
    let warmup = env_usize("NTPIR_BENCH_WARMUP", 10);
    let seed = env_u64("NTPIR_BENCH_SEED", 42);

    let plan = NegacyclicFftPlan::new(D);
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let s = gen_ternary_key(&mut rng);

    // NTRU keys for Pack-then-Switch
    let ntru_sk = gen_ntru_secret_key(&mut rng);
    let mut one_poly = vec![0u64; D];
    one_poly[0] = 1;
    let conv0_fft = ngs_to_fft(&gen_ngs(&ntru_sk, &one_poly, &mut rng), &plan);
    let conv1_fft = ngs_to_fft(&gen_ngs(&ntru_sk, &s, &mut rng), &plan);

    let total_lwe = 2048usize;

    eprintln!("================================================================");
    eprintln!(
        "  Stage 2: D={}, q_R=2^64, (ell_R,B_R)=({},2^{}), \
         q_N=2^45, (ell_N,B_N)=({},2^{})",
        D, T_EXP, BASE_LOG2, KS_LEVEL, KS_BASE_LOG
    );
    eprintln!(
        "  Total LWE: {}, iterations: {}, warm-up: {}, seed: {}",
        total_lwe, iters, warmup, seed
    );
    eprintln!("================================================================");

    for &gamma in &[64usize, 256, 1024] {
        let groups = total_lwe / gamma;

        // Generate one group of gamma LWE ciphertexts
        let mut lwe_a = Vec::with_capacity(gamma);
        let mut lwe_b = Vec::with_capacity(gamma);
        for _ in 0..gamma {
            let mut msg_poly = vec![0u64; D];
            msg_poly[0] = encode_m(rng.gen::<u64>() % P);
            let (a, b) = rlwe_encrypt(&s, &msg_poly, &plan, &mut rng);
            lwe_a.push(a);
            lwe_b.push(b[0]);
        }

        let pkey = gen_packing_key(&s, gamma, &plan, &mut rng);

        // Warm up the complete offline and online paths.
        let off = packing_offline(&lwe_a, &pkey, &plan);
        for _ in 0..warmup {
            let off_tmp = packing_offline(&lwe_a, &pkey, &plan);
            black_box(ntru_key_switch(&off_tmp.packed_a, &conv1_fft, &plan));
            let packed_b = packing_online(&lwe_b, &off, &pkey, &plan);
            black_box(ntru_key_switch(&packed_b, &conv0_fft, &plan));
        }

        let mut offline_packing = Duration::ZERO;
        let mut offline_conversion = Duration::ZERO;
        let offline_start = Instant::now();
        for _ in 0..iters {
            let component_start = Instant::now();
            let off_tmp = packing_offline(&lwe_a, &pkey, &plan);
            offline_packing += component_start.elapsed();

            let component_start = Instant::now();
            black_box(ntru_key_switch(&off_tmp.packed_a, &conv1_fft, &plan));
            offline_conversion += component_start.elapsed();
        }
        let offline_total = offline_start.elapsed();

        let mut online_packing = Duration::ZERO;
        let mut online_conversion = Duration::ZERO;
        let online_start = Instant::now();
        for _ in 0..iters {
            let component_start = Instant::now();
            let packed_b = packing_online(&lwe_b, &off, &pkey, &plan);
            online_packing += component_start.elapsed();

            let component_start = Instant::now();
            black_box(ntru_key_switch(&packed_b, &conv0_fft, &plan));
            online_conversion += component_start.elapsed();
        }
        let online_total = online_start.elapsed();

        let offline_packing_ms = scaled_ms(offline_packing, iters, groups);
        let offline_conversion_ms = scaled_ms(offline_conversion, iters, groups);
        let offline_total_ms = scaled_ms(offline_total, iters, groups);
        let online_packing_ms = scaled_ms(online_packing, iters, groups);
        let online_conversion_ms = scaled_ms(online_conversion, iters, groups);
        let online_total_ms = scaled_ms(online_total, iters, groups);

        eprintln!(
            "gamma={gamma}, groups={groups}: offline={offline_total_ms:.3} ms \
             (packing={offline_packing_ms:.3}, conversion={offline_conversion_ms:.3}); \
             online={online_total_ms:.3} ms \
             (packing={online_packing_ms:.3}, conversion={online_conversion_ms:.3})"
        );
        println!(
            "RESULT,gamma={gamma},groups={groups},iters={iters},\
             offline_packing_ms={offline_packing_ms:.6},\
             offline_conversion_ms={offline_conversion_ms:.6},\
             offline_total_ms={offline_total_ms:.6},\
             online_packing_ms={online_packing_ms:.6},\
             online_conversion_ms={online_conversion_ms:.6},\
             online_total_ms={online_total_ms:.6}"
        );
    }
}
