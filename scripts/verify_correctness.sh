#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

trial_count="${1:-10}"
export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}"

cargo build --release \
    --bin verify_ntru_p31_query \
    --bin verify_ntru_ms_pack \
    --bin verify_ntru_p31_spp_e2e

./target/release/verify_ntru_p31_query
./target/release/verify_ntru_ms_pack

for c in 16 64 128 256 512 1024 2048; do
    SPP_C="$c" ./target/release/verify_ntru_p31_spp_e2e 31
    SPP_C="$c" NTPIR_COMPLETE=1 \
        ./target/release/verify_ntru_p31_spp_e2e 31
done

for trial in $(seq 0 $((trial_count - 1))); do
    SPP_C=64 NTPIR_COMPLETE=1 \
        ./target/release/verify_ntru_p31_spp_e2e "$trial"
done

for test_name in \
    ntru_keygen_works \
    ntru_encrypt_decrypt_poly \
    ntru_key_switch_works \
    ntru_automorphism_works \
    decompose_and_reconstruct_s4_base31
do
    cargo test --release --lib "$test_name" -- --nocapture
done
