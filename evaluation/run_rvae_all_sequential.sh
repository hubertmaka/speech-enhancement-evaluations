#!/usr/bin/env bash
# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
# Sequential driver: runs RVAE for blind + all test gap variants on CPU.
# Designed to be launched detached (nohup ... &) so it survives shell exit.
#
# Order: blind first (no reference metrics dependency), then test 0..100ms.
# Each variant writes its own log under logs/rvae-*.log. Per-variant the script
# is idempotent within a run because evaluate_rvae.py overwrites enhanced_dir
# files in place. To resume after interrupt, use --start_idx/--end_idx manually.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
DEVICE="${DEVICE:-cpu}"
SAVED_MODEL="${SAVED_MODEL:-./DVAE_SE/trained_models/vb_rvae}"
STATE_DICT_FILE="${STATE_DICT_FILE:-RVAE_final_epoch277.pt}"
SUBSET="${SUBSET:-test}"
HOLE_INTERVAL_MS="${HOLE_INTERVAL_MS:-1000}"
HOLE_SEED="${HOLE_SEED:-1337}"
NITER="${NITER:-200}"
NMF_RANK="${NMF_RANK:-8}"
NEPOCHS_E="${NEPOCHS_E:-1}"
NSAMPLES_E="${NSAMPLES_E:-1}"
NSAMPLES_WF="${NSAMPLES_WF:-1}"
LR="${LR:-1e-3}"
BLIND_DIR="${BLIND_DIR:-blind_testset}"
BLIND_OUT="${BLIND_OUT:-enhanced_audio/rvae-blind}"
BLIND_STAGE="${BLIND_STAGE:-.rvae_blind_stage}"
ORDER="${ORDER:-blind 0 100 20 40 60 80}"

mkdir -p logs

run_test_variant() {
    local gap_ms="$1"
    local out_dir="enhanced_audio/rvae-${gap_ms}ms"
    local log="logs/rvae-${gap_ms}ms.log"
    echo "[$(date '+%F %T')] >>> test gap=${gap_ms}ms -> ${out_dir}" | tee -a logs/rvae-driver.log
    mkdir -p "$out_dir"

    local hole_args=()
    if [[ "$gap_ms" != "0" ]]; then
        hole_args+=(
            --enable_time_holes
            --hole_length_ms "$gap_ms"
            --hole_interval_ms "$HOLE_INTERVAL_MS"
            --hole_seed "$HOLE_SEED"
        )
    fi

    "$PYTHON_BIN" evaluation/evaluate_rvae.py \
        --root_dir "$ROOT_DIR" \
        --subset "$SUBSET" \
        --enhanced_dir "$out_dir" \
        --saved_model "$SAVED_MODEL" \
        --state_dict_file "$STATE_DICT_FILE" \
        --device "$DEVICE" \
        --niter "$NITER" \
        --nmf_rank "$NMF_RANK" \
        --nepochs_E_step "$NEPOCHS_E" \
        --nsamples_E_step "$NSAMPLES_E" \
        --nsamples_WF "$NSAMPLES_WF" \
        --lr "$LR" \
        ${hole_args[@]+"${hole_args[@]}"} > "$log" 2>&1
    local rc=$?
    echo "[$(date '+%F %T')] <<< test gap=${gap_ms}ms rc=${rc}" | tee -a logs/rvae-driver.log
}

run_blind() {
    local log="logs/rvae-blind.log"
    local stage_noisy="$ROOT_DIR/$BLIND_STAGE/noisy"
    echo "[$(date '+%F %T')] >>> blind -> ${BLIND_OUT}" | tee -a logs/rvae-driver.log
    mkdir -p "$BLIND_OUT" "$(dirname "$stage_noisy")"
    rm -rf "$stage_noisy"
    mkdir -p "$stage_noisy"
    local cnt=0
    for src in "$ROOT_DIR/$BLIND_DIR"/*.wav; do
        ln "$src" "$stage_noisy/$(basename "$src")"
        cnt=$((cnt + 1))
    done
    echo "[$(date '+%F %T')]     staged $cnt files" | tee -a logs/rvae-driver.log

    "$PYTHON_BIN" evaluation/evaluate_rvae.py \
        --root_dir "$ROOT_DIR" \
        --subset "$BLIND_STAGE" \
        --enhanced_dir "$BLIND_OUT" \
        --saved_model "$SAVED_MODEL" \
        --state_dict_file "$STATE_DICT_FILE" \
        --device "$DEVICE" \
        --niter "$NITER" \
        --nmf_rank "$NMF_RANK" \
        --nepochs_E_step "$NEPOCHS_E" \
        --nsamples_E_step "$NSAMPLES_E" \
        --nsamples_WF "$NSAMPLES_WF" \
        --lr "$LR" > "$log" 2>&1
    local rc=$?
    rm -rf "$stage_noisy"
    rmdir "$ROOT_DIR/$BLIND_STAGE" 2>/dev/null || true
    echo "[$(date '+%F %T')] <<< blind rc=${rc}" | tee -a logs/rvae-driver.log
}

echo "[$(date '+%F %T')] === RVAE sequential driver start (order: $ORDER) ===" | tee -a logs/rvae-driver.log
echo "    NITER=$NITER  DEVICE=$DEVICE  PYTHON_BIN=$PYTHON_BIN" | tee -a logs/rvae-driver.log

for token in $ORDER; do
    case "$token" in
        blind)
            run_blind
            ;;
        ''|*[!0-9]*)
            echo "[$(date '+%F %T')] !!! unknown ORDER token: $token" | tee -a logs/rvae-driver.log
            ;;
        *)
            run_test_variant "$token"
            ;;
    esac
done

echo "[$(date '+%F %T')] === RVAE sequential driver finished ===" | tee -a logs/rvae-driver.log
