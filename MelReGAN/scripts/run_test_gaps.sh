#!/usr/bin/env bash
# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
# Run MelReGAN with equal-power overlap-add crossfade and per-gap metric run.
#
# Enhanced audio -> enhanced_audio/melregan-ov-<gap>ms/
# Metrics        -> results/melregan_ov_metrics-<gap>ms_vs_hfg.csv
#
# Usage:
#   bash MelReGAN/scripts/run_test_gaps.sh
#   GAPS="0 40 80" OVERLAP_SEC=0.384 bash MelReGAN/scripts/run_test_gaps.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
DEVICE="${DEVICE:-cpu}"
SEG_BATCH="${SEG_BATCH:-8}"
G_FILTERS="${G_FILTERS:-128}"
CKPT="${CKPT:-./checkpoints/melregan/generator.pt}"
SUBSET="${SUBSET:-test}"
HOLE_INTERVAL_MS="${HOLE_INTERVAL_MS:-1000}"
HOLE_SEED="${HOLE_SEED:-1337}"
OVERLAP_SEC="${OVERLAP_SEC:-0.384}"
GAPS="${GAPS:-0 40 80}"

mkdir -p logs results

run_one() {
    local gap_ms="$1"
    local out_dir="enhanced_audio/melregan-ov-${gap_ms}ms"
    local log="logs/melregan-ov-${gap_ms}ms.log"
    if [[ "$gap_ms" == "0" ]]; then
        local metrics_csv="results/melregan_ov_metrics_vs_hfg.csv"
    else
        local metrics_csv="results/melregan_ov_metrics-${gap_ms}ms_vs_hfg.csv"
    fi

    echo "=========================================="
    echo "[$(date '+%H:%M:%S')] MelReGAN(overlap) gap=${gap_ms}ms overlap=${OVERLAP_SEC}s -> ${out_dir}"
    echo "=========================================="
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

    "$PYTHON_BIN" -m MelReGAN.evaluate \
        --root_dir "$ROOT_DIR" \
        --subset "$SUBSET" \
        --enhanced_dir "$out_dir" \
        --ckpt "$CKPT" \
        --device "$DEVICE" \
        --segment_batch_size "$SEG_BATCH" \
        --g_filters "$G_FILTERS" \
        --overlap_sec "$OVERLAP_SEC" \
        ${hole_args[@]+"${hole_args[@]}"} 2>&1 | tee "$log"

    echo "[$(date '+%H:%M:%S')] metrics -> ${metrics_csv}"
    "$PYTHON_BIN" evaluation/calculate_metrics.py \
        --noisy_dir test/noisy \
        --clean_dir test/clean_aligned \
        --hfg_clean_dir test/clean_hifigan \
        --enhanced_dir "$out_dir" \
        --output_csv "$metrics_csv" \
        --device "$DEVICE" 2>&1 | tee -a "$log"
}

for gap in $GAPS; do
    run_one "$gap"
done

echo
echo "Done. Audio in enhanced_audio/melregan-ov-*ms/, metrics in results/melregan_ov_metrics*.csv"
