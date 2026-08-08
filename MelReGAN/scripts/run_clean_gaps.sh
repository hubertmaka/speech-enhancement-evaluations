#!/usr/bin/env bash
# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
# Run MelReGAN on the CLEAN signal (test/clean_aligned, staged as test/clean_src/noisy)
# with injected gaps, then compute WER.
#
# Enhanced audio -> enhanced_audio/melregan-clean-<gap>ms/
# WER results    -> results/melregan_clean_wer.csv          (gap=0)
#                   results/melregan_clean_wer-<gap>ms.csv  (gap>0)
#
# Usage:
#   bash MelReGAN/scripts/run_clean_gaps.sh
#   GAPS="0 20 40 60 80 100" DEVICE=mps bash MelReGAN/scripts/run_clean_gaps.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
DEVICE="${DEVICE:-mps}"
SEG_BATCH="${SEG_BATCH:-8}"
G_FILTERS="${G_FILTERS:-128}"
CKPT="${CKPT:-./checkpoints/melregan/generator.pt}"
SUBSET="${SUBSET:-clean_src}"
HOLE_INTERVAL_MS="${HOLE_INTERVAL_MS:-1000}"
HOLE_SEED="${HOLE_SEED:-1337}"
GAPS="${GAPS:-0 20 40 60 80 100}"

mkdir -p logs results

run_one() {
    local gap_ms="$1"
    local out_dir="enhanced_audio/melregan-clean-${gap_ms}ms"
    local log="logs/melregan-clean-${gap_ms}ms.log"
    if [[ "$gap_ms" == "0" ]]; then
        local wer_csv="results/melregan_clean_wer.csv"
    else
        local wer_csv="results/melregan_clean_wer-${gap_ms}ms.csv"
    fi

    echo "=========================================="
    echo "[$(date '+%H:%M:%S')] MelReGAN(clean) gap=${gap_ms}ms -> ${out_dir}"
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
        --root_dir "$ROOT_DIR/test" \
        --subset "$SUBSET" \
        --enhanced_dir "$out_dir" \
        --ckpt "$CKPT" \
        --device "$DEVICE" \
        --segment_batch_size "$SEG_BATCH" \
        --g_filters "$G_FILTERS" \
        ${hole_args[@]+"${hole_args[@]}"} 2>&1 | tee "$log"

    echo "[$(date '+%H:%M:%S')] WER -> ${wer_csv}"
    "$PYTHON_BIN" evaluation/calculate_wer.py \
        --audio_dir "$out_dir" \
        --transcripts_json transcripts.json \
        --test_csv test.csv \
        --output_csv "$wer_csv" \
        --device "$DEVICE" 2>&1 | tee -a "$log"
}

for gap in $GAPS; do
    run_one "$gap"
done

echo
echo "Done. Audio in enhanced_audio/melregan-clean-*ms/, WER in results/melregan_clean_wer*.csv"
