#!/usr/bin/env bash
# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
# Run MelReGAN on test/noisy for gap variants (default: 0 ms and 20 ms).
# Enhanced audio -> enhanced_audio/melregan-<gap>ms/
#
# Usage:
#   bash MelReGAN/scripts/run_test_baseline.sh
#   DEVICE=cpu bash MelReGAN/scripts/run_test_baseline.sh
#   GAPS="0 20" SEG_BATCH=16 bash MelReGAN/scripts/run_test_baseline.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
DEVICE="${DEVICE:-mps}"
SEG_BATCH="${SEG_BATCH:-8}"
G_FILTERS="${G_FILTERS:-128}"
CKPT="${CKPT:-./checkpoints/melregan/generator.pt}"
SUBSET="${SUBSET:-test}"
HOLE_INTERVAL_MS="${HOLE_INTERVAL_MS:-1000}"
HOLE_SEED="${HOLE_SEED:-1337}"
GAPS="${GAPS:-0 20}"

mkdir -p logs

run_one() {
    local gap_ms="$1"
    local out_dir="enhanced_audio/melregan-${gap_ms}ms"
    local log="logs/melregan-${gap_ms}ms.log"
    echo "=========================================="
    echo "[$(date '+%H:%M:%S')] MelReGAN gap=${gap_ms}ms -> ${out_dir}"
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
        ${hole_args[@]+"${hole_args[@]}"} 2>&1 | tee "$log"
}

for gap in $GAPS; do
    run_one "$gap"
done

echo
echo "Done. Enhanced audio in enhanced_audio/melregan-{${GAPS// /,}}ms/"
echo "Logs in logs/melregan-*ms.log"
