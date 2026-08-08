#!/usr/bin/env bash
# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
# Run RVAE on test/noisy for all gap variants (0/20/40/60/80/100 ms).
# Output -> enhanced_audio/rvae-<gap>ms/
#
# Usage:
#   bash evaluation/run_rvae_test_gaps.sh
#   GAPS="0 100" bash evaluation/run_rvae_test_gaps.sh
#   DEVICE=cuda NITER=200 bash evaluation/run_rvae_test_gaps.sh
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
GAPS="${GAPS:-0 20 40 60 80 100}"
NITER="${NITER:-200}"
NMF_RANK="${NMF_RANK:-8}"
NEPOCHS_E="${NEPOCHS_E:-1}"
NSAMPLES_E="${NSAMPLES_E:-1}"
NSAMPLES_WF="${NSAMPLES_WF:-1}"
LR="${LR:-1e-3}"

mkdir -p logs

run_one() {
    local gap_ms="$1"
    local out_dir="enhanced_audio/rvae-${gap_ms}ms"
    local log="logs/rvae-${gap_ms}ms.log"
    echo "=========================================="
    echo "[$(date '+%H:%M:%S')] RVAE gap=${gap_ms}ms -> ${out_dir}"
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
        ${hole_args[@]+"${hole_args[@]}"} 2>&1 | tee "$log"
}

for gap in $GAPS; do
    run_one "$gap"
done

echo
echo "Done. Results: enhanced_audio/rvae-{${GAPS// /,}}ms/"
echo "Logs: logs/rvae-*ms.log"
