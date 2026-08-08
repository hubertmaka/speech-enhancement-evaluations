#!/usr/bin/env bash
# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
# Run RVAE on blind_testset (flat *.wav directory at 48 kHz).
# Hardlinks blind/*.wav into a fake subset dir matching <root>/<subset>/noisy/*.wav
# so evaluate_rvae.py (which expects that layout) works without changes.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
DEVICE="${DEVICE:-cpu}"
SAVED_MODEL="${SAVED_MODEL:-./DVAE_SE/trained_models/vb_rvae}"
STATE_DICT_FILE="${STATE_DICT_FILE:-RVAE_final_epoch277.pt}"
BLIND_DIR="${BLIND_DIR:-blind_testset}"
OUT_DIR="${OUT_DIR:-enhanced_audio/rvae-blind}"
LOG="${LOG:-logs/rvae-blind.log}"
STAGE_SUBSET="${STAGE_SUBSET:-.rvae_blind_stage}"
NITER="${NITER:-200}"
NMF_RANK="${NMF_RANK:-8}"
NEPOCHS_E="${NEPOCHS_E:-1}"
NSAMPLES_E="${NSAMPLES_E:-1}"
NSAMPLES_WF="${NSAMPLES_WF:-1}"
LR="${LR:-1e-3}"

if [[ ! -d "$ROOT_DIR/$BLIND_DIR" ]]; then
    echo "ERROR: missing dir '$BLIND_DIR' under $ROOT_DIR" >&2
    exit 2
fi

STAGE_DIR="$ROOT_DIR/$STAGE_SUBSET"
STAGE_NOISY="$STAGE_DIR/noisy"

mkdir -p logs "$OUT_DIR" "$STAGE_DIR"
rm -rf "$STAGE_NOISY"
mkdir -p "$STAGE_NOISY"

echo "==[$(date '+%H:%M:%S')] RVAE blind -> $OUT_DIR=="
echo "    input  : $ROOT_DIR/$BLIND_DIR ($(find "$ROOT_DIR/$BLIND_DIR" -maxdepth 1 -name '*.wav' | wc -l | tr -d ' ') files)"
echo "    stage  : $STAGE_NOISY (hardlinks)"
echo "    log    : $LOG"

count=0
for src in "$ROOT_DIR/$BLIND_DIR"/*.wav; do
    ln "$src" "$STAGE_NOISY/$(basename "$src")"
    count=$((count + 1))
done
echo "    staged : $count files"

"$PYTHON_BIN" evaluation/evaluate_rvae.py \
    --root_dir "$ROOT_DIR" \
    --subset "$STAGE_SUBSET" \
    --enhanced_dir "$OUT_DIR" \
    --saved_model "$SAVED_MODEL" \
    --state_dict_file "$STATE_DICT_FILE" \
    --device "$DEVICE" \
    --niter "$NITER" \
    --nmf_rank "$NMF_RANK" \
    --nepochs_E_step "$NEPOCHS_E" \
    --nsamples_E_step "$NSAMPLES_E" \
    --nsamples_WF "$NSAMPLES_WF" \
    --lr "$LR" 2>&1 | tee "$LOG"

rm -rf "$STAGE_NOISY"
rmdir "$STAGE_DIR" 2>/dev/null || true
