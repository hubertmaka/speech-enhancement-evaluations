#!/usr/bin/env bash
# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
# Run MelReGAN on blind_testset (a flat directory of *.wav files).
# Stages hardlinks under <ROOT>/<STAGE>/noisy because evaluate.py expects
# the <root>/<subset>/noisy/*.wav layout.
#
# Usage:
#   bash MelReGAN/scripts/run_blind.sh
#   DEVICE=cpu bash MelReGAN/scripts/run_blind.sh
#   SEG_BATCH=16 bash MelReGAN/scripts/run_blind.sh
#   BLIND_DIR=blind_testset OUT_DIR=enhanced_audio/melregan-blind bash MelReGAN/scripts/run_blind.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
DEVICE="${DEVICE:-mps}"
SEG_BATCH="${SEG_BATCH:-8}"
G_FILTERS="${G_FILTERS:-128}"
CKPT="${CKPT:-./checkpoints/melregan/generator.pt}"
BLIND_DIR="${BLIND_DIR:-blind_testset}"
OUT_DIR="${OUT_DIR:-enhanced_audio/melregan-blind}"
LOG="${LOG:-logs/melregan-blind.log}"
STAGE_SUBSET="${STAGE_SUBSET:-.melregan_blind_stage}"

if [[ ! -d "$ROOT_DIR/$BLIND_DIR" ]]; then
    echo "ERROR: missing directory '$BLIND_DIR' in $ROOT_DIR" >&2
    exit 2
fi

STAGE_DIR="$ROOT_DIR/$STAGE_SUBSET"
STAGE_NOISY="$STAGE_DIR/noisy"
# evaluate.py calls Path.resolve() on each noisy path and then relative_to(noisy_root).
# A symlink to the whole directory does not work because resolve() would follow it out
# of the staged root. We use per-file hardlinks (same filesystem -> zero cost, resolve()
# returns the staged path because a hardlink is not a symlink).
mkdir -p logs "$OUT_DIR" "$STAGE_DIR"
rm -rf "$STAGE_NOISY"
mkdir -p "$STAGE_NOISY"
echo "==[$(date '+%H:%M:%S')] MelReGAN blind -> $OUT_DIR=="
echo "    input : $ROOT_DIR/$BLIND_DIR ($(find "$ROOT_DIR/$BLIND_DIR" -maxdepth 1 -name '*.wav' | wc -l | tr -d ' ') files)"
echo "    stage : $STAGE_NOISY (hardlinks)"
echo "    log   : $LOG"
count=0
for src in "$ROOT_DIR/$BLIND_DIR"/*.wav; do
    ln "$src" "$STAGE_NOISY/$(basename "$src")"
    count=$((count + 1))
done
echo "    staged: $count files"

"$PYTHON_BIN" -m MelReGAN.evaluate \
    --root_dir "$ROOT_DIR" \
    --subset "$STAGE_SUBSET" \
    --enhanced_dir "$OUT_DIR" \
    --ckpt "$CKPT" \
    --device "$DEVICE" \
    --segment_batch_size "$SEG_BATCH" \
    --g_filters "$G_FILTERS" 2>&1 | tee "$LOG"

rm -rf "$STAGE_NOISY"
rmdir "$STAGE_DIR" 2>/dev/null || true
