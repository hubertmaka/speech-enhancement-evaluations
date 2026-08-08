# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Backfill DNSMOS columns in `results/hifigan-{gap}ms.csv`.

For every row: read the local `test/noisy/{relative_path}`, inject gaps
(`apply_time_holes` from `evaluate_hifigan.py`, hole_length_ms=gap), cascade
through Mel → HiFi-GAN (same components as the rest of the pipeline) and
compute DNSMOS (`torchmetrics.audio.dnsmos.DeepNoiseSuppressionMeanOpinionScore`).

Updates 4 columns:
  * tm_dnsmos_p808_mos
  * tm_dnsmos_mos_sig
  * tm_dnsmos_mos_bak
  * tm_dnsmos_mos_ovr
and, when present, the summary row (`status='summary'` /
`relative_path='__MEAN__'`). PESQ/STOI/SQUIM/WER columns are untouched.

Usage:
  python evaluation/calculate_hifigan_dnsmos_per_gap.py \
    --csv_dir 'results' --noisy_dir test/noisy \
    --gaps 20,40,60,80,100 [--device cpu|mps|cuda]
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from librosa import resample as librosa_resample
from tqdm import tqdm

# Reuse existing pipeline blocks (no duplication).
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from evaluate_hifigan import (  # type: ignore[import-not-found]
    AudioPreprocessorConfig,
    HiFiGANMelProcessor,
    apply_time_holes,
    build_crossfade_window,
    load_hifigan,
    prepare_audio,
    segment_audio_with_overlap,
)


DNSMOS_COLS = [
    "tm_dnsmos_p808_mos",
    "tm_dnsmos_mos_sig",
    "tm_dnsmos_mos_bak",
    "tm_dnsmos_mos_ovr",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--csv_dir", type=str, default="results",
                   help="Katalog z plikami hifigan-{gap}ms.csv.")
    p.add_argument("--noisy_dir", type=str, default="test/noisy",
                   help="Katalog z noisy WAV (relative_path z CSV).")
    p.add_argument("--gaps", type=str, default="20,40,60,80,100",
                   help="Lista gapów w ms (rozdzielonych przecinkami).")
    p.add_argument("--device", type=str, default="cpu",
                   help='"cpu", "mps" lub "cuda".')
    p.add_argument("--dnsmos_fs", type=int, default=16000)
    p.add_argument("--hole_interval_ms", type=float, default=1000.0)
    p.add_argument("--hole_seed", type=int, default=1337)
    p.add_argument("--segment_sec", type=float, default=2.096)
    p.add_argument("--overlap_sec", type=float, default=0.128)
    p.add_argument("--segment_batch_size", type=int, default=16)
    p.add_argument("--hifigan_source", type=str,
                   default="speechbrain/tts-hifigan-libritts-16kHz")
    p.add_argument("--hifigan_savedir", type=str,
                   default="pretrained_models/speechbrain-hifigan-16k")
    p.add_argument("--limit", type=int, default=0,
                   help="Tylko pierwsze N rekordów (debug); 0 = wszystkie.")
    p.add_argument("--skip_existing", action="store_true",
                   help="Pomiń wiersze, gdzie wszystkie 4 kolumny DNSMOS już są wypełnione.")
    p.add_argument("--dry_run", action="store_true",
                   help="Pokaż plan; nie liczy ani nie zapisuje.")
    return p.parse_args()


def _load_dnsmos(device: torch.device, fs: int):
    mod = importlib.import_module("torchmetrics.audio.dnsmos")
    cls = getattr(mod, "DeepNoiseSuppressionMeanOpinionScore")
    return cls(fs=fs, personalized=False).to(device)


def _resample_if_needed(wave: np.ndarray, src_sr: int, tgt_sr: int) -> np.ndarray:
    if src_sr == tgt_sr:
        return wave
    return librosa_resample(wave.astype(np.float32, copy=False),
                             orig_sr=src_sr, target_sr=tgt_sr)


def _hifigan_inference(audio16k: np.ndarray,
                       mel_processor: HiFiGANMelProcessor,
                       hifi_gan,
                       cfg: AudioPreprocessorConfig,
                       segment_samples: int,
                       overlap_samples: int,
                       segment_batch_size: int,
                       device: torch.device) -> np.ndarray:
    """Kopia rdzenia inferencji z `evaluate_hifigan.py`, bez I/O i loggingu."""
    segments, original_len_resampled, _pad_amount, segment_starts, _hop = \
        segment_audio_with_overlap(audio16k, segment_samples, overlap_samples)

    with torch.no_grad():
        segment_frames = int(1 + (segment_samples - cfg.n_fft) // cfg.hop_length)
        total_frames = (segment_starts[-1] // cfg.hop_length) + segment_frames
        mel_accum = torch.zeros(1, cfg.n_mels, total_frames, device=device)
        weight_accum = torch.zeros(1, 1, total_frames, device=device)

        overlap_frames = overlap_samples // cfg.hop_length
        segment_window = build_crossfade_window(segment_frames, overlap_frames, device)

        for seg_i in range(0, segments.size(0), segment_batch_size):
            batch = segments[seg_i: seg_i + segment_batch_size].to(device)
            batch_starts = segment_starts[seg_i: seg_i + segment_batch_size]

            mel_log_batch = mel_processor(batch)
            mel_linear_batch = torch.exp(mel_log_batch)

            for local_idx, start_sample in enumerate(batch_starts):
                frame_start = start_sample // cfg.hop_length
                frame_end = frame_start + mel_linear_batch.shape[-1]
                mel_seg = mel_linear_batch[local_idx: local_idx + 1]
                mel_accum[:, :, frame_start:frame_end] += mel_seg * segment_window
                weight_accum[:, :, frame_start:frame_end] += segment_window

        full_mel_linear = mel_accum / torch.clamp(weight_accum, min=1e-8)
        full_mel_log = torch.log(torch.clamp(full_mel_linear, min=1e-5))

        waveform = hifi_gan.decode_batch(full_mel_log).squeeze(0).squeeze(0)
        waveform = waveform[:original_len_resampled].detach().cpu().numpy().astype(np.float32)
    return waveform


def _compute_dnsmos(wave16k: np.ndarray, tm_dnsmos, dnsmos_device: torch.device,
                    dnsmos_fs: int) -> dict[str, float]:
    if wave16k.size == 0:
        return {c: float("nan") for c in DNSMOS_COLS}
    wave_dns = _resample_if_needed(wave16k, 16000, dnsmos_fs)
    tensor = torch.from_numpy(wave_dns.astype(np.float32, copy=False)).to(dnsmos_device)
    try:
        out = tm_dnsmos(tensor)
        flat = out.detach().cpu().reshape(-1).tolist()
        if len(flat) >= 4:
            return {
                "tm_dnsmos_p808_mos": float(flat[0]),
                "tm_dnsmos_mos_sig":  float(flat[1]),
                "tm_dnsmos_mos_bak":  float(flat[2]),
                "tm_dnsmos_mos_ovr":  float(flat[3]),
            }
    except Exception as exc:
        print(f"[warn] DNSMOS failed: {exc}")
    return {c: float("nan") for c in DNSMOS_COLS}


def _update_summary_row(df: pd.DataFrame) -> None:
    if "status" not in df.columns:
        return
    mask_summary = df["status"].astype(str).str.lower() == "summary"
    if not mask_summary.any():
        return
    body = df[~mask_summary]
    for col in DNSMOS_COLS:
        if col in df.columns:
            mean = body[col].astype(float).mean(skipna=True)
            df.loc[mask_summary, col] = mean


def process_csv(csv_path: Path, noisy_root: Path, gap_ms: int,
                mel_processor, hifi_gan, cfg: AudioPreprocessorConfig,
                tm_dnsmos, device: torch.device, dnsmos_device: torch.device,
                args: argparse.Namespace) -> None:
    df = pd.read_csv(csv_path)
    for col in DNSMOS_COLS:
        if col not in df.columns:
            df[col] = np.nan

    if "status" in df.columns:
        work_mask = df["status"].astype(str).str.lower() == "ok"
    else:
        work_mask = pd.Series(True, index=df.index)

    work_idx = df.index[work_mask].tolist()
    if args.limit > 0:
        work_idx = work_idx[: args.limit]

    if args.skip_existing:
        already_full = df.loc[work_idx, DNSMOS_COLS].notna().all(axis=1)
        work_idx = [i for i in work_idx if not already_full.loc[i]]

    print(f"[gap={gap_ms}ms] CSV: {csv_path.name} — {len(work_idx)} wierszy do przeliczenia")
    if args.dry_run:
        return

    segment_samples = int(args.segment_sec * cfg.sample_rate)
    overlap_samples = int(args.overlap_sec * cfg.sample_rate)
    overlap_samples = max(0, min(overlap_samples, segment_samples - cfg.hop_length))
    overlap_samples = (overlap_samples // cfg.hop_length) * cfg.hop_length

    for run_i, row_i in enumerate(tqdm(work_idx, desc=f"hifigan-{gap_ms}ms")):
        rel = str(df.at[row_i, "relative_path"])
        in_path = noisy_root / rel
        if not in_path.is_file():
            print(f"[warn] brak wejścia: {in_path}")
            continue
        try:
            audio, sr = sf.read(str(in_path), dtype="float32")
            audio = prepare_audio(audio)
            if sr != cfg.sample_rate:
                audio = _resample_if_needed(audio, sr, cfg.sample_rate)
            audio = apply_time_holes(audio, cfg.sample_rate,
                                     args.hole_interval_ms, float(gap_ms),
                                     args.hole_seed + run_i)
            wave_out = _hifigan_inference(
                audio, mel_processor, hifi_gan, cfg,
                segment_samples, overlap_samples,
                args.segment_batch_size, device,
            )
            scores = _compute_dnsmos(wave_out, tm_dnsmos, dnsmos_device, args.dnsmos_fs)
        except Exception as exc:
            print(f"[warn] {rel}: {exc}")
            scores = {c: float("nan") for c in DNSMOS_COLS}
        for col, val in scores.items():
            df.at[row_i, col] = val

    _update_summary_row(df)
    df.to_csv(csv_path, index=False)
    cnt = {c: int(df[c].notna().sum()) for c in DNSMOS_COLS}
    print(f"[gap={gap_ms}ms] zapisano: {csv_path}  | not-null: {cnt}")


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[info] CUDA niedostępne — przechodzę na CPU.")
        args.device = "cpu"
    device = torch.device(args.device)

    cfg = AudioPreprocessorConfig()
    mel_processor = HiFiGANMelProcessor(cfg).to(device)
    hifi_gan = load_hifigan(source=args.hifigan_source,
                            savedir=args.hifigan_savedir, device=args.device)
    # DNSMOS używa float64, MPS go nie wspiera — zawsze na CPU.
    dnsmos_device = torch.device("cpu")
    tm_dnsmos = _load_dnsmos(dnsmos_device, args.dnsmos_fs)

    csv_dir = Path(args.csv_dir).resolve()
    noisy_root = Path(args.noisy_dir).resolve()
    gaps = [int(g.strip()) for g in args.gaps.split(",") if g.strip()]

    for gap in gaps:
        suffix = "" if gap == 0 else f"-{gap}ms"
        csv_path = csv_dir / f"hifigan{suffix}.csv"
        if not csv_path.is_file():
            print(f"[warn] brak {csv_path} — pomijam")
            continue
        process_csv(csv_path, noisy_root, gap, mel_processor, hifi_gan, cfg,
                    tm_dnsmos, device, dnsmos_device, args)


if __name__ == "__main__":
    main()
