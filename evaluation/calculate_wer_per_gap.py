# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Compute WER on `test/clean_aligned/` and `test/noisy/` after gap injection.

For every gap_ms ∈ {20, 40, 60, 80, 100}:
  1. read the source WAV (mono, 16 kHz),
  2. inject holes with `apply_time_holes(interval=1000 ms, hole=gap_ms,
     seed=1337+i)` — matching the rest of the pipeline,
  3. transcribe with `torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H`,
  4. compute WER against the reference transcripts in `transcripts.json`
     (indexed via `test.csv`).

Outputs `results/{tag}_wer-{gap}ms.csv` with the same schema as the existing
`clean_wer.csv` / `noisy_wer.csv` (gap=0 is not touched).

Usage:
  python evaluation/calculate_wer_per_gap.py \
    --tag clean --src test/clean_aligned [--device mps]
  python evaluation/calculate_wer_per_gap.py \
    --tag noisy --src test/noisy [--device mps]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from librosa import resample as librosa_resample
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from evaluate_hifigan import apply_time_holes  # type: ignore[import-not-found]
from calculate_wer import (  # type: ignore[import-not-found]
    WerRunner,
    extract_id_from_filename,
    levenshtein_distance_words,
    load_test_csv,
    load_transcripts_json,
    normalize_text_for_wer,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True, choices=["clean", "noisy"],
                   help="Nazwa pliku wyjściowego: {tag}_wer-{gap}ms.csv.")
    p.add_argument("--src", required=True,
                   help="Katalog źródłowy z plikami WAV (rekursywnie).")
    p.add_argument("--output_dir", default="results")
    p.add_argument("--gaps", default="20,40,60,80,100")
    p.add_argument("--device", default="cpu", help='"cpu", "mps", "cuda".')
    p.add_argument("--hole_interval_ms", type=float, default=1000.0)
    p.add_argument("--hole_seed", type=int, default=1337)
    p.add_argument("--test_csv", default="test.csv")
    p.add_argument("--transcripts_json", default="transcripts.json")
    p.add_argument("--wer_bundle", default="WAV2VEC2_ASR_BASE_960H")
    p.add_argument("--limit", type=int, default=0,
                   help="Tylko N plików (debug); 0 = wszystkie.")
    p.add_argument("--skip_existing", action="store_true",
                   help="Pomiń, jeśli plik wynikowy już istnieje.")
    return p.parse_args()


def _gather_audio(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file()
                  and p.suffix.lower() in {".wav", ".flac"})


def _resolve_transcript(rel_key: str, name: str,
                        test_map: dict, transcripts: dict) -> str | None:
    file_id = extract_id_from_filename(name)
    if file_id is None or file_id not in test_map:
        return None
    speech_file = (test_map[file_id].get("speech_file") or "").strip()
    if not speech_file or speech_file not in transcripts:
        return None
    return transcripts[speech_file]


def _wer_of(ref: str, hyp: str) -> float:
    ref_words = normalize_text_for_wer(ref).split()
    hyp_words = (hyp or "").split()
    if not ref_words:
        return float("nan")
    return levenshtein_distance_words(ref_words, hyp_words) / float(len(ref_words))


def _load_mono_16k(path: Path) -> np.ndarray:
    wave, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if sr != 16000:
        wave = librosa_resample(wave.astype(np.float32, copy=False),
                                 orig_sr=sr, target_sr=16000)
    return wave.astype(np.float32, copy=False)


def process_gap(gap_ms: int, files: list[Path], src_root: Path,
                runner: WerRunner, test_map: dict, transcripts: dict,
                out_path: Path, args: argparse.Namespace) -> None:
    rows: list[dict] = []
    wers: list[float] = []
    for i, path in enumerate(tqdm(files, desc=f"{args.tag}_wer-{gap_ms}ms")):
        rel = path.relative_to(src_root).as_posix()
        ref = _resolve_transcript(rel, path.name, test_map, transcripts)
        row = {
            "relative_path": rel,
            "audio_path": str(path),
            "file_id": extract_id_from_filename(path.name) or "",
            "transcript_ref": ref or "",
            "transcript_hyp": "",
            "wer": "NaN",
            "status": "ok",
            "error": "",
        }
        try:
            if ref is None:
                row["status"] = "error"
                row["error"] = "no transcript"
            else:
                audio = _load_mono_16k(path)
                audio = apply_time_holes(audio, 16000, args.hole_interval_ms,
                                         float(gap_ms), args.hole_seed + i)
                wave = torch.from_numpy(audio).unsqueeze(0)
                hyp = runner.transcribe(wave, 16000)
                row["transcript_hyp"] = hyp
                wer = _wer_of(ref, hyp)
                row["wer"] = f"{wer:.8f}" if not np.isnan(wer) else "NaN"
                if not np.isnan(wer):
                    wers.append(wer)
        except Exception as exc:
            row["status"] = "error"
            row["error"] = str(exc)
        rows.append(row)

    mean = float(np.mean(wers)) if wers else float("nan")
    rows.append({
        "relative_path": "__MEAN__", "audio_path": "", "file_id": "",
        "transcript_ref": "", "transcript_hyp": "",
        "wer": f"{mean:.8f}" if not np.isnan(mean) else "NaN",
        "status": "summary", "error": "",
    })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"[gap={gap_ms}ms] zapisano {out_path}  | mean WER = {mean:.4f}  | n={len(wers)}")


def main() -> None:
    args = parse_args()
    src_root = Path(args.src).resolve()
    out_dir = Path(args.output_dir).resolve()
    gaps = [int(g) for g in args.gaps.split(",") if g.strip()]

    if not src_root.is_dir():
        raise RuntimeError(f"Brak katalogu źródłowego: {src_root}")

    files = _gather_audio(src_root)
    if args.limit > 0:
        files = files[: args.limit]
    print(f"[info] Pliki źródłowe: {len(files)} z {src_root}")

    test_map = load_test_csv(Path(args.test_csv).resolve())
    transcripts = load_transcripts_json(Path(args.transcripts_json).resolve())

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA niedostępne, używam CPU.")
        device = torch.device("cpu")
    runner = WerRunner(device=device, bundle_name=args.wer_bundle)
    if not runner.enabled:
        raise RuntimeError(f"ASR niedostępne: {runner.error_note}")

    for gap in gaps:
        out_path = out_dir / f"{args.tag}_wer-{gap}ms.csv"
        if args.skip_existing and out_path.is_file():
            print(f"[skip] {out_path} już istnieje")
            continue
        process_gap(gap, files, src_root, runner, test_map, transcripts, out_path, args)


if __name__ == "__main__":
    main()
