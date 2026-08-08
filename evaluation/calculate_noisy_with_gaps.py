# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Compute audio metrics on the NOISY signal after injecting time holes.

For every gap length in {0, 20, 40, 60, 80, 100} ms, writes
``results/noisy_metrics-<gap>ms.csv`` (or ``noisy_metrics.csv`` for gap=0).
Rows correspond to files under ``test/noisy`` (SNR encoded in the filename),
columns hold:

  - intrusive metrics (PESQ, STOI, ESTOI, SI-SDR, SI-SNR, C-SI-SNR) computed
    ``noisy_with_gap`` vs ``clean`` and ``noisy_with_gap`` vs ``hfg_clean``;
  - reference-free metrics (DNSMOS, SQUIM) computed on ``noisy_with_gap`` alone.

The noisy/clean/hfg_clean file paths are discovered via
``results/melregan_metrics-<gap>ms.csv`` (produced by a MelReGAN evaluation run):
the ``noisy_path`` / ``clean_path`` columns are mapped to the local
``test/noisy`` and ``test/clean_aligned`` directories. ``hfg_clean`` is taken
from ``test/clean_hifigan``. Holes are injected via ``apply_time_holes`` from
``MelReGAN.inference`` so behaviour matches the model exactly.

Usage:

    python evaluation/calculate_noisy_with_gaps.py \
        --device mps \
        --gaps 0,20,40,60,80,100

Outputs:
    results/noisy_metrics.csv          # gap = 0 ms (no holes)
    results/noisy_metrics-20ms.csv
    results/noisy_metrics-40ms.csv
    ...
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torchaudio

# Reuse existing building blocks
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from calculate_metrics import (  # type: ignore
    MetricsRunner,
    align_pair,
    collect_audio_files,
    load_mono,
    resample_if_needed,
    safe_mean,
    tensor_to_float,
    write_csv,
)
sys.path.insert(0, str(_HERE.parent))
from MelReGAN.inference import apply_time_holes  # type: ignore


REPO_ROOT = _HERE.parent
DEFAULT_GAPS = (0, 20, 40, 60, 80, 100)
DEFAULT_HOLE_INTERVAL_MS = 1000.0
DEFAULT_HOLE_SEED = 1337


# ---------------------------------------------------------------------------
# Mapowanie ścieżek z CSV → lokalne pliki
# ---------------------------------------------------------------------------


def _local_from_relative(root: Path, relative_path: str) -> Path | None:
    """Pliki w CSV mają ścieżki absolutne z Kaggle, ale ``relative_path`` jest
    używalny lokalnie: poskładaj root + relative_path i zwróć, jeśli istnieje.
    """
    p = (root / relative_path).resolve()
    return p if p.is_file() else None


def _gap_csv_path(input_dir: Path, gap_ms: int) -> Path:
    suffix = "" if gap_ms == 0 else f"-{gap_ms}ms"
    return input_dir / f"melregan_metrics{suffix}.csv"


def _out_csv_path(input_dir: Path, gap_ms: int) -> Path:
    suffix = "" if gap_ms == 0 else f"-{gap_ms}ms"
    return input_dir / f"noisy_metrics{suffix}.csv"


# ---------------------------------------------------------------------------
# Single-file evaluator (intrusive only — uses our own block)
# ---------------------------------------------------------------------------


def _compute_intrusive(
    runner: MetricsRunner,
    pred: torch.Tensor, pred_sr: int,
    ref: torch.Tensor, ref_sr: int,
) -> dict[str, float]:
    p16 = resample_if_needed(pred, pred_sr, 16000).to(runner.device)
    r16 = resample_if_needed(ref, ref_sr, 16000).to(runner.device)
    return runner._compute_intrusive_block(p16, r16)


def _compute_nonintrusive(
    runner: MetricsRunner,
    pred: torch.Tensor, pred_sr: int,
    clean_for_nmr: torch.Tensor, clean_sr: int,
) -> dict[str, float]:
    out: dict[str, float] = {
        "tm_dnsmos_p808_mos": float("nan"),
        "tm_dnsmos_mos_sig":  float("nan"),
        "tm_dnsmos_mos_bak":  float("nan"),
        "tm_dnsmos_mos_ovr":  float("nan"),
        "squim_pesq":  float("nan"),
        "squim_stoi":  float("nan"),
        "squim_estoi": float("nan"),
        "squim_si_sdr": float("nan"),
        "squim_mos":    float("nan"),
    }
    p16 = resample_if_needed(pred, pred_sr, 16000).to(runner.device)

    if runner.tm_dnsmos is not None:
        try:
            p_dns = resample_if_needed(pred, pred_sr, runner.dnsmos_fs).to(runner.device)
            dns_out = runner.tm_dnsmos(p_dns)
            if isinstance(dns_out, torch.Tensor):
                dns_flat = dns_out.detach().cpu().reshape(-1).tolist()
                if len(dns_flat) >= 4:
                    out["tm_dnsmos_p808_mos"] = float(dns_flat[0])
                    out["tm_dnsmos_mos_sig"]  = float(dns_flat[1])
                    out["tm_dnsmos_mos_bak"]  = float(dns_flat[2])
                    out["tm_dnsmos_mos_ovr"]  = float(dns_flat[3])
        except Exception as exc:
            print(f"[warn] DNSMOS: {exc}")

    if runner.squim_objective is not None:
        try:
            with torch.no_grad():
                obj_out = runner.squim_objective(p16)
            if isinstance(obj_out, (tuple, list)):
                if len(obj_out) >= 1: out["squim_stoi"]   = tensor_to_float(obj_out[0])
                if len(obj_out) >= 2: out["squim_pesq"]   = tensor_to_float(obj_out[1])
                if len(obj_out) >= 3: out["squim_si_sdr"] = tensor_to_float(obj_out[2])
                if len(obj_out) >= 4: out["squim_estoi"]  = tensor_to_float(obj_out[3])
        except Exception as exc:
            print(f"[warn] SQUIM obj: {exc}")

    if runner.squim_subjective is not None:
        try:
            c16 = resample_if_needed(clean_for_nmr, clean_sr, 16000).to(runner.device)
            nmr = runner._get_nmr(c16)
            nmr = align_pair(nmr, p16)[0]
            with torch.no_grad():
                mos = runner.squim_subjective(p16, nmr)
            out["squim_mos"] = tensor_to_float(mos)
        except Exception as exc:
            print(f"[warn] SQUIM subj: {exc}")

    return out


# ---------------------------------------------------------------------------
# Główna pętla per gap
# ---------------------------------------------------------------------------


_INTRUSIVE_BASE: tuple[str, ...] = MetricsRunner.INTRUSIVE_BASE_KEYS

# Kolumny wyjściowe (kolejność dla CSV)
ALL_INTRUSIVE_VS_CLEAN = list(_INTRUSIVE_BASE)                     # tm_pesq, tm_stoi, ...
ALL_INTRUSIVE_VS_HFG   = [f"{k}_vs_hfg" for k in _INTRUSIVE_BASE]
ALL_NONINTRUSIVE = [
    "tm_dnsmos_p808_mos", "tm_dnsmos_mos_sig",
    "tm_dnsmos_mos_bak",  "tm_dnsmos_mos_ovr",
    "squim_pesq", "squim_stoi", "squim_estoi", "squim_si_sdr", "squim_mos",
]
ALL_METRIC_KEYS = ALL_INTRUSIVE_VS_CLEAN + ALL_INTRUSIVE_VS_HFG + ALL_NONINTRUSIVE


def process_gap(
    runner: MetricsRunner,
    input_dir: Path,
    repo_root: Path,
    gap_ms: int,
    hole_interval_ms: float,
    hole_seed: int,
    overwrite: bool = False,
) -> Path | None:
    out_csv = _out_csv_path(input_dir, gap_ms)
    if out_csv.exists() and not overwrite:
        print(f"[skip] {out_csv} już istnieje (użyj --overwrite, by nadpisać)")
        return out_csv

    src_csv = _gap_csv_path(input_dir, gap_ms)
    if not src_csv.is_file():
        print(f"[warn] Brakuje pliku źródłowego: {src_csv} — pomijam gap={gap_ms} ms")
        return None
    print(f"[info] Czytam: {src_csv}")
    df = pd.read_csv(src_csv)
    if "relative_path" not in df.columns:
        print(f"[warn] brak kolumny relative_path w {src_csv} — pomijam")
        return None
    df = df[df["relative_path"] != "__MEAN__"]
    df = df[df.get("status", pd.Series(["ok"] * len(df))).astype(str) == "ok"]
    df = df.reset_index(drop=True)

    # Mapowanie lokalne
    noisy_dir = repo_root / "test" / "noisy"
    clean_dir = repo_root / "test" / "clean_aligned"
    hfg_dir   = repo_root / "test" / "clean_hifigan"

    # Index po stem (bo clean_hifigan może mieć tylko podstawowe nazwy)
    hfg_map = collect_audio_files(hfg_dir, (".wav", ".flac")) if hfg_dir.is_dir() else {}
    # build basename + stem index dla łączenia
    hfg_by_stem = defaultdict(list)
    hfg_by_name = defaultdict(list)
    for k, p in hfg_map.items():
        hfg_by_stem[p.stem].append(p)
        hfg_by_name[p.name].append(p)

    rows: list[dict[str, str]] = []
    agg: dict[str, list[float]] = defaultdict(list)

    total = len(df)
    for i, rel in enumerate(df["relative_path"].tolist()):
        if (i + 1) % 25 == 0 or i == 0:
            print(f"[info] [{i+1}/{total}] gap={gap_ms} ms — {rel}")
        noisy_p = _local_from_relative(noisy_dir, rel)
        clean_p = _local_from_relative(clean_dir, rel)
        if noisy_p is None or clean_p is None:
            row = {"relative_path": rel, "status": "missing", "error": "noisy/clean not found"}
            for k in ALL_METRIC_KEYS:
                row[k] = "NaN"
            rows.append(row)
            continue

        # hfg path: try exact relative, then stem
        hfg_p = _local_from_relative(hfg_dir, rel)
        if hfg_p is None:
            cands = hfg_by_stem.get(Path(rel).stem) or hfg_by_name.get(Path(rel).name)
            hfg_p = cands[0] if cands else None

        try:
            noisy_w, sr = load_mono(noisy_p)
            clean_w, c_sr = load_mono(clean_p)
            # Stosujemy przerwy do noisy
            if gap_ms > 0:
                arr = noisy_w.squeeze(0).cpu().numpy()
                arr = apply_time_holes(arr, sr, hole_interval_ms, float(gap_ms), hole_seed + i)
                noisy_w = torch.from_numpy(arr).unsqueeze(0).float()

            # intruzywne vs clean
            base = _compute_intrusive(runner, noisy_w, sr, clean_w, c_sr)
            # intruzywne vs hfg
            hfg_block: dict[str, float] = {k: float("nan") for k in _INTRUSIVE_BASE}
            if hfg_p is not None:
                try:
                    hfg_w, h_sr = load_mono(hfg_p)
                    hfg_block = _compute_intrusive(runner, noisy_w, sr, hfg_w, h_sr)
                except Exception as exc:
                    print(f"[warn] hfg load/eval: {rel}: {exc}")
            # bezreferencyjne na noisy-with-gap
            nintr = _compute_nonintrusive(runner, noisy_w, sr, clean_w, c_sr)

            row = {"relative_path": rel, "status": "ok", "error": ""}
            for k, v in base.items():
                row[k] = "NaN" if math.isnan(v) else f"{v:.8f}"
                agg[k].append(v)
            for k, v in hfg_block.items():
                kk = f"{k}_vs_hfg"
                row[kk] = "NaN" if math.isnan(v) else f"{v:.8f}"
                agg[kk].append(v)
            for k, v in nintr.items():
                row[k] = "NaN" if math.isnan(v) else f"{v:.8f}"
                agg[k].append(v)
            rows.append(row)
        except Exception as exc:
            print(f"[error] {rel}: {exc}")
            row = {"relative_path": rel, "status": "error", "error": str(exc)}
            for k in ALL_METRIC_KEYS:
                row[k] = "NaN"
            rows.append(row)

    # Wiersz podsumowujący
    summary = {"relative_path": "__MEAN__", "status": "summary", "error": ""}
    for k in ALL_METRIC_KEYS:
        m = safe_mean(agg[k])
        summary[k] = "NaN" if math.isnan(m) else f"{m:.8f}"
    rows.append(summary)

    write_csv(rows, out_csv)
    print(f"[done] Zapisano: {out_csv}")
    return out_csv


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    ap.add_argument("--input-dir", type=Path, default=REPO_ROOT / "results",
                    help="Katalog z plikami melregan_metrics-*.csv (= input/output).")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT,
                    help="Korzeń repo (do mapowania ścieżek test/noisy itp.).")
    ap.add_argument("--gaps", type=str, default=",".join(str(g) for g in DEFAULT_GAPS),
                    help="Lista przerw [ms] oddzielonych przecinkiem.")
    ap.add_argument("--hole-interval-ms", type=float, default=DEFAULT_HOLE_INTERVAL_MS,
                    help="Co ile ms pojawia się przerwa (default 1000).")
    ap.add_argument("--hole-seed", type=int, default=DEFAULT_HOLE_SEED,
                    help="Seed bazowy do pozycji przerw (per-plik dodawany jest indeks).")
    ap.add_argument("--device", type=str, default="cpu", help="cpu | mps | cuda")
    ap.add_argument("--dnsmos-fs", type=int, default=16000)
    ap.add_argument("--overwrite", action="store_true", help="Nadpisuj istniejące CSV.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    gaps = [int(x.strip()) for x in args.gaps.split(",") if x.strip()]
    device = torch.device(args.device)

    print(f"[info] Inicjalizuję MetricsRunner na {device}")
    runner = MetricsRunner(device=device, nmr_path=None, dnsmos_fs=args.dnsmos_fs)

    for gap in gaps:
        process_gap(
            runner=runner,
            input_dir=args.input_dir,
            repo_root=args.repo_root,
            gap_ms=gap,
            hole_interval_ms=args.hole_interval_ms,
            hole_seed=args.hole_seed,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
