# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Load every CSV consumed by ``plot_results.py`` into a ``DataBundle``.

Loading is split out so the main plotting script stays focused on figure
generation. Uses config constants from ``_plot_config``.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _plot_config import (
	ALL_METRICS, BLIND_BASENAMES, BLIND_METRICS,
	GAP_SIZES_MS, REF_NOISY,
	SNR_BIN_EDGES, SNR_BIN_LABELS, SNR_RE,
	TEST_METRIC_BASENAMES, TEST_WER_BASENAMES,
)


@dataclass
class DataBundle:
	"""Every DataFrame the plotter needs."""

	test_metrics: pd.DataFrame              # long-form: model, gap_ms, file, metrics
	test_wer:     pd.DataFrame
	clean_wer:    pd.DataFrame
	noisy_wer:    pd.DataFrame
	blind:        pd.DataFrame
	blind_noisy:  pd.DataFrame
	training:     pd.DataFrame
	# Raw reference frames (before injection into test_metrics).
	clean_ref:        pd.DataFrame = field(default_factory=pd.DataFrame)
	clean_hfg_ref:    pd.DataFrame = field(default_factory=pd.DataFrame)
	noisy_ref_per_gap: dict[int, pd.DataFrame] = field(default_factory=dict)
	# Reference WER per gap (gap=0 from clean_wer/noisy_wer; gap>0 from
	# *_wer-{gap}ms.csv when present).
	clean_wer_per_gap: dict[int, pd.DataFrame] = field(default_factory=dict)
	noisy_wer_per_gap: dict[int, pd.DataFrame] = field(default_factory=dict)
	# MelReGAN WER on the clean signal with injected gaps.
	mgr_clean_wer_per_gap: dict[int, pd.DataFrame] = field(default_factory=dict)


def _extract_snr(rel_path: str) -> float:
	m = SNR_RE.search(str(rel_path))
	return float(m.group(1)) if m else np.nan


def _add_snr_columns(df: pd.DataFrame) -> pd.DataFrame:
	if df is None or df.empty or "relative_path" not in df.columns:
		return df
	df = df.copy()
	df["snr_db"] = df["relative_path"].apply(_extract_snr)
	df["snr_bin"] = pd.cut(
		df["snr_db"], bins=SNR_BIN_EDGES, labels=SNR_BIN_LABELS,
		include_lowest=True, right=False,
	)
	return df


def _gap_paths(input_dir: Path, basename: str) -> dict[int, Path]:
	alt = (basename.replace("_metrics", "") if "_metrics" in basename
	       else f"{basename}_metrics")

	def _resolve(gap: int) -> Path | None:
		suffix = "" if gap == 0 else f"-{gap}ms"
		for name in (f"{basename}{suffix}.csv", f"{alt}{suffix}.csv"):
			p = input_dir / name
			if p.is_file():
				return p
		return None

	out: dict[int, Path] = {}
	for gap in GAP_SIZES_MS:
		p = _resolve(gap)
		if p is not None:
			out[gap] = p
	return out


def _strip_summary(df: pd.DataFrame) -> pd.DataFrame:
	if df is None or df.empty:
		return df
	if "status" in df.columns:
		df = df[df["status"].astype(str).str.lower() == "ok"].copy()
	if "relative_path" in df.columns:
		df = df[df["relative_path"] != "__MEAN__"].copy()
	return df


def _load_test_metrics(input_dir: Path) -> pd.DataFrame:
	frames: list[pd.DataFrame] = []
	keep_metrics = set(ALL_METRICS.keys())

	def _is_helper_col(col: str) -> bool:
		if col.endswith("_vs_hfg"):
			return True
		if col.startswith("noisy_") and ("_vs_clean" in col or "_vs_hfg" in col):
			return True
		return False

	for model, base in TEST_METRIC_BASENAMES.items():
		# Optional overlay: *_vs_hfg.csv files carry columns computed against
		# HiFi-GAN clean. MelReGAN per-gap base files omit them, so overlay
		# from a sibling *_vs_hfg.csv when available.
		overlay_paths: dict[int, Path] = {}
		for gap in GAP_SIZES_MS:
			suffix = "" if gap == 0 else f"-{gap}ms"
			cand = input_dir / f"{base}{suffix}_vs_hfg.csv"
			if cand.is_file():
				overlay_paths[gap] = cand
		for gap, path in _gap_paths(input_dir, base).items():
			df = pd.read_csv(path)
			df = _strip_summary(df)
			cols = ["relative_path"] + [c for c in df.columns
			                             if c in keep_metrics or _is_helper_col(c)]
			df = df[cols].copy()
			if gap in overlay_paths:
				over = pd.read_csv(overlay_paths[gap])
				over = _strip_summary(over)
				over_cols = ["relative_path"] + [c for c in over.columns
				                                  if c.endswith("_vs_hfg")
				                                  and not c.startswith("noisy_")]
				if len(over_cols) > 1:
					over = over[over_cols].drop_duplicates(subset=["relative_path"])
					for c in over_cols[1:]:
						if c in df.columns:
							df = df.drop(columns=[c])
					df = df.merge(over, on="relative_path", how="left")
			df["model"] = model
			df["gap_ms"] = gap
			frames.append(df)
	if not frames:
		raise RuntimeError("No test metric files found.")
	out = pd.concat(frames, ignore_index=True, sort=False)
	return _add_snr_columns(out)


def _load_wer_per_model(input_dir: Path) -> pd.DataFrame:
	frames: list[pd.DataFrame] = []
	for model, base in TEST_WER_BASENAMES.items():
		for gap, path in _gap_paths(input_dir, base).items():
			df = pd.read_csv(path, usecols=lambda c: c in {"relative_path", "wer"})
			df = df[df.get("wer").notna()] if "wer" in df.columns else df.iloc[0:0]
			df = df.copy()
			df["model"] = model
			df["gap_ms"] = gap
			frames.append(df)
	if not frames:
		return pd.DataFrame(columns=["relative_path", "wer", "model", "gap_ms", "snr_db", "snr_bin"])
	out = pd.concat(frames, ignore_index=True)
	return _add_snr_columns(out)


def _load_simple_wer(path: Path) -> pd.DataFrame:
	if not path.is_file():
		return pd.DataFrame(columns=["relative_path", "wer", "snr_db", "snr_bin"])
	df = pd.read_csv(path, usecols=lambda c: c in {"relative_path", "wer"})
	df = df[df["wer"].notna()].copy()
	return _add_snr_columns(df)


def _load_blind(input_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
	frames: list[pd.DataFrame] = []
	keep_cols = ["relative_path", *BLIND_METRICS]
	for model, base in BLIND_BASENAMES.items():
		p = input_dir / f"{base}.csv"
		if not p.is_file():
			continue
		df = pd.read_csv(p)
		df = _strip_summary(df)
		df = df[[c for c in keep_cols if c in df.columns]].copy()
		df["model"] = model
		frames.append(df)
	blind = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()

	noisy_p = input_dir / "blind_metrics.csv"
	if noisy_p.is_file():
		bn = pd.read_csv(noisy_p)
		bn = _strip_summary(bn)
		bn = bn[[c for c in keep_cols if c in bn.columns]].copy()
		bn["model"] = REF_NOISY
	else:
		bn = pd.DataFrame()
	return blind, bn


def _load_training(input_dir: Path) -> pd.DataFrame:
	p = input_dir / "training-metrics-final.csv"
	return pd.read_csv(p) if p.is_file() else pd.DataFrame()


def _load_ref_csv(path: Path) -> pd.DataFrame:
	if not path.is_file():
		return pd.DataFrame()
	df = pd.read_csv(path)
	return _strip_summary(df)


def _load_noisy_per_gap(input_dir: Path) -> dict[int, pd.DataFrame]:
	"""Load ``noisy_metrics-<gap>ms.csv`` for every gap.

	Empty dict when the files are missing — the plotter then falls back to
	broadcasting the gap=0 row (see ``_inject_reference_models``).
	"""
	out: dict[int, pd.DataFrame] = {}
	for gap in GAP_SIZES_MS:
		suffix = "" if gap == 0 else f"-{gap}ms"
		p = input_dir / f"noisy_metrics{suffix}.csv"
		if p.is_file():
			df = _strip_summary(pd.read_csv(p))
			df["gap_ms"] = gap
			out[gap] = df
	return out


def _load_ref_wer_per_gap(input_dir: Path, tag: str,
                          base_df: pd.DataFrame) -> dict[int, pd.DataFrame]:
	"""Load ``{tag}_wer-{gap}ms.csv`` for gap ∈ GAP_SIZES_MS.

	gap=0 reuses the already-loaded ``{tag}_wer.csv`` (``base_df``). Missing
	files simply drop that gap from the returned dict.
	"""
	out: dict[int, pd.DataFrame] = {}
	for gap in GAP_SIZES_MS:
		if gap == 0:
			if base_df is not None and not base_df.empty:
				out[0] = base_df
			continue
		p = input_dir / f"{tag}_wer-{gap}ms.csv"
		if p.is_file():
			out[gap] = _load_simple_wer(p)
	return out


def load_all(input_dir: Path) -> DataBundle:
	test_metrics = _load_test_metrics(input_dir)
	test_wer     = _load_wer_per_model(input_dir)
	clean_wer    = _load_simple_wer(input_dir / "clean_wer.csv")
	noisy_wer    = _load_simple_wer(input_dir / "noisy_wer.csv")
	clean_wer_per_gap = _load_ref_wer_per_gap(input_dir, "clean", clean_wer)
	noisy_wer_per_gap = _load_ref_wer_per_gap(input_dir, "noisy", noisy_wer)
	mgr_clean_wer    = _load_simple_wer(input_dir / "melregan_clean_wer.csv")
	mgr_clean_wer_per_gap = _load_ref_wer_per_gap(input_dir, "melregan_clean", mgr_clean_wer)
	blind, blind_noisy = _load_blind(input_dir)
	training     = _load_training(input_dir)
	clean_ref    = _load_ref_csv(input_dir / "clean_metrics.csv")
	clean_hfg    = _load_ref_csv(input_dir / "clean_hifigan_metrics.csv")
	noisy_per_gap = _load_noisy_per_gap(input_dir)

	print(f"Test metric rows:            {len(test_metrics):>7}")
	print(f"Test WER rows:               {len(test_wer):>7}")
	print(f"Clean WER rows:              {len(clean_wer):>7}")
	print(f"Noisy WER rows:              {len(noisy_wer):>7}")
	print(f"Blind rows:                  {len(blind):>7}")
	print(f"Blind (noisy) rows:          {len(blind_noisy):>7}")
	print(f"Training history rows:       {len(training):>7}")
	print(f"Clean reference rows:        {len(clean_ref):>7}")
	print(f"Clean->HiFiGAN ref rows:     {len(clean_hfg):>7}")
	print(f"noisy_metrics-*ms per gap:   {{ {', '.join(f'{g}:{len(d)}' for g, d in noisy_per_gap.items())} }}")
	print(f"Clean WER per gap:           {{ {', '.join(f'{g}:{len(d)}' for g, d in clean_wer_per_gap.items())} }}")
	print(f"Noisy WER per gap:           {{ {', '.join(f'{g}:{len(d)}' for g, d in noisy_wer_per_gap.items())} }}")
	print(f"MelReGAN(clean) WER per gap: {{ {', '.join(f'{g}:{len(d)}' for g, d in mgr_clean_wer_per_gap.items())} }}")
	return DataBundle(
		test_metrics=test_metrics, test_wer=test_wer,
		clean_wer=clean_wer, noisy_wer=noisy_wer,
		blind=blind, blind_noisy=blind_noisy,
		training=training,
		clean_ref=clean_ref, clean_hfg_ref=clean_hfg,
		noisy_ref_per_gap=noisy_per_gap,
		clean_wer_per_gap=clean_wer_per_gap,
		noisy_wer_per_gap=noisy_wer_per_gap,
		mgr_clean_wer_per_gap=mgr_clean_wer_per_gap,
	)
