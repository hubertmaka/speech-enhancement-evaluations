# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Small helpers shared by ``calculate_metrics.py`` and ``calculate_metrics_blind.py``.

The heavy metric runners (``MetricsRunner`` with its DNSMOS / SQUIM models)
still live in ``calculate_metrics.py`` — they are instantiated lazily inside
``main()`` and are not imported by the blind path.
"""
from __future__ import annotations

import csv
import math
import random
from pathlib import Path


def collect_audio_files(root_dir: Path, extensions: tuple[str, ...]) -> dict[str, Path]:
	files: dict[str, Path] = {}
	for path in root_dir.rglob("*"):
		if not path.is_file():
			continue
		if path.suffix.lower() not in extensions:
			continue
		rel_key = path.relative_to(root_dir).as_posix()
		files[rel_key] = path.resolve()
	return files


def safe_mean(values: list[float]) -> float:
	valid = [v for v in values if not math.isnan(v)]
	if not valid:
		return float("nan")
	return float(sum(valid) / len(valid))


def write_csv(rows: list[dict[str, str]], out_path: Path) -> None:
	out_path.parent.mkdir(parents=True, exist_ok=True)
	if not rows:
		with out_path.open("w", newline="", encoding="utf-8") as f:
			f.write("\n")
		return
	fieldnames = list(rows[0].keys())
	with out_path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(rows)


def pick_nmr_file(nmr_dir: Path | None, extensions: tuple[str, ...], seed: int) -> Path | None:
	if nmr_dir is None:
		return None
	if not nmr_dir.exists():
		raise RuntimeError(f"nmr_dir does not exist: {nmr_dir}")
	nmr_files = [p for p in nmr_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions]
	if not nmr_files:
		raise RuntimeError(f"No NMR files found in: {nmr_dir}")
	rnd = random.Random(seed)
	return rnd.choice(sorted(nmr_files))


__all__ = ["collect_audio_files", "safe_mean", "write_csv", "pick_nmr_file"]
