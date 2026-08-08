# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
import argparse
import csv
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def create_filepaths(root_dir: str, subset: str, extension: str = ".wav") -> dict[str, list[str]]:
	subset_path = os.path.join(root_dir, subset)
	noisy_dir = os.path.join(subset_path, "noisy")
	clean_dir = os.path.join(subset_path, "clean")

	noisy_files: list[str] = []
	clean_files: list[str] = []

	for base, _, files in os.walk(noisy_dir):
		for file_name in files:
			if file_name.endswith(extension):
				noisy_files.append(os.path.join(base, file_name))

	if os.path.isdir(clean_dir):
		for base, _, files in os.walk(clean_dir):
			for file_name in files:
				if file_name.endswith(extension):
					clean_files.append(os.path.join(base, file_name))

	return {"noisy": sorted(noisy_files), "clean": sorted(clean_files)}


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Run CDiffuSE inference on test noisy set and collect metadata")
	parser.add_argument("--root_dir", type=str, default=".", help="Root directory containing subset folders")
	parser.add_argument("--subset", type=str, default="test", help="Subset name, e.g. test")
	parser.add_argument("--enhanced_dir", type=str, required=True, help="Output directory for enhanced audio")
	parser.add_argument("--ckpt", type=str, required=True, help="Path to CDiffuSE checkpoint (.pt)")
	parser.add_argument("--cdiffuse_dir", type=str, default="./CDiffuSE", help="Path to CDiffuSE repo")
	parser.add_argument("--extension", type=str, default=".wav", help="Audio extension to process")
	parser.add_argument("--start_idx", type=int, default=None, help="Start index (inclusive) in sorted noisy file list")
	parser.add_argument("--end_idx", type=int, default=None, help="End index (exclusive) in sorted noisy file list")
	parser.add_argument("--device", type=str, default="cpu", help="Inference device for CDiffuSE")
	parser.add_argument("--full", action="store_true", help="Use full sampling instead of fast sampling")
	parser.add_argument("--keep_tmp", action="store_true", help="Keep temporary flattened input/spec directories")
	parser.add_argument("--enable_time_holes", action="store_true", help="Enable random time-hole cutting before model input")
	parser.add_argument("--hole_interval_ms", type=float, default=1000.0, help="Max one hole per this interval (milliseconds)")
	parser.add_argument("--hole_length_ms", type=float, default=100.0, help="Length of each removed hole (milliseconds)")
	parser.add_argument("--hole_seed", type=int, default=1337, help="Random seed for time-hole placement")
	return parser.parse_args()


def run_command(command: list[str], title: str, cwd: Path) -> None:
	print(f"\n[{title}] Running command:")
	print(" ".join(command))
	subprocess.run(command, check=True, cwd=str(cwd))


def sanitize_relpath_for_filename(relative_path: str, extension: str) -> str:
	rel_no_ext = relative_path[: -len(extension)] if relative_path.endswith(extension) else relative_path
	safe_base = re.sub(r"[^A-Za-z0-9_.-]", "_", rel_no_ext.replace(os.sep, "__"))
	short_hash = hashlib.md5(relative_path.encode("utf-8")).hexdigest()[:8]
	return f"{safe_base}_{short_hash}{extension}"


def link_or_copy(src: Path, dst: Path) -> None:
	if dst.exists() or dst.is_symlink():
		dst.unlink()
	try:
		dst.symlink_to(src.resolve())
	except Exception:
		shutil.copy2(src, dst)


def apply_time_holes(audio: np.ndarray, sr: int, interval_ms: float, hole_ms: float, seed: int) -> np.ndarray:
	if audio.size == 0:
		return audio
	interval_samples = max(1, int(sr * interval_ms / 1000.0))
	hole_samples = max(0, int(sr * hole_ms / 1000.0))
	if hole_samples <= 0:
		return audio

	rng = np.random.default_rng(seed)
	out = audio.copy()
	n = out.shape[0]
	for start in range(0, n, interval_samples):
		end = min(start + interval_samples, n)
		segment_len = end - start
		cut_len = min(hole_samples, segment_len)
		if cut_len <= 0:
			continue
		max_off = segment_len - cut_len
		offset = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
		out[start + offset : start + offset + cut_len] = 0.0
	return out


def select_files_by_range(noisy_files: list[str], start_idx: int | None, end_idx: int | None) -> list[str]:
	n = len(noisy_files)
	start = 0 if start_idx is None else start_idx
	end = n if end_idx is None else end_idx

	if start < 0 or end < 0:
		raise ValueError("start_idx/end_idx must be >= 0")
	if start > end:
		raise ValueError("start_idx cannot be greater than end_idx")

	start = min(start, n)
	end = min(end, n)
	return noisy_files[start:end]


def main() -> None:
	args = parse_args()

	root_dir = Path(args.root_dir).resolve()
	noisy_root = root_dir / args.subset / "noisy"
	enhanced_root = Path(args.enhanced_dir).resolve()
	enhanced_root.mkdir(parents=True, exist_ok=True)

	filepaths = create_filepaths(str(root_dir), args.subset, args.extension)
	noisy_files = filepaths["noisy"]
	selected_noisy_files = select_files_by_range(noisy_files, args.start_idx, args.end_idx)
	print(f"Found {len(noisy_files)} noisy files.")
	print(
		f"Selected {len(selected_noisy_files)} files "
		f"(start_idx={args.start_idx if args.start_idx is not None else 0}, "
		f"end_idx={args.end_idx if args.end_idx is not None else len(noisy_files)})."
	)
	if not selected_noisy_files:
		raise RuntimeError("No noisy files found. Check root_dir/subset/extension.")

	tmp_root = enhanced_root / "_cdiffuse_tmp"
	if tmp_root.exists():
		shutil.rmtree(tmp_root, ignore_errors=True)
	noisy_flat_dir = tmp_root / "noisy_flat"
	spec_flat_dir = tmp_root / "spec_flat"
	noisy_flat_dir.mkdir(parents=True, exist_ok=True)
	spec_flat_dir.mkdir(parents=True, exist_ok=True)

	mapping_rows: list[dict[str, str]] = []
	for i, noisy_file in enumerate(selected_noisy_files):
		src = Path(noisy_file).resolve()
		rel_path = str(src.relative_to(noisy_root))
		flat_name = sanitize_relpath_for_filename(rel_path, args.extension)
		flat_path = noisy_flat_dir / flat_name

		if args.enable_time_holes:
			audio, sr = sf.read(str(src), dtype="float32")
			if audio.ndim == 2:
				audio = audio.mean(axis=1)
			holed = apply_time_holes(audio, sr, args.hole_interval_ms, args.hole_length_ms, args.hole_seed + i)
			sf.write(str(flat_path), holed, sr)
		else:
			link_or_copy(src, flat_path)
		mapping_rows.append(
			{
				"input_noisy": str(src),
				"relative_path": rel_path,
				"flat_filename": flat_name,
			}
		)

	cdiffuse_repo = Path(args.cdiffuse_dir).resolve()
	cdiffuse_src = cdiffuse_repo / "src" / "cdiffuse"
	if not cdiffuse_src.exists():
		raise RuntimeError(f"CDiffuSE source path not found: {cdiffuse_src}")

	preprocess_cmd = [
		sys.executable,
		"preprocess.py",
		str(noisy_flat_dir),
		str(spec_flat_dir),
		"--se",
		"--test",
		"--voicebank",
	]
	run_command(preprocess_cmd, "CDiffuSE Preprocess", cdiffuse_src)

	raw_metadata_csv = tmp_root / "_inference_metadata_raw.csv"
	inference_cmd = [
		sys.executable,
		"inference.py",
		str(Path(args.ckpt).resolve()),
		str(spec_flat_dir),
		str(noisy_flat_dir),
		"-o",
		str(enhanced_root),
		"--se",
		"--voicebank",
		"--device",
		args.device,
		"--metadata_csv",
		str(raw_metadata_csv),
	]
	if args.full:
		inference_cmd.append("--full")
	else:
		inference_cmd.append("--fast")
	run_command(inference_cmd, "CDiffuSE Inference", cdiffuse_src)

	raw_output_dir = enhanced_root / spec_flat_dir.name
	if not raw_output_dir.exists():
		raise RuntimeError(f"Expected CDiffuSE output directory not found: {raw_output_dir}")

	metrics_by_filename: dict[str, dict[str, str]] = {}
	if raw_metadata_csv.exists():
		with raw_metadata_csv.open("r", newline="", encoding="utf-8") as f:
			reader = csv.DictReader(f)
			for row in reader:
				metrics_by_filename[row["filename"]] = row

	final_rows: list[dict[str, str]] = []
	for row in mapping_rows:
		flat_name = row["flat_filename"]
		rel_path = row["relative_path"]
		src_output = raw_output_dir / flat_name
		dst_output = enhanced_root / rel_path
		dst_output.parent.mkdir(parents=True, exist_ok=True)

		if not src_output.exists():
			raise RuntimeError(f"Missing enhanced file from CDiffuSE output: {src_output}")

		shutil.move(str(src_output), str(dst_output))

		metrics = metrics_by_filename.get(flat_name, {})
		final_rows.append(
			{
				"input_noisy": row["input_noisy"],
				"output_enhanced": str(dst_output),
				"relative_path": rel_path,
				"flat_filename": flat_name,
				"evaluation_time_seconds": metrics.get("evaluation_time_seconds", ""),
				"audio_duration_seconds": metrics.get("audio_duration_seconds", ""),
				"num_samples": metrics.get("num_samples", ""),
				"sample_rate_hz": metrics.get("sample_rate_hz", ""),
				"real_time_factor": metrics.get("real_time_factor", ""),
			}
		)

	final_manifest = enhanced_root / "_enhancement_manifest.csv"
	with final_manifest.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(
			f,
			fieldnames=[
				"input_noisy",
				"output_enhanced",
				"relative_path",
				"flat_filename",
				"evaluation_time_seconds",
				"audio_duration_seconds",
				"num_samples",
				"sample_rate_hz",
				"real_time_factor",
			],
		)
		writer.writeheader()
		writer.writerows(final_rows)

	if not args.keep_tmp:
		shutil.rmtree(tmp_root, ignore_errors=True)
		if raw_output_dir.exists():
			shutil.rmtree(raw_output_dir, ignore_errors=True)

	print(f"Saved enhanced files to: {enhanced_root}")
	print(f"Saved manifest: {final_manifest}")


if __name__ == "__main__":
	main()
