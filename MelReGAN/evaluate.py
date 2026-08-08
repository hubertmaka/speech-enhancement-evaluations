# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Run MelReGAN enhancement on a subset of noisy WAVs and dump a manifest."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import soundfile as sf
import torch
from tqdm import tqdm

if __package__ in (None, ""):
	sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from MelReGAN.config import (
	AudioPreprocessorConfig,
	MelReGANInferenceConfig,
	NormalizerConfig,
	default_audio_config,
	default_inference_config,
	default_normalizer_config,
)
from MelReGAN.inference import (
	build_pipeline,
	create_filepaths,
	enhance_file,
	load_generator,
	load_hifigan,
	select_files_by_range,
)

MANIFEST_FIELDS = [
	"input_noisy",
	"output_enhanced",
	"relative_path",
	"checkpoint_path",
	"input_sample_rate_hz",
	"output_sample_rate_hz",
	"input_num_samples",
	"output_num_samples",
	"segment_sec",
	"segment_samples",
	"overlap_sec",
	"overlap_samples",
	"hop_samples",
	"segment_count",
	"pad_samples",
	"time_holes_enabled",
	"hole_interval_ms",
	"hole_length_ms",
	"evaluation_time_seconds",
	"audio_duration_seconds",
	"real_time_factor",
]


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Run MelReGAN enhancement and save metadata")
	p.add_argument("--root_dir", type=str, default=".", help="Root with subset folders (expects <root>/<subset>/noisy/)")
	p.add_argument("--subset", type=str, default="test")
	p.add_argument("--enhanced_dir", type=str, required=True, help="Output directory for enhanced WAVs")
	p.add_argument(
		"--ckpt",
		type=str,
		default="./checkpoints/melregan/generator.pt",
	)
	p.add_argument("--extension", type=str, default=".wav")
	p.add_argument("--start_idx", type=int, default=None)
	p.add_argument("--end_idx", type=int, default=None)
	p.add_argument("--device", type=str, default="cpu")
	p.add_argument("--segment_batch_size", type=int, default=16)
	p.add_argument("--hifigan_source", type=str, default="speechbrain/tts-hifigan-libritts-16kHz")
	p.add_argument(
		"--hifigan_savedir",
		type=str,
		default="pretrained_models/speechbrain-hifigan-16k",
	)
	p.add_argument("--g_filters", type=int, default=128)
	p.add_argument("--segment_sec", type=float, default=2.096)
	p.add_argument("--overlap_sec", type=float, default=0.384)
	p.add_argument("--enable_time_holes", action="store_true")
	p.add_argument("--hole_interval_ms", type=float, default=1000.0)
	p.add_argument("--hole_length_ms", type=float, default=100.0)
	p.add_argument("--hole_seed", type=int, default=1337)
	return p.parse_args()


def main() -> None:
	args = parse_args()

	if args.device.startswith("cuda") and not torch.cuda.is_available():
		print("CUDA not available, switching to CPU.")
		args.device = "cpu"

	audio_cfg = default_audio_config()
	norm_cfg = default_normalizer_config()
	infer_cfg = default_inference_config()
	infer_cfg.segment_sec = args.segment_sec
	infer_cfg.g_filters = args.g_filters
	device = torch.device(args.device)

	root_dir = Path(args.root_dir).resolve()
	noisy_root = root_dir / args.subset / "noisy"
	enhanced_root = Path(args.enhanced_dir).resolve()
	enhanced_root.mkdir(parents=True, exist_ok=True)

	filepaths = create_filepaths(str(root_dir), args.subset, args.extension)
	noisy_files = filepaths["noisy"]
	selected = select_files_by_range(noisy_files, args.start_idx, args.end_idx)
	print(f"Found {len(noisy_files)} noisy files; selected {len(selected)}.")
	if not selected:
		raise RuntimeError("No noisy files found. Check root_dir/subset/extension.")

	generator = load_generator(args.ckpt, infer_cfg.g_filters, device)
	pipeline, db_to_log = build_pipeline(audio_cfg, norm_cfg, device)
	hifi_gan = load_hifigan(source=args.hifigan_source, savedir=args.hifigan_savedir, device=args.device)

	rows: list[dict[str, str]] = []
	for i, noisy_file in enumerate(tqdm(selected, desc="MelReGAN enhancement")):
		noisy_path = Path(noisy_file).resolve()
		rel_path = noisy_path.relative_to(noisy_root)
		out_path = enhanced_root / rel_path
		out_path.parent.mkdir(parents=True, exist_ok=True)

		time_hole_ms = args.hole_length_ms if args.enable_time_holes else 0.0
		result = enhance_file(
			noisy_path,
			generator=generator,
			pipeline=pipeline,
			db_to_log=db_to_log,
			hifi_gan=hifi_gan,
			audio_cfg=audio_cfg,
			infer_cfg=infer_cfg,
			overlap_sec=args.overlap_sec,
			device=device,
			segment_batch_size=args.segment_batch_size,
			time_hole_ms=time_hole_ms,
			hole_interval_ms=args.hole_interval_ms,
			hole_seed=args.hole_seed + i,
		)

		sf.write(str(out_path), result.enhanced, result.sample_rate)

		duration = float(result.output_num_samples / result.sample_rate) if result.sample_rate > 0 else 0.0
		rtf = result.eval_time_seconds / duration if duration > 0 else 0.0

		rows.append({
			"input_noisy": str(noisy_path),
			"output_enhanced": str(out_path),
			"relative_path": str(rel_path),
			"checkpoint_path": str(Path(args.ckpt).resolve()),
			"input_sample_rate_hz": str(result.input_sample_rate),
			"output_sample_rate_hz": str(result.sample_rate),
			"input_num_samples": str(result.input_num_samples),
			"output_num_samples": str(result.output_num_samples),
			"segment_sec": f"{infer_cfg.segment_sec:.6f}",
			"segment_samples": str(result.segment_samples),
			"overlap_sec": f"{(result.overlap_samples / result.sample_rate):.6f}",
			"overlap_samples": str(result.overlap_samples),
			"hop_samples": str(result.hop_samples),
			"segment_count": str(result.segment_count),
			"pad_samples": str(result.pad_samples),
			"time_holes_enabled": str(args.enable_time_holes),
			"hole_interval_ms": f"{args.hole_interval_ms:.3f}",
			"hole_length_ms": f"{args.hole_length_ms:.3f}",
			"evaluation_time_seconds": f"{result.eval_time_seconds:.6f}",
			"audio_duration_seconds": f"{duration:.6f}",
			"real_time_factor": f"{rtf:.6f}",
		})

	manifest_path = enhanced_root / "_enhancement_manifest.csv"
	with manifest_path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
		writer.writeheader()
		writer.writerows(rows)

	print(f"Saved enhanced files to: {enhanced_root}")
	print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
	main()
