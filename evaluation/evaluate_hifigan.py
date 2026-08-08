# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from librosa import resample
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _hifigan_common import (
	AudioPreprocessorConfig,
	HiFiGANMelProcessor,
	apply_time_holes,
	build_crossfade_window,
	create_filepaths,
	load_hifigan,
	prepare_audio,
	segment_audio_with_overlap,
	select_files_by_range,
)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Run HiFiGAN-only enhancement baseline and save metadata")
	parser.add_argument("--root_dir", type=str, default=".", help="Root directory with subset folders")
	parser.add_argument("--subset", type=str, default="test", help="Subset name, e.g. test")
	parser.add_argument("--enhanced_dir", type=str, required=True, help="Output directory for enhanced wav files")
	parser.add_argument("--extension", type=str, default=".wav", help="File extension to process")
	parser.add_argument("--start_idx", type=int, default=None, help="Start index (inclusive) in sorted noisy file list")
	parser.add_argument("--end_idx", type=int, default=None, help="End index (exclusive) in sorted noisy file list")
	parser.add_argument("--device", type=str, default="cpu", help="Device used for inference")
	parser.add_argument("--segment_batch_size", type=int, default=16, help="Number of segments processed per decode batch")
	parser.add_argument("--segment_sec", type=float, default=2.096, help="Segment length in seconds")
	parser.add_argument(
		"--overlap_sec",
		type=float,
		default=0.128,
		help="Overlap between neighboring segments in seconds for smooth crossfades",
	)
	parser.add_argument("--enable_time_holes", action="store_true", help="Enable random time-hole cutting before model input")
	parser.add_argument("--hole_interval_ms", type=float, default=1000.0, help="Max one hole per this interval (milliseconds)")
	parser.add_argument("--hole_length_ms", type=float, default=100.0, help="Length of each removed hole (milliseconds)")
	parser.add_argument("--hole_seed", type=int, default=1337, help="Random seed for time-hole placement")
	parser.add_argument(
		"--hifigan_source",
		type=str,
		default="speechbrain/tts-hifigan-libritts-16kHz",
		help="SpeechBrain HiFiGAN source identifier",
	)
	parser.add_argument(
		"--hifigan_savedir",
		type=str,
		default="pretrained_models/speechbrain-hifigan-16k",
		help="Directory where HiFiGAN weights are cached",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()

	if args.device.startswith("cuda") and not torch.cuda.is_available():
		print("CUDA not available, switching to CPU.")
		args.device = "cpu"

	device = torch.device(args.device)
	audio_cfg = AudioPreprocessorConfig()

	segment_samples = int(args.segment_sec * audio_cfg.sample_rate)
	if segment_samples <= 0:
		raise RuntimeError("Invalid segment length. segment_sec must be > 0.")
	overlap_samples = int(args.overlap_sec * audio_cfg.sample_rate)
	overlap_samples = max(0, min(overlap_samples, segment_samples - audio_cfg.hop_length))
	overlap_samples = (overlap_samples // audio_cfg.hop_length) * audio_cfg.hop_length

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

	mel_processor = HiFiGANMelProcessor(audio_cfg).to(device)
	hifi_gan = load_hifigan(source=args.hifigan_source, savedir=args.hifigan_savedir, device=args.device)

	rows: list[dict[str, str]] = []

	for file_idx, noisy_file in enumerate(tqdm(selected_noisy_files, desc="HiFiGAN baseline")):
		noisy_path = Path(noisy_file).resolve()
		rel_path = noisy_path.relative_to(noisy_root)
		out_path = enhanced_root / rel_path
		out_path.parent.mkdir(parents=True, exist_ok=True)

		audio, sr = sf.read(str(noisy_path), dtype="float32")
		audio = prepare_audio(audio)
		input_num_samples = int(audio.shape[0])

		if sr != audio_cfg.sample_rate:
			audio = resample(audio, orig_sr=sr, target_sr=audio_cfg.sample_rate)

		if args.enable_time_holes:
			audio = apply_time_holes(
				audio,
				audio_cfg.sample_rate,
				args.hole_interval_ms,
				args.hole_length_ms,
				args.hole_seed + file_idx,
			)

		segments, original_len_resampled, pad_amount, segment_starts, hop_samples = segment_audio_with_overlap(
			audio,
			segment_samples,
			overlap_samples,
		)

		start = time.perf_counter()
		with torch.no_grad():
			segment_frames = int(1 + (segment_samples - audio_cfg.n_fft) // audio_cfg.hop_length)
			total_frames = (segment_starts[-1] // audio_cfg.hop_length) + segment_frames
			mel_accum = torch.zeros(1, audio_cfg.n_mels, total_frames, device=device)
			weight_accum = torch.zeros(1, 1, total_frames, device=device)

			overlap_frames = overlap_samples // audio_cfg.hop_length
			segment_window = build_crossfade_window(segment_frames, overlap_frames, device)

			for seg_i in range(0, segments.size(0), args.segment_batch_size):
				batch = segments[seg_i : seg_i + args.segment_batch_size].to(device)
				batch_starts = segment_starts[seg_i : seg_i + args.segment_batch_size]

				mel_log_batch = mel_processor(batch)
				mel_linear_batch = torch.exp(mel_log_batch)

				for local_idx, start_sample in enumerate(batch_starts):
					frame_start = start_sample // audio_cfg.hop_length
					frame_end = frame_start + mel_linear_batch.shape[-1]
					mel_seg = mel_linear_batch[local_idx : local_idx + 1]
					mel_accum[:, :, frame_start:frame_end] += mel_seg * segment_window
					weight_accum[:, :, frame_start:frame_end] += segment_window

			full_mel_linear = mel_accum / torch.clamp(weight_accum, min=1e-8)
			full_mel_log = torch.log(torch.clamp(full_mel_linear, min=1e-5))
			enhanced_tensor = hifi_gan.decode_batch(full_mel_log)
		eval_time_seconds = time.perf_counter() - start

		enhanced = enhanced_tensor.squeeze().detach().cpu().numpy()
		if enhanced.ndim > 1:
			enhanced = enhanced.reshape(-1)

		enhanced = enhanced[:original_len_resampled]
		output_num_samples = int(enhanced.shape[0])
		enhanced = np.clip(enhanced, -1.0, 1.0)

		sf.write(str(out_path), enhanced, audio_cfg.sample_rate)

		duration_seconds = float(output_num_samples / audio_cfg.sample_rate) if audio_cfg.sample_rate > 0 else 0.0
		rtf = eval_time_seconds / duration_seconds if duration_seconds > 0 else 0.0

		rows.append(
			{
				"input_noisy": str(noisy_path),
				"output_enhanced": str(out_path),
				"relative_path": str(rel_path),
				"hifigan_source": args.hifigan_source,
				"input_sample_rate_hz": str(sr),
				"output_sample_rate_hz": str(audio_cfg.sample_rate),
				"input_num_samples": str(input_num_samples),
				"output_num_samples": str(output_num_samples),
				"segment_sec": f"{args.segment_sec:.6f}",
				"segment_samples": str(segment_samples),
				"overlap_sec": f"{(overlap_samples / audio_cfg.sample_rate):.6f}",
				"overlap_samples": str(overlap_samples),
				"hop_samples": str(hop_samples),
				"segment_count": str(segments.size(0)),
				"pad_samples": str(pad_amount),
				"time_holes_enabled": str(args.enable_time_holes),
				"hole_interval_ms": f"{args.hole_interval_ms:.3f}",
				"hole_length_ms": f"{args.hole_length_ms:.3f}",
				"evaluation_time_seconds": f"{eval_time_seconds:.6f}",
				"audio_duration_seconds": f"{duration_seconds:.6f}",
				"real_time_factor": f"{rtf:.6f}",
			}
		)

	manifest_path = enhanced_root / "_enhancement_manifest.csv"
	with manifest_path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(
			f,
			fieldnames=[
				"input_noisy",
				"output_enhanced",
				"relative_path",
				"hifigan_source",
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
			],
		)
		writer.writeheader()
		writer.writerows(rows)

	print(f"Saved enhanced files to: {enhanced_root}")
	print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
	main()
