# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Przepuść każdy plik wav z `--input_dir` przez kaskadę Mel→HiFi-GAN
i zapisz wynik w `--output_dir`, zachowując strukturę katalogów.

Służy do wygenerowania referencyjnego sygnału ``clean → HiFi-GAN`` (oraz
ewentualnie ``noisy → HiFi-GAN``), używanego później przez
``calculate_metrics.py`` przy obliczaniu metryk intruzyjnych (PESQ/STOI/...) z
sufiksem ``_vs_hfg``.

Wykorzystuje te same komponenty preprocesingu mel-spectrogramu i ten sam
vocoder, co ``evaluate_hifigan.py`` (SpeechBrain HiFi-GAN, 16 kHz).
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from librosa import resample as librosa_resample
from tqdm import tqdm

# Re-używamy istniejących funkcji i klasy z evaluate_hifigan.py – brak duplikacji.
from evaluate_hifigan import (  # type: ignore[import-not-found]
	AudioPreprocessorConfig,
	HiFiGANMelProcessor,
	build_crossfade_window,
	load_hifigan,
	prepare_audio,
	segment_audio_with_overlap,
)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description=(
			"Voicoder pass-through: czyta wszystkie pliki audio z input_dir, "
			"zamienia je na mel-spectrogram a następnie rekonstruuje przez HiFi-GAN "
			"i zapisuje równolegle do output_dir."
		)
	)
	parser.add_argument("--input_dir", type=str, required=True, help="Katalog wejściowy (np. test/clean).")
	parser.add_argument("--output_dir", type=str, required=True, help="Katalog wyjściowy.")
	parser.add_argument(
		"--extensions",
		type=str,
		default=".wav,.flac",
		help="Rozdzielane przecinkami rozszerzenia plików audio do przetworzenia.",
	)
	parser.add_argument("--device", type=str, default="cpu", help='Urządzenie: "cpu", "cuda", "cuda:0", "mps".')
	parser.add_argument("--segment_batch_size", type=int, default=16)
	parser.add_argument("--segment_sec", type=float, default=2.096)
	parser.add_argument("--overlap_sec", type=float, default=0.128)
	parser.add_argument(
		"--hifigan_source",
		type=str,
		default="speechbrain/tts-hifigan-libritts-16kHz",
		help="Źródło modelu HiFi-GAN (SpeechBrain).",
	)
	parser.add_argument(
		"--hifigan_savedir",
		type=str,
		default="pretrained_models/speechbrain-hifigan-16k",
		help="Katalog cache z wagami HiFi-GAN.",
	)
	parser.add_argument(
		"--start_idx", type=int, default=None, help="Indeks startowy (inclusive) w posortowanej liście plików."
	)
	parser.add_argument(
		"--end_idx", type=int, default=None, help="Indeks końcowy (exclusive) w posortowanej liście plików."
	)
	parser.add_argument(
		"--skip_existing",
		action="store_true",
		help="Pomijaj pliki, dla których plik wyjściowy już istnieje.",
	)
	return parser.parse_args()


def collect_audio_files(root: Path, extensions: tuple[str, ...]) -> list[Path]:
	files: list[Path] = []
	for path in root.rglob("*"):
		if path.is_file() and path.suffix.lower() in extensions:
			files.append(path)
	return sorted(files)


def vocode_one(
	audio: np.ndarray,
	sr_in: int,
	cfg: AudioPreprocessorConfig,
	mel_processor: HiFiGANMelProcessor,
	hifi_gan,
	device: torch.device,
	segment_samples: int,
	overlap_samples: int,
	segment_batch_size: int,
) -> tuple[np.ndarray, int, int]:
	audio = prepare_audio(audio)
	input_num_samples = int(audio.shape[0])
	if sr_in != cfg.sample_rate:
		audio = librosa_resample(audio, orig_sr=sr_in, target_sr=cfg.sample_rate)

	segments, original_len_resampled, _pad, segment_starts, _hop = segment_audio_with_overlap(
		audio, segment_samples, overlap_samples,
	)

	with torch.no_grad():
		segment_frames = int(1 + (segment_samples - cfg.n_fft) // cfg.hop_length)
		total_frames = (segment_starts[-1] // cfg.hop_length) + segment_frames
		mel_accum = torch.zeros(1, cfg.n_mels, total_frames, device=device)
		weight_accum = torch.zeros(1, 1, total_frames, device=device)
		overlap_frames = overlap_samples // cfg.hop_length
		segment_window = build_crossfade_window(segment_frames, overlap_frames, device)

		for seg_i in range(0, segments.size(0), segment_batch_size):
			batch = segments[seg_i : seg_i + segment_batch_size].to(device)
			batch_starts = segment_starts[seg_i : seg_i + segment_batch_size]

			mel_log_batch = mel_processor(batch)
			mel_linear_batch = torch.exp(mel_log_batch)

			for local_idx, start_sample in enumerate(batch_starts):
				frame_start = start_sample // cfg.hop_length
				frame_end = frame_start + mel_linear_batch.shape[-1]
				mel_seg = mel_linear_batch[local_idx : local_idx + 1]
				mel_accum[:, :, frame_start:frame_end] += mel_seg * segment_window
				weight_accum[:, :, frame_start:frame_end] += segment_window

		full_mel_linear = mel_accum / torch.clamp(weight_accum, min=1e-8)
		full_mel_log = torch.log(torch.clamp(full_mel_linear, min=1e-5))
		out_tensor = hifi_gan.decode_batch(full_mel_log)

	enhanced = out_tensor.squeeze().detach().cpu().numpy()
	if enhanced.ndim > 1:
		enhanced = enhanced.reshape(-1)
	enhanced = enhanced[:original_len_resampled]
	enhanced = np.clip(enhanced, -1.0, 1.0)
	return enhanced, cfg.sample_rate, input_num_samples


def main() -> None:
	args = parse_args()
	extensions = tuple(ext.strip().lower() for ext in args.extensions.split(",") if ext.strip())

	if args.device.startswith("cuda") and not torch.cuda.is_available():
		print("[warn] CUDA niedostępne – przełączam na CPU.")
		args.device = "cpu"
	device = torch.device(args.device)

	input_dir = Path(args.input_dir).resolve()
	output_dir = Path(args.output_dir).resolve()
	if not input_dir.exists():
		raise RuntimeError(f"input_dir nie istnieje: {input_dir}")
	output_dir.mkdir(parents=True, exist_ok=True)

	cfg = AudioPreprocessorConfig()
	segment_samples = int(args.segment_sec * cfg.sample_rate)
	overlap_samples = int(args.overlap_sec * cfg.sample_rate)
	overlap_samples = max(0, min(overlap_samples, segment_samples - cfg.hop_length))
	overlap_samples = (overlap_samples // cfg.hop_length) * cfg.hop_length

	files = collect_audio_files(input_dir, extensions)
	if args.start_idx is not None or args.end_idx is not None:
		start = args.start_idx or 0
		end = args.end_idx if args.end_idx is not None else len(files)
		files = files[max(0, start) : min(len(files), end)]
	print(f"[info] Wejściowy katalog: {input_dir}")
	print(f"[info] Wyjściowy katalog: {output_dir}")
	print(f"[info] Plików do przetworzenia: {len(files)}")
	if not files:
		raise RuntimeError("Brak plików do przetworzenia.")

	mel_processor = HiFiGANMelProcessor(cfg).to(device)
	hifi_gan = load_hifigan(source=args.hifigan_source, savedir=args.hifigan_savedir, device=args.device)

	t0 = time.perf_counter()
	skipped = 0
	for file_path in tqdm(files, desc="HiFi-GAN vocoder pass"):
		rel = file_path.relative_to(input_dir)
		out_path = output_dir / rel
		out_path.parent.mkdir(parents=True, exist_ok=True)
		if args.skip_existing and out_path.exists():
			skipped += 1
			continue
		audio, sr = sf.read(str(file_path), dtype="float32")
		try:
			vocoded, out_sr, _ = vocode_one(
				audio, int(sr), cfg, mel_processor, hifi_gan, device,
				segment_samples, overlap_samples, args.segment_batch_size,
			)
		except Exception as exc:
			print(f"[error] {rel}: {exc}")
			continue
		sf.write(str(out_path), vocoded, out_sr)
	dt = time.perf_counter() - t0
	print(f"[info] Gotowe. Przetworzono {len(files) - skipped} plików, pominięto {skipped}, czas: {dt:.1f}s")


if __name__ == "__main__":
	main()
