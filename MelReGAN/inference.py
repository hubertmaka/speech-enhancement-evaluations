# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from librosa import resample

from .config import (
	AudioPreprocessorConfig,
	MelReGANInferenceConfig,
	NormalizerConfig,
	default_audio_config,
	default_inference_config,
	default_normalizer_config,
)
from .data import (
	AudioToDBScaler,
	DataPipeline,
	DBToLogScaler,
	MelSpectrogramProcessor,
	MinMaxFixedNormalizer,
	TrimAdjuster,
)
from .model import MelReGANGenerator


def _apply_torchaudio_shim() -> None:
	# speechbrain's HIFIGAN loader calls torchaudio.list_audio_backends(), which
	# was removed in newer torchaudio releases. Fall back to the private helper.
	try:
		import torchaudio
	except ImportError:
		return
	if hasattr(torchaudio, "list_audio_backends"):
		return
	try:
		from torchaudio._backend.utils import list_audio_backends as _lab
		torchaudio.list_audio_backends = _lab
	except Exception:
		torchaudio.list_audio_backends = lambda: ["soundfile"]


def create_filepaths(root_dir: str, subset: str, extension: str = ".wav") -> dict[str, list[str]]:
	subset_path = os.path.join(root_dir, subset)
	noisy_dir = os.path.join(subset_path, "noisy")
	clean_dir = os.path.join(subset_path, "clean")

	noisy_files: list[str] = []
	clean_files: list[str] = []

	for base, _, files in os.walk(noisy_dir):
		for name in files:
			if name.endswith(extension):
				noisy_files.append(os.path.join(base, name))

	if os.path.isdir(clean_dir):
		for base, _, files in os.walk(clean_dir):
			for name in files:
				if name.endswith(extension):
					clean_files.append(os.path.join(base, name))

	return {"noisy": sorted(noisy_files), "clean": sorted(clean_files)}


def select_files_by_range(files: list[str], start_idx: int | None, end_idx: int | None) -> list[str]:
	n = len(files)
	start = 0 if start_idx is None else start_idx
	end = n if end_idx is None else end_idx
	if start < 0 or end < 0:
		raise ValueError("start_idx/end_idx must be >= 0")
	if start > end:
		raise ValueError("start_idx cannot be greater than end_idx")
	return files[min(start, n): min(end, n)]


def prepare_audio(audio: np.ndarray) -> np.ndarray:
	if audio.ndim == 1:
		return audio
	if audio.ndim == 2:
		return audio.mean(axis=1)
	raise ValueError(f"Unsupported audio shape: {audio.shape}")


def apply_time_holes(
	audio: np.ndarray,
	sr: int,
	interval_ms: float,
	hole_ms: float,
	seed: int,
) -> np.ndarray:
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
		out[start + offset: start + offset + cut_len] = 0.0
	return out


def segment_audio_with_overlap(
	audio: np.ndarray,
	segment_samples: int,
	overlap_samples: int,
) -> tuple[torch.Tensor, int, int, list[int], int]:
	original_len = int(audio.shape[0])
	if segment_samples <= 0:
		raise ValueError("segment_samples must be > 0")
	if overlap_samples < 0:
		raise ValueError("overlap_samples must be >= 0")
	if overlap_samples >= segment_samples:
		raise ValueError("overlap_samples must be < segment_samples")

	hop_samples = segment_samples - overlap_samples

	if original_len == 0:
		silence = torch.zeros(1, segment_samples, dtype=torch.float32)
		return silence, 0, segment_samples, [0], hop_samples

	if original_len <= segment_samples:
		pad_amount = segment_samples - original_len
		if pad_amount > 0:
			audio = np.pad(audio, (0, pad_amount), mode="constant")
		segments = torch.from_numpy(audio.astype(np.float32, copy=False)).view(1, segment_samples)
		return segments, original_len, pad_amount, [0], hop_samples

	num_segments = int(math.ceil((original_len - segment_samples) / hop_samples)) + 1
	padded_len = (num_segments - 1) * hop_samples + segment_samples
	pad_amount = padded_len - original_len
	if pad_amount > 0:
		audio = np.pad(audio, (0, pad_amount), mode="constant")

	starts = [i * hop_samples for i in range(num_segments)]
	segments_np = np.stack([audio[s: s + segment_samples] for s in starts], axis=0)
	segments = torch.from_numpy(segments_np.astype(np.float32, copy=False))
	return segments, original_len, pad_amount, starts, hop_samples


def build_crossfade_window(segment_frames: int, overlap_frames: int, device: torch.device) -> torch.Tensor:
	# Equal-power (sin/cos) ramp so summed overlap-add stays flat in power; the
	# alternative (linear ramp) causes an audible dip at every segment boundary.
	if overlap_frames <= 0:
		return torch.ones(1, 1, segment_frames, device=device)
	overlap_frames = min(overlap_frames, max(0, segment_frames // 2))
	if overlap_frames <= 0:
		return torch.ones(1, 1, segment_frames, device=device)
	window = torch.ones(segment_frames, device=device)
	idx = torch.arange(1, overlap_frames + 1, device=device, dtype=torch.float32)
	ramp = torch.sin(0.5 * math.pi * idx / (overlap_frames + 1))
	window[:overlap_frames] = ramp
	window[-overlap_frames:] = torch.flip(ramp, dims=[0])
	return window.view(1, 1, segment_frames)


def extract_generator_state_dict(ckpt: dict) -> dict[str, torch.Tensor]:
	if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
		state_dict = ckpt["state_dict"]
		generator_sd = {k[len("generator."):]: v for k, v in state_dict.items() if k.startswith("generator.")}
		if generator_sd:
			return generator_sd

	if "generator" in ckpt and isinstance(ckpt["generator"], dict):
		return ckpt["generator"]

	# Fallback: checkpoint stored raw generator tensors at the top level.
	prefixes = ("conv_in", "down", "bottleneck", "att", "dec", "final")
	direct = {
		k: v for k, v in ckpt.items()
		if isinstance(v, torch.Tensor) and any(k.startswith(p) for p in prefixes)
	}
	if direct:
		return direct
	raise RuntimeError("Could not find MelReGAN generator weights in checkpoint.")


def _load_ckpt_payload(path: Path, device: torch.device) -> dict:
	try:
		return torch.load(str(path), map_location=device, weights_only=True)
	except Exception:
		# Legacy Lightning checkpoints pickle dataclasses; safe load can't
		# handle them, so fall back to the unrestricted loader.
		return torch.load(str(path), map_location=device, weights_only=False)


def _resolve_state_dict(payload) -> dict[str, torch.Tensor]:
	if isinstance(payload, dict) and payload and all(isinstance(v, torch.Tensor) for v in payload.values()):
		return payload
	return extract_generator_state_dict(payload)


def load_generator(ckpt_path: str | Path, g_filters: int, device: torch.device) -> MelReGANGenerator:
	generator = MelReGANGenerator(start_filters=g_filters).to(device)
	path = Path(ckpt_path).resolve()
	payload = _load_ckpt_payload(path, device)
	sd = _resolve_state_dict(payload)
	try:
		generator.load_state_dict(sd, strict=True)
	except RuntimeError:
		missing, unexpected = generator.load_state_dict(sd, strict=False)
		print(f"Warning: non-strict checkpoint load. Missing={len(missing)}, Unexpected={len(unexpected)}")
	generator.eval()
	return generator


def load_hifigan(source: str, savedir: str, device: str):
	_apply_torchaudio_shim()
	try:
		from speechbrain.inference.vocoders import HIFIGAN
	except ImportError as exc:
		raise RuntimeError("SpeechBrain is not installed. Install with: pip install speechbrain") from exc
	return HIFIGAN.from_hparams(source=source, savedir=savedir, run_opts={"device": device})


def build_pipeline(
	audio_cfg: AudioPreprocessorConfig,
	norm_cfg: NormalizerConfig,
	device: torch.device,
) -> tuple[DataPipeline, DBToLogScaler]:
	pipeline = DataPipeline(
		preprocessor=MelSpectrogramProcessor(audio_cfg),
		scale_converter=AudioToDBScaler(audio_cfg),
		scaler=MinMaxFixedNormalizer(norm_cfg),
		adjuster=TrimAdjuster(audio_cfg),
	).to(device)
	db_to_log = DBToLogScaler(audio_cfg).to(device)
	return pipeline, db_to_log


@dataclass
class EnhanceResult:
	enhanced: np.ndarray
	sample_rate: int
	eval_time_seconds: float
	input_sample_rate: int
	input_num_samples: int
	output_num_samples: int
	segment_count: int
	pad_samples: int
	segment_samples: int
	overlap_samples: int
	hop_samples: int


def enhance_file(
	noisy_path: str | Path,
	generator: MelReGANGenerator,
	pipeline: DataPipeline,
	db_to_log: DBToLogScaler,
	hifi_gan,
	*,
	audio_cfg: AudioPreprocessorConfig,
	infer_cfg: MelReGANInferenceConfig,
	overlap_sec: float,
	device: torch.device,
	segment_batch_size: int = 16,
	time_hole_ms: float = 0.0,
	hole_interval_ms: float = 1000.0,
	hole_seed: int = 1337,
) -> EnhanceResult:
	audio, sr = sf.read(str(noisy_path), dtype="float32")
	audio = prepare_audio(audio)
	input_num_samples = int(audio.shape[0])

	if sr != audio_cfg.sample_rate:
		audio = resample(audio, orig_sr=sr, target_sr=audio_cfg.sample_rate)

	if time_hole_ms > 0.0:
		audio = apply_time_holes(audio, audio_cfg.sample_rate, hole_interval_ms, time_hole_ms, hole_seed)

	segment_samples = int(infer_cfg.segment_sec * audio_cfg.sample_rate)
	if segment_samples <= 0:
		raise RuntimeError("Invalid segment length. segment_sec must be > 0.")
	overlap_samples = int(overlap_sec * audio_cfg.sample_rate)
	overlap_samples = max(0, min(overlap_samples, segment_samples - audio_cfg.hop_length))
	# Snap overlap to STFT frame step so segment-to-frame math stays exact.
	overlap_samples = (overlap_samples // audio_cfg.hop_length) * audio_cfg.hop_length

	segments, original_len_resampled, pad_amount, segment_starts, hop_samples = segment_audio_with_overlap(
		audio, segment_samples, overlap_samples,
	)

	start = time.perf_counter()
	with torch.no_grad():
		segment_frames = int(audio_cfg.max_spec_shapes[1])
		total_frames = (segment_starts[-1] // audio_cfg.hop_length) + segment_frames
		mel_linear_accum = torch.zeros(1, audio_cfg.n_mels, total_frames, device=device)
		weight_accum = torch.zeros(1, 1, total_frames, device=device)

		# center=False in MelSpectrogram means sample-domain overlap does NOT map
		# linearly to frame overlap — derive it from the actual frame hop instead.
		hop_frames = hop_samples // audio_cfg.hop_length
		overlap_frames = max(0, segment_frames - hop_frames)
		segment_window = build_crossfade_window(segment_frames, overlap_frames, device)

		for i in range(0, segments.size(0), segment_batch_size):
			batch = segments[i: i + segment_batch_size].to(device)
			batch_starts = segment_starts[i: i + segment_batch_size]

			noisy_spec_norm = pipeline.forward_single(batch)
			enhanced_spec_norm = generator(noisy_spec_norm)
			enhanced_spec_db = pipeline.scaler.denormalize(enhanced_spec_norm)
			enhanced_hifi_linear = db_to_log.db_to_linear(enhanced_spec_db).squeeze(1)

			for local_idx, start_sample in enumerate(batch_starts):
				frame_start = start_sample // audio_cfg.hop_length
				frame_end = frame_start + enhanced_hifi_linear.shape[-1]
				mel_seg = enhanced_hifi_linear[local_idx: local_idx + 1]
				mel_linear_accum[:, :, frame_start:frame_end] += mel_seg * segment_window
				weight_accum[:, :, frame_start:frame_end] += segment_window

		full_hifi_linear = mel_linear_accum / torch.clamp(weight_accum, min=1e-8)
		full_hifi_mel = db_to_log.linear_to_log(full_hifi_linear)
		enhanced_tensor = hifi_gan.decode_batch(full_hifi_mel)
	eval_time_seconds = time.perf_counter() - start

	enhanced = enhanced_tensor.squeeze().detach().cpu().numpy()
	if enhanced.ndim > 1:
		enhanced = enhanced.reshape(-1)
	enhanced = enhanced[:original_len_resampled]
	enhanced = np.clip(enhanced, -1.0, 1.0)

	return EnhanceResult(
		enhanced=enhanced,
		sample_rate=audio_cfg.sample_rate,
		eval_time_seconds=eval_time_seconds,
		input_sample_rate=sr,
		input_num_samples=input_num_samples,
		output_num_samples=int(enhanced.shape[0]),
		segment_count=int(segments.size(0)),
		pad_samples=pad_amount,
		segment_samples=segment_samples,
		overlap_samples=overlap_samples,
		hop_samples=hop_samples,
	)


__all__ = [
	"apply_time_holes",
	"build_crossfade_window",
	"build_pipeline",
	"create_filepaths",
	"default_audio_config",
	"default_inference_config",
	"default_normalizer_config",
	"enhance_file",
	"extract_generator_state_dict",
	"load_generator",
	"load_hifigan",
	"prepare_audio",
	"segment_audio_with_overlap",
	"select_files_by_range",
	"EnhanceResult",
]
