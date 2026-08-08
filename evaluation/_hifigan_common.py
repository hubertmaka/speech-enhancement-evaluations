# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""HiFi-GAN-specific mel processor + linear crossfade window.

Reuses generic audio helpers (segmentation, time-hole injection, filepath
enumeration, HiFi-GAN loader) from ``MelReGAN.inference`` so behaviour stays
identical across evaluators.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torchaudio.transforms as T

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(_REPO_ROOT))

from MelReGAN.inference import (
	apply_time_holes,
	create_filepaths,
	load_hifigan,
	prepare_audio,
	segment_audio_with_overlap,
	select_files_by_range,
)


@dataclass
class AudioPreprocessorConfig:
	sample_rate: int = 16000
	n_fft: int = 1024
	window_length: int = 1024
	hop_length: int = 256
	n_mels: int = 80
	mel_scale: str = "slaney"
	spec_power: float = 1.0


def build_crossfade_window(segment_frames: int, overlap_frames: int, device: torch.device) -> torch.Tensor:
	"""Linear overlap-add window used by the HiFi-GAN baseline path."""
	if overlap_frames <= 0:
		return torch.ones(1, 1, segment_frames, device=device)
	overlap_frames = min(overlap_frames, max(0, segment_frames // 2 - 1))
	if overlap_frames <= 0:
		return torch.ones(1, 1, segment_frames, device=device)
	window = torch.ones(segment_frames, device=device)
	ramp = torch.linspace(0.0, 1.0, overlap_frames + 2, device=device)[1:-1]
	window[:overlap_frames] = ramp
	window[-overlap_frames:] = torch.flip(ramp, dims=[0])
	return window.view(1, 1, segment_frames)


class HiFiGANMelProcessor(nn.Module):
	def __init__(self, config: AudioPreprocessorConfig) -> None:
		super().__init__()
		self.mel = T.MelSpectrogram(
			sample_rate=config.sample_rate,
			n_fft=config.n_fft,
			win_length=config.window_length,
			hop_length=config.hop_length,
			n_mels=config.n_mels,
			f_min=0,
			f_max=config.sample_rate // 2,
			power=config.spec_power,
			mel_scale=config.mel_scale,
			norm=config.mel_scale,
			center=False,
		)

	def forward(self, audio_batch: torch.Tensor) -> torch.Tensor:
		mel_linear = self.mel(audio_batch)
		# HiFi-GAN in SpeechBrain expects natural-log mel input.
		return torch.log(torch.clamp(mel_linear, min=1e-5))


__all__ = [
	"AudioPreprocessorConfig",
	"HiFiGANMelProcessor",
	"apply_time_holes",
	"build_crossfade_window",
	"create_filepaths",
	"load_hifigan",
	"prepare_audio",
	"segment_audio_with_overlap",
	"select_files_by_range",
]
