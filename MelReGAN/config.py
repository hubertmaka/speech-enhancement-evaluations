# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class AudioPreprocessorConfig:
	sample_rate: int
	n_fft: int
	window_length: int
	hop_length: int
	n_mels: int
	top_db: int
	max_spec_shapes: tuple[int, int]
	spec_type: Literal["amplitude", "power"] = "amplitude"
	mel_scale: Literal["htk", "slaney"] = "slaney"


@dataclass
class NormalizerConfig:
	min_db: float = -80.0
	max_db: float = 0.0
	scale_type: Literal["-1_1", "0_1"] = "-1_1"


@dataclass
class MelReGANInferenceConfig:
	segment_sec: float
	g_filters: int


def default_audio_config() -> AudioPreprocessorConfig:
	return AudioPreprocessorConfig(
		sample_rate=16000,
		n_fft=1024,
		window_length=1024,
		hop_length=256,
		n_mels=80,
		top_db=80,
		spec_type="amplitude",
		mel_scale="slaney",
		max_spec_shapes=(80, 128),
	)


def default_normalizer_config() -> NormalizerConfig:
	return NormalizerConfig(min_db=-80.0, max_db=0.0, scale_type="-1_1")


def default_inference_config() -> MelReGANInferenceConfig:
	return MelReGANInferenceConfig(segment_sec=2.096, g_filters=128)
