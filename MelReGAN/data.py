# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
from __future__ import annotations

import torch
import torch.nn as nn
import torchaudio.transforms as T

from .config import AudioPreprocessorConfig, NormalizerConfig


class MelSpectrogramProcessor(nn.Module):
	def __init__(self, config: AudioPreprocessorConfig) -> None:
		super().__init__()
		self.c = config
		self.mel_spectrogram = T.MelSpectrogram(
			sample_rate=config.sample_rate,
			n_fft=config.n_fft,
			win_length=config.window_length,
			hop_length=config.hop_length,
			n_mels=config.n_mels,
			f_min=0,
			f_max=config.sample_rate // 2,
			power=1.0 if config.spec_type == "amplitude" else 2.0,
			mel_scale=config.mel_scale,
			norm=config.mel_scale,
			center=False,
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.mel_spectrogram(x).unsqueeze(1)


class AudioToDBScaler(nn.Module):
	def __init__(self, config: AudioPreprocessorConfig) -> None:
		super().__init__()
		stype = "magnitude" if config.spec_type == "amplitude" else "power"
		self.amplitude_to_db = T.AmplitudeToDB(top_db=config.top_db, stype=stype)

	def forward(self, spec: torch.Tensor) -> torch.Tensor:
		return self.amplitude_to_db(spec)


class MinMaxFixedNormalizer(nn.Module):
	def __init__(self, config: NormalizerConfig) -> None:
		super().__init__()
		self.min_db = config.min_db
		self.max_db = config.max_db
		self.db_range = config.max_db - config.min_db
		self.scale_type = config.scale_type

	def forward(self, spec_db: torch.Tensor) -> torch.Tensor:
		spec_db = torch.clamp(spec_db, min=self.min_db, max=self.max_db)
		spec_norm = (spec_db - self.min_db) / (self.db_range + 1e-12)
		if self.scale_type == "0_1":
			return spec_norm
		return spec_norm * 2.0 - 1.0

	def denormalize(self, spec_norm: torch.Tensor) -> torch.Tensor:
		if self.scale_type == "0_1":
			spec_0_1 = spec_norm
		else:
			spec_0_1 = (spec_norm + 1.0) / 2.0
		return spec_0_1 * self.db_range + self.min_db


class TrimAdjuster(nn.Module):
	def __init__(self, config: AudioPreprocessorConfig) -> None:
		super().__init__()
		self.target_shape = config.max_spec_shapes

	def forward(self, spec: torch.Tensor) -> torch.Tensor:
		return spec[:, :, : self.target_shape[0], : self.target_shape[1]]


class DataPipeline(nn.Module):
	def __init__(
		self,
		preprocessor: MelSpectrogramProcessor,
		scale_converter: AudioToDBScaler,
		scaler: MinMaxFixedNormalizer,
		adjuster: TrimAdjuster,
	) -> None:
		super().__init__()
		self.preprocessor = preprocessor
		self.scale_converter = scale_converter
		self.scaler = scaler
		self.adjuster = adjuster

	def forward_single(self, x: torch.Tensor) -> torch.Tensor:
		x = self.preprocessor(x)
		x = self.scale_converter(x)
		x = self.scaler(x)
		x = self.adjuster(x)
		return x


class DBToLogScaler(nn.Module):
	def __init__(self, config: AudioPreprocessorConfig) -> None:
		super().__init__()
		self.factor = 20.0 if config.spec_type == "amplitude" else 10.0

	def db_to_linear(self, spec_db: torch.Tensor) -> torch.Tensor:
		return torch.pow(10.0, spec_db / self.factor)

	def linear_to_log(self, spec_linear: torch.Tensor) -> torch.Tensor:
		return torch.log(torch.clamp(spec_linear, min=1e-5))

	def forward(self, spec_db: torch.Tensor) -> torch.Tensor:
		return self.linear_to_log(self.db_to_linear(spec_db))
