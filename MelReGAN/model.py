# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionGate(nn.Module):
	def __init__(self, F_g: int, F_l: int, F_int: int) -> None:
		super().__init__()
		self.W_g = nn.Sequential(
			nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
			nn.InstanceNorm2d(F_int, affine=True),
		)
		self.W_x = nn.Sequential(
			nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
			nn.InstanceNorm2d(F_int, affine=True),
		)
		self.psi = nn.Sequential(
			nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
			nn.InstanceNorm2d(1, affine=True),
			nn.Sigmoid(),
		)
		self.relu = nn.ReLU(inplace=True)

	def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
		psi = self.relu(self.W_g(g) + self.W_x(x))
		return x * self.psi(psi)


class BigGANResBlock(nn.Module):
	def __init__(
		self,
		in_channels: int,
		out_channels: int,
		resample: str | None = None,
		dilation: int = 1,
	) -> None:
		super().__init__()
		self.resample = resample

		self.norm1 = nn.InstanceNorm2d(in_channels, affine=True)
		self.act1 = nn.SiLU(inplace=True)
		self.pad1 = nn.ReflectionPad2d(dilation)
		self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=0, dilation=dilation, bias=False)

		self.norm2 = nn.InstanceNorm2d(out_channels, affine=True)
		self.act2 = nn.SiLU(inplace=True)
		self.pad2 = nn.ReflectionPad2d(dilation)
		self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=0, dilation=dilation, bias=False)

		if in_channels != out_channels or resample is not None:
			self.skip_conv: nn.Module = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
		else:
			self.skip_conv = nn.Identity()

	def _apply_resample(self, x: torch.Tensor) -> torch.Tensor:
		if self.resample == "up":
			return F.interpolate(x, scale_factor=2.0, mode="nearest")
		if self.resample == "down":
			return F.avg_pool2d(x, kernel_size=2, stride=2)
		return x

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		h = self.norm1(x)
		h = self.act1(h)
		h = self._apply_resample(h)
		h = self.pad1(h)
		h = self.conv1(h)

		h = self.norm2(h)
		h = self.act2(h)
		h = self.pad2(h)
		h = self.conv2(h)

		s = self._apply_resample(x)
		s = self.skip_conv(s)
		return (h + s) / math.sqrt(2.0)


class MelReGANGenerator(nn.Module):
	def __init__(self, start_filters: int = 128) -> None:
		super().__init__()
		nf = start_filters

		self.conv_in = nn.Conv2d(1, nf, kernel_size=3, padding=1)

		self.down1 = BigGANResBlock(nf, nf, "down")
		self.down2 = BigGANResBlock(nf, nf * 2, "down")
		self.down3 = BigGANResBlock(nf * 2, nf * 2, "down")
		self.down4 = BigGANResBlock(nf * 2, nf * 2, "down")

		self.bottleneck = nn.Sequential(
			BigGANResBlock(nf * 2, nf * 2, dilation=2),
			BigGANResBlock(nf * 2, nf * 2, dilation=4),
		)

		self.att4 = AttentionGate(F_g=nf * 2, F_l=nf * 2, F_int=nf)
		self.dec4 = BigGANResBlock(nf * 4, nf * 2)

		self.att3 = AttentionGate(F_g=nf * 2, F_l=nf * 2, F_int=nf)
		self.dec3 = BigGANResBlock(nf * 4, nf * 2)

		self.att2 = AttentionGate(F_g=nf * 2, F_l=nf, F_int=nf)
		self.dec2 = BigGANResBlock(nf * 3, nf)

		self.att1 = AttentionGate(F_g=nf, F_l=nf, F_int=nf // 2)
		self.dec1 = BigGANResBlock(nf * 2, nf)

		self.final = nn.Sequential(
			nn.InstanceNorm2d(nf, affine=True),
			nn.SiLU(inplace=True),
			nn.Conv2d(nf, 1, kernel_size=3, padding=1),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = self.conv_in(x)

		skip1 = x
		x = self.down1(x)

		skip2 = x
		x = self.down2(x)

		skip3 = x
		x = self.down3(x)

		skip4 = x
		x = self.down4(x)
		x = self.bottleneck(x)

		x = F.interpolate(x, scale_factor=2.0, mode="nearest")
		x = self.dec4(torch.cat([x, self.att4(g=x, x=skip4)], dim=1))

		x = F.interpolate(x, scale_factor=2.0, mode="nearest")
		x = self.dec3(torch.cat([x, self.att3(g=x, x=skip3)], dim=1))

		x = F.interpolate(x, scale_factor=2.0, mode="nearest")
		x = self.dec2(torch.cat([x, self.att2(g=x, x=skip2)], dim=1))

		x = F.interpolate(x, scale_factor=2.0, mode="nearest")
		x = self.dec1(torch.cat([x, self.att1(g=x, x=skip1)], dim=1))

		return self.final(x)
