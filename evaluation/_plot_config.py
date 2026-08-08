# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Shared constants + tiny helpers used by ``plot_results.py``.

Kept separate because the config block is stable, self-contained and
would otherwise crowd the main figure-generation script. Chart labels
are Polish because the exported PNGs drop directly into the thesis.
"""
from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np


GAP_SIZES_MS: list[int] = [0, 20, 40, 60, 80, 100]
GAP_SIZES_NONZERO_MS: list[int] = [g for g in GAP_SIZES_MS if g > 0]

TEST_METRIC_BASENAMES: dict[str, str] = {
	"MelReGAN":   "melregan_metrics",
	"SGMSE+":     "sgmse_metrics",
	"CDiffuSE":   "cdiffuse_metrics",
	"CleanUNet":  "cleanunet_metrics",
	"HiFiGAN":    "hifigan",
	"ConvTasNet": "convtasnet",
	"MetricGAN+": "metricgan",
	"RVAE":       "rvae_metrics",
}

TEST_WER_BASENAMES: dict[str, str] = {
	"MelReGAN":   "melregan_wer",
	"SGMSE+":     "sgmse_wer",
	"CDiffuSE":   "cdiffuse_wer",
	"CleanUNet":  "cleanunet_wer",
	"HiFiGAN":    "hifigan_wer",
	"ConvTasNet": "convtasnet_wer",
	"MetricGAN+": "metricgan_wer",
	"RVAE":       "rvae_wer",
}

BLIND_BASENAMES: dict[str, str] = {
	"MelReGAN":   "blind_melregan_metrics",
	"SGMSE+":     "blind_sgmse_metrics",
	"CDiffuSE":   "blind_cdiffuse_metrics",
	"CleanUNet":  "blind_cleanunet_metrics",
	"HiFiGAN":    "blind_hifigan_metrics",
	"ConvTasNet": "blind_convtasnet_metrics",
	"MetricGAN+": "blind_metricgan_metrics",
	"RVAE":       "blind_rvae_metrics",
}

REF_CLEAN     = "Czysty"
REF_CLEAN_HFG = "Czysty po HiFiGAN"
REF_NOISY     = "Zaszumiony"
# Intermediate label — sections A/B rename it back to "MelReGAN".
REF_MEL_HFG   = "MelReGAN (vs HiFiGAN)"
REF_MEL_CLEAN = "MelReGAN (czysty z przerwami)"

# Okabe-Ito palette (print + colour-blind friendly).
MODEL_COLORS: dict[str, str] = {
	"MelReGAN":   "#D55E00",
	"SGMSE+":     "#0072B2",
	"CDiffuSE":   "#009E73",
	"CleanUNet":  "#CC79A7",
	"HiFiGAN":    "#E69F00",
	"ConvTasNet": "#8C564B",
	"MetricGAN+": "#56B4E9",
	"RVAE":       "#117733",
	REF_CLEAN:     "#1F3A5F",
	REF_CLEAN_HFG: "#4A6B8A",
	REF_NOISY:     "#7A2A38",
	REF_MEL_HFG:   "#D55E00",
	REF_MEL_CLEAN: "#AA4499",
}

REFERENCE_LINESTYLES: dict[str, str] = {
	REF_CLEAN:     ":",
	REF_CLEAN_HFG: "--",
	REF_NOISY:     "-.",
	REF_MEL_HFG:   "--",
	REF_MEL_CLEAN: "--",
}

# Per-model markers -- gwarantują rozróżnialność krzywych w druku
# czarno-białym (kolor traci znaczenie).
MODEL_MARKERS: dict[str, str] = {
	"MelReGAN":   "o",
	"SGMSE+":     "s",
	"CDiffuSE":   "D",
	"CleanUNet":  "^",
	"Conv-TasNet":"v",
	"MetricGAN+": "*",
	"HiFiGAN":    "P",
	"RVAE":       "X",
	REF_CLEAN:     ".",
	REF_CLEAN_HFG: "d",
	REF_NOISY:     "+",
	REF_MEL_HFG:   "o",
	REF_MEL_CLEAN: "h",
}

# Per-model linestyle (dla modeli "właściwych"). Referencje korzystają
# z REFERENCE_LINESTYLES. Wzory dobrane tak, aby krzywe pozostały
# odróżnialne w druku czarno-białym.
MODEL_LINESTYLES: dict[str, "str | tuple"] = {
	"MelReGAN":    "-",
	"SGMSE+":      (0, (5, 2)),
	"CDiffuSE":    (0, (1, 1)),
	"CleanUNet":   (0, (3, 1, 1, 1)),
	"Conv-TasNet": (0, (2, 2)),
	"MetricGAN+":  (0, (5, 2, 1, 2)),
	"HiFiGAN":     (0, (5, 3)),
	"RVAE":        (0, (1, 3)),
}

# 2.5 dB SNR bins across [-2.5, 17.5] dB.
SNR_BIN_EDGES: list[float] = list(np.arange(-2.5, 17.5 + 0.001, 2.5))
SNR_BIN_CENTERS: list[float] = [
	(SNR_BIN_EDGES[i] + SNR_BIN_EDGES[i + 1]) / 2
	for i in range(len(SNR_BIN_EDGES) - 1)
]
# Left-closed, right-open (pd.cut uses right=False + include_lowest=True).
SNR_BIN_LABELS: list[str] = [
	f"[{e1:g}, {e2:g})"
	for e1, e2 in zip(SNR_BIN_EDGES[:-1], SNR_BIN_EDGES[1:])
]
# Display labels for the SNR axis: bin centres as single scalar values.
# The internal ``SNR_BIN_LABELS`` (interval notation) is kept as the categorical
# key used by ``pd.cut`` and downstream lookups; ``SNR_TICK_LABELS`` is only
# used to render x-axis ticks.
SNR_TICK_LABELS: list[str] = [f"{c:g}" for c in SNR_BIN_CENTERS]
SNR_RE = re.compile(r"_(-?\d+(?:\.\d+)?)dB", re.IGNORECASE)

INTRUSIVE_METRICS: dict[str, dict] = {
	"tm_pesq":   {"label": "PESQ",        "higher_better": True},
	"tm_stoi":   {"label": "STOI",        "higher_better": True},
	"tm_estoi":  {"label": "ESTOI",       "higher_better": True},
	"tm_si_sdr": {"label": "SI-SDR [dB]", "higher_better": True},
}
NON_INTRUSIVE_METRICS: dict[str, dict] = {
	"tm_dnsmos_p808_mos": {"label": "DNSMOS P.808",       "higher_better": True},
	"tm_dnsmos_mos_sig":  {"label": "DNSMOS SIG",         "higher_better": True},
	"tm_dnsmos_mos_bak":  {"label": "DNSMOS BAK",         "higher_better": True},
	"tm_dnsmos_mos_ovr":  {"label": "DNSMOS OVRL",        "higher_better": True},
	"squim_pesq":         {"label": "SQUIM PESQ",         "higher_better": True},
	"squim_stoi":         {"label": "SQUIM STOI",         "higher_better": True},
	"squim_si_sdr":       {"label": "SQUIM SI-SDR [dB]",  "higher_better": True},
	"squim_mos":          {"label": "SQUIM MOS",          "higher_better": True},
}
ALL_METRICS: dict[str, dict] = {**INTRUSIVE_METRICS, **NON_INTRUSIVE_METRICS}
BLIND_METRICS = list(NON_INTRUSIVE_METRICS.keys())

MOS_METRICS: set[str] = {
	"tm_dnsmos_p808_mos", "tm_dnsmos_mos_sig",
	"tm_dnsmos_mos_bak", "tm_dnsmos_mos_ovr",
	"squim_mos",
}
UNIT_METRICS: set[str] = {"tm_stoi", "tm_estoi", "squim_stoi"}
PESQ_METRICS: set[str] = {"tm_pesq", "squim_pesq"}


def _apply_mos_ylim(ax: "plt.Axes", metric: str) -> None:
	"""Normalise the y-axis for fixed-range metrics (MOS, STOI, PESQ).

	Upper bounds include a small head-room above the theoretical ceiling
	(5.0 for MOS, 1.0 for STOI/ESTOI, 4.549 for PESQ) so that the clean
	reference line remains visible instead of sitting on the plot edge.
	"""
	import matplotlib.ticker as mticker
	if metric in MOS_METRICS:
		ax.set_ylim(1.0, 5.15)
		ax.yaxis.set_major_locator(mticker.MultipleLocator(1.0))
		ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%d"))
	elif metric in UNIT_METRICS:
		ax.set_ylim(0.0, 1.05)
		ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
		ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
	elif metric in PESQ_METRICS:
		ax.set_ylim(-0.5, 4.75)
		ax.yaxis.set_major_locator(mticker.MultipleLocator(1.0))
		ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))


# None = no bound on that side; used to clip error bars against physical metric ranges.
METRIC_BOUNDS: dict[str, tuple[float | None, float | None]] = {
	"tm_pesq":             (-0.5, 4.549),
	"tm_stoi":             (0.0, 1.0),
	"tm_estoi":            (0.0, 1.0),
	"tm_si_sdr":           (None, None),
	"tm_dnsmos_p808_mos":  (1.0, 5.0),
	"tm_dnsmos_mos_sig":   (1.0, 5.0),
	"tm_dnsmos_mos_bak":   (1.0, 5.0),
	"tm_dnsmos_mos_ovr":   (1.0, 5.0),
	"squim_pesq":          (1.0, 4.549),
	"squim_stoi":          (0.0, 1.0),
	"squim_si_sdr":        (None, None),
	"squim_mos":           (1.0, 5.0),
}


def _clip_yerr(means, stds, metric: str | None = None,
               bounds: tuple[float | None, float | None] | None = None):
	"""Return asymmetric ``[lower, upper]`` yerr clipped to the metric range."""
	means = np.asarray(means, dtype=float)
	stds = np.asarray(stds, dtype=float)
	stds = np.where(np.isfinite(stds), stds, 0.0)
	if bounds is None:
		bounds = METRIC_BOUNDS.get(metric or "", (None, None))
	lo, hi = bounds
	lower = stds.copy()
	upper = stds.copy()
	if lo is not None:
		lower = np.minimum(lower, np.maximum(means - lo, 0.0))
	if hi is not None:
		upper = np.minimum(upper, np.maximum(hi - means, 0.0))
	return np.vstack([lower, upper])


INTRUSIVE_PERFECT_VALUES: dict[str, float] = {
	"tm_pesq":   4.549,
	"tm_stoi":   1.0,
	"tm_estoi":  1.0,
	"tm_si_sdr": np.nan,  # +inf — skipped
}

METRIC_GROUPS: list[dict] = [
	{
		"key": "intruzyjne",
		"label": "Metryki intruzyjne (referencja: czysty oryginalny; MelReGAN: czysty po HiFi-GAN)",
		"metrics": ["tm_pesq", "tm_stoi", "tm_estoi"],
	},
	{
		"key": "dnsmos",
		"label": "DNSMOS (bezreferencyjne)",
		"metrics": [
			"tm_dnsmos_p808_mos", "tm_dnsmos_mos_sig",
			"tm_dnsmos_mos_bak", "tm_dnsmos_mos_ovr",
		],
	},
	{
		"key": "squim",
		"label": "TorchAudio SQUIM",
		"metrics": ["squim_pesq", "squim_stoi", "squim_si_sdr", "squim_mos"],
	},
]

SECTION_A_MODELS: list[str] = ["MelReGAN", REF_CLEAN, REF_NOISY]
SECTION_B_MODELS: list[str] = [
	"MelReGAN", "SGMSE+", "CDiffuSE", "CleanUNet",
	"ConvTasNet", "MetricGAN+", "HiFiGAN", "RVAE",
	REF_CLEAN, REF_NOISY,
]

MY_MODEL = "MelReGAN"


def _bold_legend(leg) -> None:
	if leg is None:
		return
	for t in leg.get_texts():
		if t.get_text() == MY_MODEL:
			t.set_fontweight("bold")


def _bold_xticks(ax) -> None:
	for lab in ax.get_xticklabels():
		if lab.get_text() == MY_MODEL:
			lab.set_fontweight("bold")
