# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Shared model / category catalogs for aggregation and plotting."""
from __future__ import annotations

# label -> (metrics_basename, wer_basename, blind_basename)
MODELS: dict[str, tuple[str, str, str]] = {
	"HiFi-GAN":    ("hifigan",           "hifigan_wer",     "blind_hifigan_metrics"),
	"MetricGAN+":  ("metricgan",         "metricgan_wer",   "blind_metricgan_metrics"),
	"Conv-TasNet": ("convtasnet",        "convtasnet_wer",  "blind_convtasnet_metrics"),
	"CleanUNet":   ("cleanunet_metrics", "cleanunet_wer",   "blind_cleanunet_metrics"),
	"CDiffuSE":    ("cdiffuse_metrics",  "cdiffuse_wer",    "blind_cdiffuse_metrics"),
	"SGMSE+":      ("sgmse_metrics",     "sgmse_wer",       "blind_sgmse_metrics"),
	"RVAE":        ("rvae_metrics",      "rvae_wer",        "blind_rvae_metrics"),
	"MelReGAN":    ("melregan_metrics",  "melregan_wer",    "blind_melregan_metrics"),
}

GAPS: list[int] = [0, 20, 40, 60, 80, 100]

NOISY_TEST_BASE = "noisy_metrics"
NOISY_BLIND_BASE = "blind_metrics"

# Performance-manifest directory name -> pretty label
PERF_LABEL: dict[str, str] = {
	"cdiffuse":   "CDiffuSE",
	"cleanunet":  "CleanUNet",
	"convtasnet": "Conv-TasNet",
	"hifigan":    "HiFi-GAN",
	"melregan":   "MelReGAN",
	"metricgan":  "MetricGAN+",
	"sgmse":      "SGMSE+",
	"rvae":       "RVAE",
}

EMO_ORDER: list[str] = [
	"adoration", "amazement", "amusement", "anger", "confusion", "contentment",
	"cuteness", "desire", "disappointment", "disgust", "distress", "embarassment",
	"extasy", "fear", "guilt", "interest", "neutral", "pain", "pride",
	"realization", "relief", "sadness", "serenity",
]

# Polish translations retained because the thesis renders category labels in Polish.
EMO_PL: dict[str, str] = {
	"adoration":      "uwielbienie",
	"amazement":      "zdumienie",
	"amusement":      "rozbawienie",
	"anger":          "złość",
	"confusion":      "dezorientacja",
	"contentment":    "zadowolenie",
	"cuteness":       "czułość",
	"desire":         "pożądanie",
	"disappointment": "rozczarowanie",
	"disgust":        "wstręt",
	"distress":       "cierpienie",
	"embarassment":   "zażenowanie",
	"extasy":         "ekstaza",
	"fear":           "strach",
	"guilt":          "poczucie winy",
	"interest":       "zainteresowanie",
	"neutral":        "neutralny",
	"pain":           "ból",
	"pride":          "duma",
	"realization":    "uświadomienie",
	"relief":         "ulga",
	"sadness":        "smutek",
	"serenity":       "spokój",
}

STYLE_ORDER: list[str] = [
	"regular", "highpitch", "lowpitch", "loud", "whisper", "fast", "freeform", "slow",
]

STYLE_PL: dict[str, str] = {
	"regular":   "regularne",
	"highpitch": "wysoki ton",
	"lowpitch":  "niski ton",
	"loud":      "głośne",
	"whisper":   "szept",
	"fast":      "szybkie",
	"freeform":  "swobodne",
	"slow":      "wolne",
}

# Shared model colour palette (Okabe-Ito) used by every comparison plot.
MODEL_COLORS: dict[str, str] = {
	"MelReGAN":    "#D55E00",
	"SGMSE+":      "#0072B2",
	"CDiffuSE":    "#009E73",
	"CleanUNet":   "#CC79A7",
	"HiFi-GAN":    "#E69F00",
	"Conv-TasNet": "#8C564B",
	"MetricGAN+":  "#56B4E9",
	"RVAE":        "#117733",
}

MY_MODEL = "MelReGAN"


__all__ = [
	"MODELS",
	"GAPS",
	"NOISY_TEST_BASE",
	"NOISY_BLIND_BASE",
	"PERF_LABEL",
	"EMO_ORDER",
	"EMO_PL",
	"STYLE_ORDER",
	"STYLE_PL",
	"MODEL_COLORS",
	"MY_MODEL",
]
