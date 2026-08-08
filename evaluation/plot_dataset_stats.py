# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Generuje 4 wykresy statystyk zbiorów EARS + WHAM! do rozdziału 3.

Wejście: pliki CSV z listą nagrań (nazwa, czas trwania):
  - EARS_files 2.csv
  - WHAM48kHz_audio_files 2.csv

Wyjście: figures/thesis/rozdzial_3_dataset/
  1. dlugosci_probek_ears.png            — histogram długości EARS
  2. dlugosci_probek_wham.png            — histogram długości WHAM!
  3. rozklad_probek_per_emocja.png       — słupki 22 emocji (bez `neutral`)
  4. rozklad_probek_per_styl_mowienia.png — słupki 7 stylów mówienia

Wykresy bez tytułu głównego, wszystkie napisy po polsku z pełnymi znakami
diakrytycznymi. Powiększona czcionka etykiet osi.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EARS_CSV = ROOT / "EARS_files 2.csv"
WHAM_CSV = ROOT / "WHAM48kHz_audio_files 2.csv"
OUT_DIR = ROOT / "figures/thesis" / "rozdzial_3_dataset"

# ---------------------------------------------------------------------------
# Mapowanie polskich nazw emocji + stylów
# ---------------------------------------------------------------------------

EMO_PL = {
    "adoration":       "uwielbienie",
    "amazement":       "zdumienie",
    "amusement":       "rozbawienie",
    "anger":           "złość",
    "confusion":       "dezorientacja",
    "contentment":     "zadowolenie",
    "cuteness":        "czułość",
    "desire":          "pożądanie",
    "disappointment":  "rozczarowanie",
    "disgust":         "wstręt",
    "distress":        "cierpienie",
    "embarassment":    "zażenowanie",
    "extasy":          "ekstaza",
    "fear":            "strach",
    "guilt":           "poczucie winy",
    "interest":        "zainteresowanie",
    "pain":            "ból",
    "pride":           "duma",
    "realization":     "uświadomienie",
    "relief":          "ulga",
    "sadness":         "smutek",
    "serenity":        "spokój",
}

STYLE_PL = {
    "regular":   "regularne",
    "fast":      "szybkie",
    "slow":      "wolne",
    "whisper":   "szept",
    "loud":      "głośne",
    "highpitch": "wysoki ton",
    "lowpitch":  "niski ton",
}

STYLES = ["regular", "fast", "slow", "whisper", "loud", "highpitch", "lowpitch"]

# ---------------------------------------------------------------------------
# Konfiguracja stylu (spójna dla wszystkich 4 wykresów)
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "font.family":      "DejaVu Sans",   # obsługuje polskie znaki
    "axes.labelsize":   22,
    "axes.titlesize":   0,               # brak tytułu głównego
    "xtick.labelsize":  16,
    "ytick.labelsize":  16,
    "legend.fontsize":  18,
    "legend.title_fontsize": 18,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

COLOR_HIST = "#4A6B8A"    # stalowy — histogramy długości
COLOR_MEAN = "#D55E00"    # vermilion — linia średniej
COLOR_BAR_EMO   = "#0072B2"  # niebieski
COLOR_BAR_STYL  = "#009E73"  # zielony


# ---------------------------------------------------------------------------
# Wczytywanie CSV
# ---------------------------------------------------------------------------


def load_durations(csv_path: Path) -> list[float]:
    out: list[float] = []
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            try:
                out.append(float(r["duration_seconds"]))
            except (KeyError, TypeError, ValueError):
                pass
    return out


EMO_RE = re.compile(r"emo_([a-z]+)_")


def count_emotions_ears(csv_path: Path) -> Counter:
    c: Counter = Counter()
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            fn = r["filename"]
            m = EMO_RE.search(fn)
            if m:
                emo = m.group(1)
                if emo == "neutral":
                    continue          # `neutral` nie liczy się jako emocja
                c[emo] += 1
    return c


def count_styles_ears(csv_path: Path) -> Counter:
    c: Counter = Counter()
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            fn = r["filename"]
            for st in STYLES:
                if f"{st}_" in fn or fn.startswith(f"{st}_") or f"_{st}." in fn or f"_{st}_" in fn:
                    c[st] += 1
                    break
    return c


# ---------------------------------------------------------------------------
# Wykresy
# ---------------------------------------------------------------------------


def _duration_hist(durations: list[float], out_path: Path,
                   xlabel: str = "Długość nagrania [s]") -> None:
    """Histogram długości z pionową linią średniej i legendą min/max/średnia."""
    d = np.asarray(durations)
    mean_v = float(np.mean(d))
    med_v = float(np.median(d))
    min_v = float(np.min(d))
    max_v = float(np.max(d))
    n = d.size

    # Bin: 50 równych binów w [min, p99]. Ograniczenie do p99 żeby długie
    # rekordy nie miażdżyły widoczności głównej masy.
    upper = float(np.quantile(d, 0.99))
    bins = np.linspace(min_v, upper, 51)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.hist(np.clip(d, None, upper), bins=bins, color=COLOR_HIST,
            edgecolor="white", alpha=0.95)
    ax.axvline(mean_v, color=COLOR_MEAN, linestyle="--", linewidth=2.5,
               label=f"Średnia: {mean_v:.2f} s")

    # Legenda: średnia + min + max + n (bez linii dla min/max — tylko wpis)
    from matplotlib.lines import Line2D
    proxy_min = Line2D([0], [0], color="none",
                       label=f"Minimum: {min_v:.2f} s")
    proxy_max = Line2D([0], [0], color="none",
                       label=f"Maksimum: {max_v:.2f} s")
    proxy_med = Line2D([0], [0], color="none",
                       label=f"Mediana: {med_v:.2f} s")
    proxy_n = Line2D([0], [0], color="none",
                     label=f"Liczba próbek: {n}")
    handles, labels = ax.get_legend_handles_labels()
    handles = handles + [proxy_med, proxy_min, proxy_max, proxy_n]
    ax.legend(handles=handles, loc="upper right", frameon=True,
              handlelength=1.6, handletextpad=0.8)

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Liczba próbek")
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    ax.set_xlim(min_v, upper * 1.02)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _bar_counts(counter: Counter, name_map: dict[str, str],
                out_path: Path, xlabel: str, color: str,
                sort_by_value: bool = True) -> None:
    """Rysuje słupki na podstawie licznika + nazw polskich."""
    items = list(counter.items())
    if sort_by_value:
        items.sort(key=lambda kv: kv[1], reverse=True)
    else:
        # zachowaj kolejność podaną w name_map (jeśli tam jest)
        order = list(name_map.keys())
        items.sort(key=lambda kv: order.index(kv[0]) if kv[0] in order else 1e9)

    keys = [k for k, _ in items]
    vals = [v for _, v in items]
    labels_pl = [name_map.get(k, k) for k in keys]

    n_bars = len(keys)
    fig_w = max(12, 0.55 * n_bars + 4)
    fig, ax = plt.subplots(figsize=(fig_w, 7.5))
    xs = np.arange(n_bars)
    bars = ax.bar(xs, vals, color=color, edgecolor="black",
                  linewidth=1.2, alpha=0.95)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels_pl, rotation=35, ha="right")
    ax.set_ylabel("Liczba próbek")
    ax.set_xlabel(xlabel)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")

    # etykiety liczbowe nad słupkami
    y_max = max(vals)
    for x, v in zip(xs, vals):
        ax.text(x, v + y_max * 0.01, str(v),
                ha="center", va="bottom", fontsize=13)
    ax.set_ylim(0, y_max * 1.10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) długości EARS
    ears_dur = load_durations(EARS_CSV)
    print(f"[EARS]  n={len(ears_dur)}  min={min(ears_dur):.2f}s "
          f"max={max(ears_dur):.2f}s  mean={sum(ears_dur)/len(ears_dur):.2f}s")
    _duration_hist(ears_dur, OUT_DIR / "dlugosci_probek_ears.png",
                   xlabel="Długość nagrania [s]")

    # 2) długości WHAM!
    wham_dur = load_durations(WHAM_CSV)
    print(f"[WHAM!] n={len(wham_dur)}  min={min(wham_dur):.2f}s "
          f"max={max(wham_dur):.2f}s  mean={sum(wham_dur)/len(wham_dur):.2f}s")
    _duration_hist(wham_dur, OUT_DIR / "dlugosci_probek_wham.png",
                   xlabel="Długość nagrania [s]")

    # 3) emocje EARS (22, bez `neutral`)
    emo_counts = count_emotions_ears(EARS_CSV)
    print(f"[emocje] {len(emo_counts)} kategorii, "
          f"suma={sum(emo_counts.values())}")
    _bar_counts(emo_counts, EMO_PL,
                OUT_DIR / "rozklad_probek_per_emocja.png",
                xlabel="Emocja", color=COLOR_BAR_EMO, sort_by_value=True)

    # 4) style mówienia EARS (7)
    style_counts = count_styles_ears(EARS_CSV)
    print(f"[style] {len(style_counts)} kategorii, "
          f"suma={sum(style_counts.values())}")
    _bar_counts(style_counts, STYLE_PL,
                OUT_DIR / "rozklad_probek_per_styl_mowienia.png",
                xlabel="Styl mówienia", color=COLOR_BAR_STYL, sort_by_value=True)

    print(f"\nZapisano 4 wykresy do: {OUT_DIR}")


if __name__ == "__main__":
    main()
