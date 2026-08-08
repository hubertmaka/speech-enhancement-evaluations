# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Plot every thesis figure from CSVs in ``results/``.

Two sections are produced:

  * **Section A — MelReGAN reconstruction capability**: the author's model
    alone, plotted against a ``clean (original)`` ceiling and ``noisy input``
    floor. MelReGAN metrics are always read from ``*_vs_hfg`` columns
    (reference passed through HiFi-GAN), matching the MelReGAN→HiFi-GAN
    inference cascade.
  * **Section B — comparison with other models**: MelReGAN (still ``_vs_hfg``)
    alongside SGMSE+, CDiffuSE, CleanUNet, Conv-TasNet, MetricGAN+ and
    HiFi-GAN.

Each section produces two families of plots:

  * ``bez_przerw/`` — no-gap scenario (gap=0): metrics vs SNR (2×3 grid).
  * ``przerwy/`` — with-gap scenarios (gap ∈ {20, 40, 60, 80, 100} ms):
      * ``metryki_vs_snr_per_gap.png`` — vs SNR, colour = gap length,
      * ``metryki_vs_gap.png`` — vs gap length (averaged over SNR),
      * ``metryki_vs_gap_per_snr.png`` — vs gap, split by SNR.

Also produced: WER, blind test set, learning curves (section A), model
ranking (section B). Chart labels are kept Polish so the exported figures
drop directly into the (Polish-language) thesis.

Conventions:
  * SNR is binned every 2.5 dB across ``[-2.5, 17.5]`` dB; the label is the
    bin centre (e.g. ``-1.25``, ``1.25``, … ``16.25``).
  * The ``noisy input`` reference line for gap scenarios is read from
    ``noisy_metrics-<gap>ms.csv`` (the signal already contains injected
    gaps) — it is NOT broadcast from the gap=0 value.

Usage:

    python evaluation/plot_results.py \
        --input-dir results \
        --output-dir figures/results
"""

from __future__ import annotations

import argparse
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns



import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from _plot_config import (
    ALL_METRICS, BLIND_BASENAMES, BLIND_METRICS,
    GAP_SIZES_MS, GAP_SIZES_NONZERO_MS,
    INTRUSIVE_METRICS, INTRUSIVE_PERFECT_VALUES,
    METRIC_BOUNDS, METRIC_GROUPS,
    MODEL_COLORS, MODEL_MARKERS, MODEL_LINESTYLES, MY_MODEL,
    NON_INTRUSIVE_METRICS,
    MOS_METRICS, PESQ_METRICS, UNIT_METRICS,
    REF_CLEAN, REF_CLEAN_HFG, REF_MEL_CLEAN, REF_MEL_HFG, REF_NOISY,
    REFERENCE_LINESTYLES,
    SECTION_A_MODELS, SECTION_B_MODELS,
    SNR_BIN_CENTERS, SNR_BIN_EDGES, SNR_BIN_LABELS, SNR_TICK_LABELS, SNR_RE,
    TEST_METRIC_BASENAMES, TEST_WER_BASENAMES,
    _apply_mos_ylim, _bold_legend, _bold_xticks, _clip_yerr,
)
from _plot_data import DataBundle, load_all, _add_snr_columns


# =============================================================================
# 3. WSTRZYKIWANIE PSEUDO-MODELI REFERENCYJNYCH
# =============================================================================
# Po wykonaniu test_metrics zawiera dodatkowe wiersze dla:
#   REF_CLEAN, REF_CLEAN_HFG, REF_NOISY, REF_MEL_HFG
# dla wszystkich (gap_ms ∈ GAP_SIZES_MS, relative_path).


def _replicate_per_gap(df: pd.DataFrame, gaps: Iterable[int]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for gap in gaps:
        t = df.copy()
        t["gap_ms"] = gap
        parts.append(t)
    return pd.concat(parts, ignore_index=True, sort=False) if parts else df


def _inject_reference_models(data: DataBundle) -> None:
    test = data.test_metrics
    intr_cols = list(INTRUSIVE_METRICS.keys())
    nintr_cols = list(NON_INTRUSIVE_METRICS.keys())
    all_metric_cols = list(ALL_METRICS.keys())

    blocks: list[pd.DataFrame] = []
    blind_blocks: list[pd.DataFrame] = []

    # ---------- REF_MEL_HFG : MelReGAN scoring vs HiFi-GAN clean -----------
    # Zarówno gap=0, jak i gap>0 używają kolumn `_vs_hfg` (referencja = clean
    # po HiFi-GAN). Wymaga uprzedniego policzenia metryk per gap przez
    # `calculate_metrics.py --hfg_clean_dir test/clean_hifigan` (zapis do
    # `melregan_metrics-<gap>ms_vs_hfg.csv`, podpinanych w `_load_test_metrics`).
    # Bezreferencyjne (DNSMOS/SQUIM) zawsze pobierane z bazowych plików per gap.
    mel = test[test["model"] == "MelReGAN"]
    hfg_pairs = {c: c.replace("_vs_hfg", "") for c in test.columns
                 if c.endswith("_vs_hfg") and not c.startswith("noisy_")
                 and c.replace("_vs_hfg", "") in intr_cols}
    if not mel.empty:
        bez_cols = [c for c in nintr_cols if c in mel.columns]
        for gap in GAP_SIZES_MS:
            mg = mel[mel["gap_ms"] == gap]
            if mg.empty:
                continue
            # intruzyjne: zawsze z _vs_hfg
            if hfg_pairs:
                hfg_present = [c for c in hfg_pairs.keys() if c in mg.columns]
                if hfg_present:
                    mhfg = mg[mg[hfg_present].notna().any(axis=1)]
                    if not mhfg.empty:
                        rename_map = {c: hfg_pairs[c] for c in hfg_present}
                        mh = (mhfg[["relative_path", *hfg_present]]
                              .rename(columns=rename_map)
                              .drop_duplicates(subset=["relative_path"]))
                        if bez_cols:
                            mb = (mg[["relative_path", *bez_cols]]
                                  .drop_duplicates(subset=["relative_path"]))
                            mh = mh.merge(mb, on="relative_path", how="left")
                        mh = _add_snr_columns(mh)
                        mh["gap_ms"] = gap
                        mh["model"] = REF_MEL_HFG
                        blocks.append(mh)
                        continue
            # fallback: regularne tm_* (vs clean), gdy brak _vs_hfg
            gap_intr = [c for c in intr_cols if c in mg.columns]
            all_cols = list({*gap_intr, *bez_cols})
            if all_cols:
                mgg = mg[["relative_path", *all_cols]].copy()
                mgg = _add_snr_columns(mgg)
                mgg["gap_ms"] = gap
                mgg["model"] = REF_MEL_HFG
                blocks.append(mgg)

    # ---------- REF_CLEAN_HFG : czysty po HiFiGAN (sufit generatywny) ------
    # Uwaga: clean_hfg_ref pochodzi ze zbioru testowego EARS+WHAM (test/clean_aligned
    # przepuszczone przez HiFi-GAN). NIE wolno wstrzykiwać do blind_blocks, bo
    # blind_testset nie ma żadnej czystej referencji.
    if not data.clean_hfg_ref.empty:
        cols = [c for c in ["relative_path", *all_metric_cols]
                if c in data.clean_hfg_ref.columns]
        chfg = data.clean_hfg_ref[cols].copy()
        chfg = _add_snr_columns(chfg)
        chfg = _replicate_per_gap(chfg, GAP_SIZES_MS)
        chfg["model"] = REF_CLEAN_HFG
        blocks.append(chfg)

    # ---------- REF_CLEAN : idealna referencja (sufit teoretyczny) ---------
    # Uwaga: clean_ref pochodzi ze zbioru testowego EARS+WHAM. Do blind_blocks
    # nie trafia, bo blind_testset nie ma czystej referencji.
    if not data.clean_ref.empty:
        cols = [c for c in ["relative_path", *nintr_cols]
                if c in data.clean_ref.columns]
        cln = data.clean_ref[cols].copy()
        for m in intr_cols:
            cln[m] = INTRUSIVE_PERFECT_VALUES.get(m, np.nan)
        cln = _add_snr_columns(cln)
        cln = _replicate_per_gap(cln, GAP_SIZES_MS)
        cln["model"] = REF_CLEAN
        blocks.append(cln)

    # ---------- REF_NOISY : wejściowy zaszumiony sygnał --------------------
    # Intruzyjne — preferuj per-gap noisy_metrics-<gap>ms.csv (z PRZERWAMI).
    # Fallback: kolumny noisy_*_vs_clean z melregan_metrics gap=0 (BEZ przerw).
    noisy_used_per_gap = bool(data.noisy_ref_per_gap)
    if noisy_used_per_gap:
        for gap, ndf in data.noisy_ref_per_gap.items():
            cols = [c for c in ["relative_path", *all_metric_cols]
                    if c in ndf.columns]
            n = ndf[cols].copy()
            n["gap_ms"] = gap
            n["model"] = REF_NOISY
            n = _add_snr_columns(n)
            blocks.append(n)
    else:
        # Fallback z broadcastingiem (mniej dokładne dla gap>0)
        mel = test[test["model"] == "MelReGAN"]
        if not mel.empty:
            noisy_intr_cols = [c for c in test.columns
                               if c.startswith("noisy_") and c.endswith("_vs_clean")]
            rename = {c: c.replace("noisy_", "").replace("_vs_clean", "")
                      for c in noisy_intr_cols}
            rename = {k: v for k, v in rename.items() if v in intr_cols}
            if rename:
                m0 = mel[mel["gap_ms"] == 0]
                m0 = m0[m0[list(rename.keys())].notna().any(axis=1)]
                if not m0.empty:
                    n = m0[["relative_path", *rename.keys()]].rename(columns=rename)
                    n = n.drop_duplicates(subset=["relative_path"])
                    n = _add_snr_columns(n)
                    n = _replicate_per_gap(n, GAP_SIZES_MS)
                    n["model"] = REF_NOISY
                    blocks.append(n)

    # Blind: brak czystej referencji dla zbioru blind_testset (nagrania spoza
    # zbioru treningowego). REF_NOISY dla blind pochodzi z data.blind_noisy
    # (blind_metrics.csv na nagraniach zaszumionych blind_testset).
    # Nie wstrzykuje się REF_CLEAN ani REF_CLEAN_HFG do blind_blocks.

    # ---------- Złóż ramki -------------------------------------------------
    if blocks:
        for b in blocks:
            for col in all_metric_cols:
                if col not in b.columns:
                    b[col] = np.nan
        data.test_metrics = pd.concat([test, *blocks], ignore_index=True, sort=False)

    if blind_blocks and not data.blind.empty:
        for b in blind_blocks:
            for col in nintr_cols:
                if col not in b.columns:
                    b[col] = np.nan
        data.blind = pd.concat([data.blind, *blind_blocks], ignore_index=True, sort=False)

    print(f"Wstrzyknięte pseudo-modele (test): "
          f"{[m for m in (REF_MEL_HFG, REF_CLEAN_HFG, REF_CLEAN, REF_NOISY) if m in set(data.test_metrics['model'].unique())]}")
    print(f"Referencja 'Wejście (noisy)' z plików noisy_metrics-*ms.csv: {noisy_used_per_gap}")


# =============================================================================
# 4. FILTROWANIE I PRZYGOTOWANIE BUNDLE PER SEKCJA
# =============================================================================


def _filter_bundle_for_section(data: DataBundle, models_keep: list[str]) -> DataBundle:
    """Zwraca kopię ``DataBundle`` z:
    - test_metrics ograniczonym do ``models_keep`` (po renamingu REF_MEL_HFG → MelReGAN);
    - blind / wer ograniczonymi analogicznie.
    """
    test = data.test_metrics.copy()
    # rename REF_MEL_HFG -> MelReGAN i odrzuć "stary" MelReGAN (bo to scoring vs clean,
    # a chcemy vs HiFiGAN). Najpierw usuń oryginalny MelReGAN, potem przemianuj REF_MEL_HFG.
    test = test[test["model"] != "MelReGAN"].copy()
    test.loc[test["model"] == REF_MEL_HFG, "model"] = "MelReGAN"
    test = test[test["model"].isin(models_keep)].copy()

    blind = data.blind.copy() if not data.blind.empty else data.blind
    if not blind.empty:
        blind = blind[blind["model"] != "MelReGAN"].copy()  # blind nie ma _vs_hfg
        # Dla blind: brak danych MelReGAN-_vs_hfg, zostawiamy oryginalny MelReGAN
        # poprzez odwrócenie powyższego: odtwórz MelReGAN z surowych blind danych.
        if "MelReGAN" in models_keep:
            mel_blind = data.blind[data.blind["model"] == "MelReGAN"]
            blind = pd.concat([blind, mel_blind], ignore_index=True, sort=False)
        blind = blind[blind["model"].isin(models_keep)].copy()

    test_wer = data.test_wer.copy()
    if not test_wer.empty:
        test_wer = test_wer[test_wer["model"].isin(models_keep)].copy()

    return DataBundle(
        test_metrics=test, test_wer=test_wer,
        clean_wer=data.clean_wer, noisy_wer=data.noisy_wer,
        blind=blind, blind_noisy=data.blind_noisy,
        training=data.training,
        clean_ref=data.clean_ref, clean_hfg_ref=data.clean_hfg_ref,
        noisy_ref_per_gap=data.noisy_ref_per_gap,
        clean_wer_per_gap=data.clean_wer_per_gap,
        noisy_wer_per_gap=data.noisy_wer_per_gap,
        mgr_clean_wer_per_gap=data.mgr_clean_wer_per_gap,
    )


# =============================================================================
# 5. POMOCNICZE
# =============================================================================


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _save(fig: plt.Figure, path: Path) -> None:
    """Zapisz dwie wersje wykresu: z tytułem (``path``) oraz bez głównego
    tytułu (``<stem>_bez_tytulu.png``) — przydatne do wklejenia w pracy A4.
    """
    _ensure_dir(path.parent)
    # Pogrub nazwę modelu autorskiego w legendach i na osiach X.
    for leg in list(fig.legends):
        _bold_legend(leg)
    for ax in fig.axes:
        if ax.get_legend() is not None:
            _bold_legend(ax.get_legend())
        _bold_xticks(ax)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    # Wersja bez głównego tytułu (suptitle)
    suptitle = fig._suptitle
    suptitle_text = suptitle.get_text() if suptitle is not None else ""
    if suptitle is not None:
        suptitle.set_text("")
    notitle_path = path.with_name(f"{path.stem}_bez_tytulu{path.suffix}")
    fig.savefig(notitle_path, dpi=160, bbox_inches="tight")
    if suptitle is not None and suptitle_text:
        suptitle.set_text(suptitle_text)
    plt.close(fig)


def _ordered_models(present: Iterable[str], section_models: list[str]) -> list[str]:
    pres = set(present)
    return [m for m in section_models if m in pres]


def _agg_metric_by_snr(df: pd.DataFrame, metric: str, models: list[str],
                       gap_ms: int) -> pd.DataFrame:
    """Zwraca DataFrame z kolumnami: model, snr_bin, metric (mean), <metric>_std."""
    cols = ["model", "snr_bin", metric]
    sub = df[df["gap_ms"] == gap_ms][cols].copy()
    sub = sub[sub["model"].isin(models)]
    sub = sub.dropna(subset=[metric])
    grp = sub.groupby(["model", "snr_bin"], observed=True)[metric]
    out = grp.mean().reset_index()
    stds = grp.std(ddof=1).reset_index()[metric].values
    counts = grp.count().reset_index()[metric].values.astype(float)
    # 95% CI: 1.96 * SE, SE = SD / sqrt(n); dla n<2 lub NaN -> 0
    with np.errstate(invalid="ignore", divide="ignore"):
        ci95 = 1.96 * np.where(counts > 1, stds / np.sqrt(counts), 0.0)
    out[f"{metric}_std"] = np.nan_to_num(ci95, nan=0.0)
    return out


def _model_style(m: str) -> dict:
    color = MODEL_COLORS.get(m, "#444")
    marker = MODEL_MARKERS.get(m, "o")
    is_my = (m == MY_MODEL)
    if m in MODEL_LINESTYLES:
        linestyle = MODEL_LINESTYLES[m]
        linewidth = 3.2 if is_my else 1.8
    elif m in REFERENCE_LINESTYLES:
        linestyle = REFERENCE_LINESTYLES[m]
        linewidth = 1.8
    else:
        linestyle = "-"
        linewidth = 2.0
    style = {
        "color": color,
        "linestyle": linestyle,
        "linewidth": linewidth,
        "marker": marker,
        "markersize": 7 if is_my else 6,
        # Errorbar CI: grubsze i szersze whiskery dla MelReGAN, żeby były
        # widoczne obok pogrubionego markera.
        "capsize": 6 if is_my else 3,
        "elinewidth": 1.8 if is_my else 1.2,
    }
    if is_my:
        # Czarna obwódka markera + wyższy z-order, żeby MelReGAN
        # wybijał się z gęstego splotu krzywych porównawczych.
        style["markeredgecolor"] = "black"
        style["markeredgewidth"] = 1.0
        style["zorder"] = 10
    return style


def _wipe_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def _bin_center(label: str) -> float:
    try:
        idx = SNR_BIN_LABELS.index(label)
        return SNR_BIN_CENTERS[idx]
    except ValueError:
        try:
            return float(label)
        except Exception:
            return np.nan


def _bin_position(label: str) -> int:
    """Pozycja kategoryczna binu SNR (0..N-1) lub -1 jeśli brak dopasowania."""
    try:
        return SNR_BIN_LABELS.index(str(label))
    except ValueError:
        return -1


def _grid_shape(n: int) -> tuple[int, int, tuple[float, float]]:
    """Zwraca (rows, cols, figsize) dla siatki subplotów.

    Rozmiary dobrane pod druk A4 (większe figury, więcej miejsca na etykiety
    osi, większe fonty w ``rcParams``).

    * n ≤ 3  → jeden rząd,
    * n = 4  → siatka 2×2,
    * n > 4  → 3 kolumny, tyle rzędów ile trzeba.
    """
    if n <= 3:
        return 1, n, (7.0 * n, 7.5)
    if n == 4:
        return 2, 2, (16.0, 12.0)
    rows = (n + 2) // 3
    return rows, 3, (18.0, 6.0 * rows)


def _setup_snr_axis(ax: plt.Axes) -> None:
    ax.set_xticks(range(len(SNR_BIN_LABELS)))
    ax.set_xticklabels(SNR_TICK_LABELS, rotation=0, ha="center",
                       rotation_mode="default")
    ax.set_xlabel("SNR [dB] (środek przedziału 2.5 dB)")
    ax.tick_params(axis="both", which="major", labelbottom=True)


# =============================================================================
# 6. WYKRESY: METRYKI vs SNR (BEZ PRZERW, gap=0)
# =============================================================================


def fig_metrics_vs_snr_no_gaps(test_df: pd.DataFrame, models: list[str],
                               metrics: list[str], out_path: Path, title: str) -> None:
    """Siatka metryk vs SNR (kategorialne biny 2.5 dB) dla gap=0."""
    metrics = [m for m in metrics if m in ALL_METRICS]
    rows, cols, figsize = _grid_shape(len(metrics))
    fig, axes = plt.subplots(rows, cols, figsize=figsize, sharex=False)
    axes = np.atleast_1d(axes).ravel()
    ordered = _ordered_models(test_df["model"].unique(), models)

    for ax, metric in zip(axes, metrics):
        agg = _agg_metric_by_snr(test_df, metric, ordered, gap_ms=0)
        if agg.empty:
            ax.text(0.5, 0.5, "brak danych", transform=ax.transAxes,
                    ha="center", va="center", color="gray")
            _setup_snr_axis(ax)
            ax.set_ylabel(ALL_METRICS[metric]["label"])
            _apply_mos_ylim(ax, metric)
            continue
        agg["snr_pos"] = agg["snr_bin"].astype(str).map(_bin_position)
        agg = agg[agg["snr_pos"] >= 0]
        for m in ordered:
            mdata = agg[agg["model"] == m].sort_values("snr_pos")
            if mdata.empty:
                continue
            ax.errorbar(mdata["snr_pos"], mdata[metric],
                        yerr=_clip_yerr(mdata[metric], mdata[f"{metric}_std"], metric),
                        label=m,
                        alpha=0.95,
                        **_model_style(m))
        ax.set_ylabel(ALL_METRICS[metric]["label"])
        ax.grid(True, alpha=0.3)
        _setup_snr_axis(ax)
        _apply_mos_ylim(ax, metric)

    for ax in axes[len(metrics):]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center",
                   ncol=min(len(labels), 6), frameon=False,
                   bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(title, y=1.00)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    _save(fig, out_path)


# =============================================================================
# 7. WYKRESY: METRYKI vs SNR PER GAP  (PRZERWY)
# =============================================================================


def fig_metrics_vs_snr_per_gap(test_df: pd.DataFrame, models: list[str],
                               metrics: list[str], out_path: Path, title: str) -> None:
    """Per metryka jeden subplot: x=SNR (kategorialne biny), kolor=gap.

    Modele referencyjne (REF_CLEAN, REF_NOISY) rysowane jako stałe linie.
    """
    metrics = [m for m in metrics if m in ALL_METRICS]
    rows, cols, figsize = _grid_shape(len(metrics))
    fig, axes = plt.subplots(rows, cols, figsize=figsize, sharex=False)
    axes = np.atleast_1d(axes).ravel()
    ordered = _ordered_models(test_df["model"].unique(), models)
    real_models = [m for m in ordered if m not in {REF_CLEAN, REF_CLEAN_HFG}]
    ref_models  = [m for m in ordered if m in {REF_CLEAN, REF_CLEAN_HFG, REF_NOISY}]

    cmap = plt.get_cmap("viridis")
    gap_colors = {g: cmap(i / max(1, len(GAP_SIZES_MS) - 1))
                  for i, g in enumerate(GAP_SIZES_MS)}
    # Modele "właściwe" (bez REF_NOISY). Jeżeli jest tylko jeden -- rysujemy
    # go z kolorem per-gap (sekcja A). Sekcja B ma wiele -- kolor per-model.
    main_models = [m for m in real_models if m != REF_NOISY]

    for ax, metric in zip(axes, metrics):
        for m in real_models:
            base_color = MODEL_COLORS.get(m, "#444")
            for gap in GAP_SIZES_MS:
                agg = _agg_metric_by_snr(test_df, metric, [m], gap_ms=gap)
                if agg.empty:
                    continue
                agg["snr_pos"] = agg["snr_bin"].astype(str).map(_bin_position)
                agg = agg[agg["snr_pos"] >= 0].sort_values("snr_pos")
                if m == REF_NOISY:
                    # noisy: tylko rysuj per-gap (kolor = gap, marker=□)
                    ax.errorbar(agg["snr_pos"], agg[metric],
                                yerr=_clip_yerr(agg[metric], agg[f"{metric}_std"], metric),
                                color=gap_colors[gap], linestyle="-.",
                                linewidth=1.4, alpha=0.85,
                                marker="s", markersize=3,
                                capsize=2, elinewidth=0.9,
                                label=f"{m} {gap}ms" if metric == metrics[0] else None)
                else:
                    if len(main_models) == 1:
                        # sekcja A: kolor = gap (jeden model właściwy = MelReGAN)
                        ax.errorbar(agg["snr_pos"], agg[metric],
                                    yerr=_clip_yerr(agg[metric], agg[f"{metric}_std"], metric),
                                    color=gap_colors[gap], linewidth=2.0,
                                    marker="o", markersize=4,
                                    capsize=2.5, elinewidth=1.0, alpha=0.9,
                                    label=(f"{m} {gap} ms" if metric == metrics[0] else None))
                    else:
                        # sekcja B: kolor=model, styl=gap (alpha)
                        alpha = 0.35 + 0.65 * (1 - gap / max(GAP_SIZES_MS or [1]))
                        ax.errorbar(agg["snr_pos"], agg[metric],
                                    yerr=_clip_yerr(agg[metric], agg[f"{metric}_std"], metric),
                                    color=base_color, linewidth=1.7, alpha=alpha,
                                    marker="o", markersize=3,
                                    capsize=2, elinewidth=0.8,
                                    label=(f"{m}" if (metric == metrics[0] and gap == 0)
                                           else None))

        # referencje stałe (REF_CLEAN, REF_CLEAN_HFG): linia per (model, gap=0)
        for m in [REF_CLEAN, REF_CLEAN_HFG]:
            if m not in ref_models:
                continue
            agg = _agg_metric_by_snr(test_df, metric, [m], gap_ms=0)
            if agg.empty:
                continue
            agg["snr_pos"] = agg["snr_bin"].astype(str).map(_bin_position)
            agg = agg[agg["snr_pos"] >= 0].sort_values("snr_pos")
            ax.errorbar(agg["snr_pos"], agg[metric],
                        yerr=_clip_yerr(agg[metric], agg[f"{metric}_std"], metric),
                        alpha=0.9,
                        label=(m if metric == metrics[0] else None),
                        **_model_style(m))

        ax.set_ylabel(ALL_METRICS[metric]["label"])
        ax.grid(True, alpha=0.3)
        _setup_snr_axis(ax)
        _apply_mos_ylim(ax, metric)

    for ax in axes[len(metrics):]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center",
                   ncol=min(len(labels), 4), frameon=False,
                   bbox_to_anchor=(0.5, -0.18))
    fig.suptitle(title, y=1.00)
    fig.tight_layout(rect=(0, 0.18, 1, 0.98))
    _save(fig, out_path)


# =============================================================================
# 8. WYKRESY: METRYKI vs GAP_MS (PRZERWY)
# =============================================================================


def fig_metrics_vs_gap(test_df: pd.DataFrame, models: list[str],
                       metrics: list[str], out_path: Path, title: str) -> None:
    """x = długość przerwy [ms], y = średnia metryka, linia = model."""
    metrics = [m for m in metrics if m in ALL_METRICS]
    rows, cols, figsize = _grid_shape(len(metrics))
    fig, axes = plt.subplots(rows, cols, figsize=figsize, sharex=False)
    axes = np.atleast_1d(axes).ravel()
    ordered = _ordered_models(test_df["model"].unique(), models)

    for ax, metric in zip(axes, metrics):
        for m in ordered:
            sub = test_df[(test_df["model"] == m) &
                          (test_df[metric].notna())][["gap_ms", metric]]
            if sub.empty:
                continue
            grp = sub.groupby("gap_ms")[metric]
            agg = grp.mean().reset_index().sort_values("gap_ms")
            stds = grp.std(ddof=1).reset_index()[metric].values
            counts = grp.count().reset_index()[metric].values.astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                ci95 = 1.96 * np.where(counts > 1, stds / np.sqrt(counts), 0.0)
            agg[f"{metric}_std"] = np.nan_to_num(ci95, nan=0.0)
            ax.errorbar(agg["gap_ms"], agg[metric],
                        yerr=_clip_yerr(agg[metric], agg[f"{metric}_std"], metric),
                        label=m,
                        alpha=0.95,
                        **_model_style(m))
        ax.set_xlabel("Długość przerwy [ms]")
        ax.set_ylabel(ALL_METRICS[metric]["label"])
        ax.set_xticks(GAP_SIZES_MS)
        ax.tick_params(axis="both", which="major", labelbottom=True)
        ax.grid(True, alpha=0.3)
        _apply_mos_ylim(ax, metric)

    for ax in axes[len(metrics):]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center",
                   ncol=min(len(labels), 6), frameon=False,
                   bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(title, y=1.00)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    _save(fig, out_path)


def fig_metrics_vs_gap_per_snr(test_df: pd.DataFrame, models: list[str],
                               metrics: list[str], out_path: Path, title: str) -> None:
    """Tylko dla SEKCJI A (jeden główny model). x=gap, kolor=SNR bin."""
    metrics = [m for m in metrics if m in ALL_METRICS]
    rows, cols, figsize = _grid_shape(len(metrics))
    fig, axes = plt.subplots(rows, cols, figsize=figsize, sharex=False)
    axes = np.atleast_1d(axes).ravel()
    real_models = [m for m in models if m not in {REF_CLEAN, REF_CLEAN_HFG, REF_NOISY}]
    if not real_models:
        return
    main = real_models[0]
    cmap = plt.get_cmap("plasma")
    snr_colors = {lab: cmap(i / max(1, len(SNR_BIN_LABELS) - 1))
                  for i, lab in enumerate(SNR_BIN_LABELS)}

    for ax, metric in zip(axes, metrics):
        sub = test_df[(test_df["model"] == main) & test_df[metric].notna()]
        if sub.empty:
            ax.text(0.5, 0.5, "brak danych", transform=ax.transAxes,
                    ha="center", va="center", color="gray")
            continue
        grp = sub.groupby(["snr_bin", "gap_ms"], observed=True)[metric]
        agg = grp.mean().reset_index()
        _stds = grp.std(ddof=1).reset_index()[metric].values
        _counts = grp.count().reset_index()[metric].values.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            agg[f"{metric}_std"] = np.nan_to_num(
                1.96 * np.where(_counts > 1, _stds / np.sqrt(_counts), 0.0), nan=0.0)
        for lab in SNR_BIN_LABELS:
            ag = agg[agg["snr_bin"].astype(str) == lab].sort_values("gap_ms")
            if ag.empty:
                continue
            ax.errorbar(ag["gap_ms"], ag[metric],
                        yerr=_clip_yerr(ag[metric], ag[f"{metric}_std"], metric),
                        marker="o", markersize=4, linewidth=1.7,
                        color=snr_colors[lab],
                        capsize=2.5, elinewidth=1.0, alpha=0.9,
                        label=(f"SNR {lab} dB" if metric == metrics[0] else None))
        ax.set_xlabel("Długość przerwy [ms]")
        ax.set_ylabel(ALL_METRICS[metric]["label"])
        ax.set_xticks(GAP_SIZES_MS)
        ax.tick_params(axis="both", which="major", labelbottom=True)
        ax.grid(True, alpha=0.3)
        _apply_mos_ylim(ax, metric)

    for ax in axes[len(metrics):]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center",
                   ncol=min(len(labels), 4), frameon=False,
                   bbox_to_anchor=(0.5, -0.06), title=f"Model: {main}")
    fig.suptitle(title, y=1.00)
    fig.tight_layout(rect=(0, 0.07, 1, 0.98))
    _save(fig, out_path)


# =============================================================================
# 9. WYKRESY: WER, BLIND, TRAINING, RANKING
# =============================================================================


def fig_wer(test_wer: pd.DataFrame, clean_wer: pd.DataFrame, noisy_wer: pd.DataFrame,
            models: list[str], out_path: Path, title: str,
            gap_ms: int | None = None,
            clean_wer_per_gap: dict[int, pd.DataFrame] | None = None,
            noisy_wer_per_gap: dict[int, pd.DataFrame] | None = None,
            extra_wer_per_gap: dict[str, dict[int, pd.DataFrame]] | None = None) -> None:
    """WER vs SNR (lewy) i WER vs gap (prawy)."""
    if test_wer.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    ordered = [m for m in models if m in set(test_wer["model"].unique())]

    # Lewy: WER vs SNR dla gap=0
    ax = axes[0]
    if not clean_wer.empty:
        grp = clean_wer.groupby("snr_bin", observed=True)["wer"]
        cw = grp.mean().reset_index()
        _s = grp.std(ddof=1).reset_index()["wer"].values
        _n = grp.count().reset_index()["wer"].values.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            cw["wer_std"] = np.nan_to_num(1.96 * np.where(_n > 1, _s / np.sqrt(_n), 0.0), nan=0.0)
        cw["snr_pos"] = cw["snr_bin"].astype(str).map(_bin_position)
        cw = cw[cw["snr_pos"] >= 0].sort_values("snr_pos")
        ax.errorbar(cw["snr_pos"], cw["wer"],
                    yerr=_clip_yerr(cw["wer"], cw["wer_std"], bounds=(0.0, 1.0)),
                    alpha=0.9,
                    label=REF_CLEAN,
                    **_model_style(REF_CLEAN))
    if not noisy_wer.empty:
        grp = noisy_wer.groupby("snr_bin", observed=True)["wer"]
        nw = grp.mean().reset_index()
        _s = grp.std(ddof=1).reset_index()["wer"].values
        _n = grp.count().reset_index()["wer"].values.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            nw["wer_std"] = np.nan_to_num(1.96 * np.where(_n > 1, _s / np.sqrt(_n), 0.0), nan=0.0)
        nw["snr_pos"] = nw["snr_bin"].astype(str).map(_bin_position)
        nw = nw[nw["snr_pos"] >= 0].sort_values("snr_pos")
        ax.errorbar(nw["snr_pos"], nw["wer"],
                    yerr=_clip_yerr(nw["wer"], nw["wer_std"], bounds=(0.0, 1.0)),
                    alpha=0.9,
                    label=REF_NOISY,
                    **_model_style(REF_NOISY))

    sub0 = test_wer[test_wer["gap_ms"] == 0]
    for m in ordered:
        grp = sub0[sub0["model"] == m].groupby("snr_bin", observed=True)["wer"]
        ag = grp.mean().reset_index()
        if ag.empty:
            continue
        _s = grp.std(ddof=1).reset_index()["wer"].values
        _n = grp.count().reset_index()["wer"].values.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            ag["wer_std"] = np.nan_to_num(1.96 * np.where(_n > 1, _s / np.sqrt(_n), 0.0), nan=0.0)
        ag["snr_pos"] = ag["snr_bin"].astype(str).map(_bin_position)
        ag = ag[ag["snr_pos"] >= 0].sort_values("snr_pos")
        ax.errorbar(ag["snr_pos"], ag["wer"],
                    yerr=_clip_yerr(ag["wer"], ag["wer_std"], bounds=(0.0, 1.0)),
                    alpha=0.95,
                    label=m, **_model_style(m))
    ax.set_title("WER (przerwa = 0 ms)")
    ax.set_ylabel("WER")
    ax.set_ylim(0.0, 1.0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}"))
    _setup_snr_axis(ax)
    ax.grid(True, alpha=0.3)

    # Prawy: WER vs gap_ms
    ax = axes[1]

    def _ref_wer_curve(per_gap: dict[int, pd.DataFrame] | None,
                       fallback: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, float]] = []
        for gap in GAP_SIZES_MS:
            df_g: pd.DataFrame | None = None
            if per_gap is not None and gap in per_gap and not per_gap[gap].empty:
                df_g = per_gap[gap]
            elif gap == 0 and fallback is not None and not fallback.empty:
                df_g = fallback
            if df_g is None or "wer" not in df_g.columns:
                continue
            wer = pd.to_numeric(df_g["wer"], errors="coerce").dropna()
            if wer.empty:
                continue
            n = len(wer)
            ci = 1.96 * float(wer.std(ddof=1)) / (n ** 0.5) if n > 1 else 0.0
            rows.append({"gap_ms": gap, "wer": float(wer.mean()),
                         "wer_std": ci})
        return pd.DataFrame(rows)

    for ref_name, per_gap_df, fb in (
        (REF_CLEAN, clean_wer_per_gap, clean_wer),
        (REF_NOISY, noisy_wer_per_gap, noisy_wer),
    ):
        curve = _ref_wer_curve(per_gap_df, fb)
        if curve.empty:
            continue
        ax.errorbar(curve["gap_ms"], curve["wer"],
                    yerr=_clip_yerr(curve["wer"], curve["wer_std"], bounds=(0.0, 1.0)),
                    alpha=0.9,
                    label=ref_name,
                    **_model_style(ref_name))

    for m in ordered:
        sub = test_wer[test_wer["model"] == m]
        grp = sub.groupby("gap_ms")["wer"]
        ag = grp.mean().reset_index().sort_values("gap_ms")
        if ag.empty:
            continue
        _s = grp.std(ddof=1).reset_index()["wer"].values
        _n = grp.count().reset_index()["wer"].values.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            ag["wer_std"] = np.nan_to_num(1.96 * np.where(_n > 1, _s / np.sqrt(_n), 0.0), nan=0.0)
        ax.errorbar(ag["gap_ms"], ag["wer"],
                    yerr=_clip_yerr(ag["wer"], ag["wer_std"], bounds=(0.0, 1.0)),
                    alpha=0.95,
                    label=m, **_model_style(m))
    # Dodatkowe krzywe (np. MelReGAN na czystym sygnale z przerwami).
    for extra_name, extra_per_gap in (extra_wer_per_gap or {}).items():
        curve = _ref_wer_curve(extra_per_gap, None)
        if curve.empty:
            continue
        ax.errorbar(curve["gap_ms"], curve["wer"],
                    yerr=_clip_yerr(curve["wer"], curve["wer_std"], bounds=(0.0, 1.0)),
                    alpha=0.95,
                    label=extra_name,
                    **_model_style(extra_name))
    ax.set_title("WER vs długość przerwy")
    ax.set_xlabel("Długość przerwy [ms]")
    ax.set_ylabel("WER")
    ax.set_ylim(0.0, 1.0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax.set_xticks(GAP_SIZES_MS)
    ax.grid(True, alpha=0.3)

    # Wspólna legenda pod figurą — żeby nie zasłaniać krzywych.
    handles, labels = axes[1].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[0].get_legend_handles_labels()
    seen: set[str] = set()
    uniq = [(h, l) for h, l in zip(handles, labels)
            if not (l in seen or seen.add(l))]
    if uniq:
        fig.legend([h for h, _ in uniq], [l for _, l in uniq],
                   loc="lower center", ncol=min(len(uniq), 5),
                   frameon=False, bbox_to_anchor=(0.5, -0.04))

    fig.suptitle(title, y=1.00)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    _save(fig, out_path)


def fig_blind(blind: pd.DataFrame, blind_noisy: pd.DataFrame, models: list[str],
              metrics: list[str], out_path: Path, title: str) -> None:
    """Słupki średnich metryk bezreferencyjnych z blind testset (per grupa)."""
    if blind.empty:
        return
    all_df = pd.concat([blind, blind_noisy], ignore_index=True, sort=False) \
        if not blind_noisy.empty else blind
    ordered = [m for m in models if m in set(all_df["model"].unique())]
    if REF_NOISY in set(all_df["model"].unique()) and REF_NOISY not in ordered:
        ordered.append(REF_NOISY)
    # Dedupe
    seen: set[str] = set()
    ordered = [m for m in ordered if not (m in seen or seen.add(m))]

    metrics = [m for m in metrics if m in all_df.columns]
    sub_df = all_df[all_df["model"].isin(ordered)]
    metrics = [m for m in metrics if sub_df[m].notna().any()]
    if not metrics:
        return
    rows, cols, figsize = _grid_shape(len(metrics))
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()
    for ax, metric in zip(axes, metrics):
        grp = (all_df[all_df["model"].isin(ordered)][["model", metric]]
               .dropna().groupby("model")[metric])
        means = grp.mean().reindex(ordered)
        _std_series = grp.std(ddof=1).reindex(ordered)
        _n_series = grp.count().reindex(ordered).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            ci_arr = 1.96 * np.where(_n_series.values > 1,
                                     _std_series.values / np.sqrt(_n_series.values), 0.0)
        stds = pd.Series(np.nan_to_num(ci_arr, nan=0.0), index=means.index)
        colors = [MODEL_COLORS.get(m, "#444") for m in means.index]
        yerr = _clip_yerr(means.values, stds.values, metric)
        bar_bottom = -0.5 if metric in PESQ_METRICS else 0
        ax.bar(range(len(means)), means.values - bar_bottom, color=colors,
               bottom=bar_bottom,
               yerr=yerr, capsize=4,
               error_kw={"elinewidth": 1.2, "alpha": 0.85})
        ax.set_xticks(range(len(means)))
        ax.set_xticklabels(means.index, rotation=35, ha="right")
        ax.set_xlabel("")
        ax.set_ylabel(ALL_METRICS[metric]["label"])
        ax.tick_params(axis="y", labelsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        _apply_mos_ylim(ax, metric)
    for ax in axes[len(metrics):]:
        ax.axis("off")
    fig.suptitle(title, y=1.00)
    fig.tight_layout()
    _save(fig, out_path)


def _training_by_epoch(training: pd.DataFrame) -> pd.DataFrame:
    if training.empty or "epoch" not in training.columns:
        return pd.DataFrame()
    df = (training.dropna(subset=["epoch"])
                  .groupby("epoch")
                  .mean(numeric_only=True)
                  .reset_index()
                  .sort_values("epoch"))
    return df


def _plot_loss_series(ax, x, y, color: str, label: str) -> None:
    x = np.asarray(x); y = np.asarray(y)
    m = ~np.isnan(y)
    if not m.any():
        return
    ax.plot(x[m], y[m], color=color, linewidth=2.0, label=label)


def fig_training_components(training: pd.DataFrame, out_path: Path,
                            title: str) -> None:
    df = _training_by_epoch(training)
    if df.empty:
        return
    fig, axes = plt.subplots(
        2, 2, figsize=(20, 13),
        gridspec_kw={"hspace": 0.45, "wspace": 0.28},
    )
    axes = axes.ravel()
    epochs = df["epoch"].to_numpy()

    panels = [
        ("g_mag", "Strata magnitudy widma"),
        ("g_sc",  "Strata zbieżności widmowej"),
        ("__d_g_gan",
         "Strata dyskryminatora i strata adwersarialna generatora"),
        ("g_fm",  "Strata dopasowania cech"),
    ]

    for ax, (key, label) in zip(axes, panels):
        if key == "__d_g_gan":
            available = [c for c in ("d_loss", "g_gan") if c in df.columns
                         and df[c].notna().any()]
            if not available:
                ax.set_title(label)
                ax.text(0.5, 0.5, "brak danych", transform=ax.transAxes,
                        ha="center")
                continue
            series = {
                "d_loss": ("#C0392B", "Strata dyskryminatora"),
                "g_gan":  ("#2980B9", "Strata adwersarialna generatora"),
            }
            for col in available:
                color, name = series[col]
                _plot_loss_series(ax, epochs, df[col].to_numpy(),
                                  color, name)
            ax.set_ylabel("Wartość straty")
        else:
            if key not in df.columns or not df[key].notna().any():
                ax.set_title(label)
                ax.text(0.5, 0.5, "brak danych", transform=ax.transAxes,
                        ha="center")
                continue
            _plot_loss_series(ax, epochs, df[key].to_numpy(),
                              "#2C3E50", label)
            ax.set_ylabel(label)

        ax.set_title(label)
        ax.set_xlabel("Epoka")
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle(title, y=0.995)
    fig.subplots_adjust(top=0.92, bottom=0.08, left=0.07, right=0.97)
    _save(fig, out_path)


def fig_training_total(training: pd.DataFrame, out_path: Path,
                       title: str) -> None:
    df = _training_by_epoch(training)
    if df.empty:
        return
    panels = [
        ("g_total",  "#C0392B", "Łączna strata generatora"),
        ("val_loss", "#1E8449", "Strata walidacyjna"),
    ]
    panels = [p for p in panels if p[0] in df.columns
              and df[p[0]].notna().any()]
    if not panels:
        return
    fig, axes = plt.subplots(
        1, 2, figsize=(20, 8),
        gridspec_kw={"wspace": 0.22},
    )
    axes = np.atleast_1d(axes).ravel()
    epochs = df["epoch"].to_numpy()

    for ax, (col, color, label) in zip(axes, panels):
        _plot_loss_series(ax, epochs, df[col].to_numpy(), color, label)
        ax.set_title(label)
        ax.set_xlabel("Epoka")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        ax.legend()
    for ax in axes[len(panels):]:
        ax.axis("off")

    fig.suptitle(title, y=0.995)
    fig.subplots_adjust(top=0.88, bottom=0.12, left=0.06, right=0.97)
    _save(fig, out_path)


# Wydajność obliczeniowa: RTF + liczba parametrów per model (spójne z tab:porownanie_perf).
# Dla MelReGAN podano wartości pełnej ścieżki inferencji (generator + wokoder HiFi-GAN).
_PERF_STATS: dict[str, dict[str, float]] = {
    "MelReGAN":   {"rtf": 0.0017, "params_m": 25.19},
    "SGMSE+":     {"rtf": 4.1794, "params_m": 65.59},
    "CDiffuSE":   {"rtf": 0.3491, "params_m": 4.28},
    "CleanUNet":  {"rtf": 0.0016, "params_m": 46.07},
    "ConvTasNet": {"rtf": 0.0017, "params_m": 5.00},
    "MetricGAN+": {"rtf": 0.0029, "params_m": 1.90},
    "HiFiGAN":    {"rtf": 0.0009, "params_m": 13.94},
    "RVAE":       {"rtf": 4.0604, "params_m": 1.03},
}


def fig_ranking(test_df: pd.DataFrame, blind_df: pd.DataFrame,
                test_wer: pd.DataFrame, models: list[str],
                out_path: Path, title: str) -> None:
    """Heatmapa rankingu: model x metryka.
    Kolumny: metryki testowe (gap=0), metryki ślepe, wydajność.
    Wartości = ranga (1 = najlepiej, n = najgorzej) per metryka.
    Ostatnia kolumna 'Suma' = suma rang w~rzędzie."""
    real = [m for m in models if m not in {REF_CLEAN, REF_CLEAN_HFG, REF_NOISY}]
    if not real:
        return

    # Zbiór testowy (gap=0)
    test_g0 = test_df[test_df["gap_ms"] == 0]
    test_means = (test_g0[test_g0["model"].isin(real)]
                  .groupby("model").mean(numeric_only=True))

    # Zbiór ślepy
    if not blind_df.empty:
        blind_means = (blind_df[blind_df["model"].isin(real)]
                       .groupby("model").mean(numeric_only=True))
    else:
        blind_means = pd.DataFrame(index=real)

    # WER testowe (gap=0)
    if not test_wer.empty:
        wer_g0 = test_wer[test_wer["gap_ms"] == 0]
        wer_means = (wer_g0[wer_g0["model"].isin(real)]
                     .groupby("model")["wer"].mean())
    else:
        wer_means = pd.Series(dtype=float)

    def _rank(series: pd.Series, higher_better: bool) -> pd.Series:
        return series.rank(ascending=not higher_better, method="min")

    # Metryki testowe: intruzyjne + bezreferencyjne + WER
    test_intr = [("tm_pesq", "PESQ"), ("tm_stoi", "STOI"),
                 ("tm_estoi", "ESTOI"), ("tm_si_sdr", "SI-SDR")]
    test_nintr = [("tm_dnsmos_p808_mos", "DNSMOS P.808"),
                  ("tm_dnsmos_mos_sig",  "DNSMOS SIG"),
                  ("tm_dnsmos_mos_bak",  "DNSMOS BAK"),
                  ("tm_dnsmos_mos_ovr",  "DNSMOS OVRL"),
                  ("squim_pesq",         "SQUIM PESQ"),
                  ("squim_stoi",         "SQUIM STOI"),
                  ("squim_si_sdr",       "SQUIM SI-SDR"),
                  ("squim_mos",          "SQUIM MOS")]
    # Ślepy: tylko bezreferencyjne (brak referencji)
    blind_nintr = [("tm_dnsmos_p808_mos", "DNSMOS P.808"),
                   ("tm_dnsmos_mos_sig",  "DNSMOS SIG"),
                   ("tm_dnsmos_mos_bak",  "DNSMOS BAK"),
                   ("tm_dnsmos_mos_ovr",  "DNSMOS OVRL"),
                   ("squim_pesq",         "SQUIM PESQ"),
                   ("squim_stoi",         "SQUIM STOI"),
                   ("squim_si_sdr",       "SQUIM SI-SDR"),
                   ("squim_mos",          "SQUIM MOS")]

    ranks = pd.DataFrame(index=real)

    for col, label in test_intr + test_nintr:
        if col in test_means.columns:
            ranks[label] = _rank(test_means[col], True).reindex(real)
    if not wer_means.empty:
        ranks["WER"] = _rank(wer_means, higher_better=False).reindex(real)

    for col, label in blind_nintr:
        if not blind_means.empty and col in blind_means.columns:
            ranks[f"{label} (B)"] = _rank(blind_means[col], True).reindex(real)

    # Wydajność
    rtf_series = pd.Series({m: _PERF_STATS[m]["rtf"]
                            for m in real if m in _PERF_STATS})
    params_series = pd.Series({m: _PERF_STATS[m]["params_m"]
                               for m in real if m in _PERF_STATS})
    if not rtf_series.empty:
        ranks["RTF"]       = _rank(rtf_series,    higher_better=False).reindex(real)
        ranks["Parametry"] = _rank(params_series, higher_better=False).reindex(real)

    # Suma rang per rząd
    ranks["Suma"] = ranks.sum(axis=1, skipna=True)

    # Sortowanie od najniższej sumy
    ranks = ranks.sort_values("Suma")

    n_cols = len(ranks.columns)
    ranks_no_sum = ranks.drop(columns=["Suma"])
    n_models = len(ranks_no_sum)
    from matplotlib.colors import ListedColormap
    fig, (ax, ax_sum) = plt.subplots(
        1, 2, figsize=(1.2 + 0.55 * n_cols, 0.6 * len(ranks) + 1.0),
        gridspec_kw={"width_ratios": [n_cols - 1, 1], "wspace": 0.02},
    )
    # Główna heatmapa: rangi 1..N per metryka. Skala kolorów przypięta
    # do faktycznego zakresu rang -- bez tego kolumna "Suma" (55-167)
    # dominowała skalę i wszystkie rangi wychodziły podobnie zielone.
    sns.heatmap(ranks_no_sum, annot=True, fmt=".0f", cmap="RdYlGn_r",
                vmin=1, vmax=n_models,
                cbar=False, ax=ax,
                linewidths=0.4, linecolor="white",
                annot_kws={"fontsize": 12})
    ax.set_xticklabels(ranks_no_sum.columns, rotation=45, ha="right")
    ax.set_yticklabels(ranks_no_sum.index, rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    # Kolumna "Suma" -- bez kolorów, sam znacznik liczbowy (agregat rang,
    # nie ranga per metryka).
    sums = ranks[["Suma"]]
    sns.heatmap(sums, annot=True, fmt=".0f",
                cmap=ListedColormap(["#f6f6f6"]),
                cbar=False, ax=ax_sum,
                linewidths=0.4, linecolor="white",
                annot_kws={"fontsize": 12, "color": "black"})
    ax_sum.set_xticklabels(["Suma"], rotation=45, ha="right")
    ax_sum.set_yticklabels([])
    ax_sum.set_xlabel("")
    ax_sum.set_ylabel("")
    ax_sum.tick_params(left=False)
    # Pionowe linie oddzielające bloki: test | blind | perf (w~głównej heatmapie)
    n_test = sum(1 for c in ranks_no_sum.columns if not c.endswith(" (B)")
                 and c not in {"RTF", "Parametry"})
    n_blind = sum(1 for c in ranks_no_sum.columns if c.endswith(" (B)"))
    n_perf = sum(1 for c in ranks_no_sum.columns if c in {"RTF", "Parametry"})
    boundaries = []
    if n_test:
        boundaries.append(n_test)
    if n_blind:
        boundaries.append(n_test + n_blind)
    if n_perf:
        boundaries.append(n_test + n_blind + n_perf)
    for b in boundaries:
        ax.axvline(b, color="black", linewidth=1.8)
    fig.tight_layout()
    _save(fig, out_path)


# =============================================================================
# 10. GENERATORY SEKCJI
# =============================================================================


def generate_section_a(data: DataBundle, out_dir: Path) -> None:
    print(f"\n=== Rozdział A: zdolność rekonstrukcji MelReGAN — {out_dir} ===")
    bundle = _filter_bundle_for_section(data, SECTION_A_MODELS)
    _ensure_dir(out_dir)
    no_gaps = _ensure_dir(out_dir / "bez_przerw")
    przerwy = _ensure_dir(out_dir / "przerwy")

    for i, grp in enumerate(METRIC_GROUPS, start=1):
        key = grp["key"]
        glabel = grp["label"]
        fig_metrics_vs_snr_no_gaps(
            bundle.test_metrics, SECTION_A_MODELS, grp["metrics"],
            no_gaps / f"metryki_vs_snr_{key}.png",
            f"A.1.{i} {glabel} — MelReGAN vs SNR (przerwa = 0 ms)",
        )
        fig_metrics_vs_snr_per_gap(
            bundle.test_metrics, SECTION_A_MODELS, grp["metrics"],
            przerwy / f"metryki_vs_snr_per_gap_{key}.png",
            f"A.2.{i} {glabel} — vs SNR dla różnych długości przerw",
        )
        fig_metrics_vs_gap(
            bundle.test_metrics, SECTION_A_MODELS, grp["metrics"],
            przerwy / f"metryki_vs_gap_{key}.png",
            f"A.3.{i} {glabel} — vs długość przerwy (uśrednione po SNR)",
        )
        fig_metrics_vs_gap_per_snr(
            bundle.test_metrics, SECTION_A_MODELS, grp["metrics"],
            przerwy / f"metryki_vs_gap_per_snr_{key}.png",
            f"A.4.{i} {glabel} — vs długość przerwy z podziałem na SNR",
        )

    fig_wer(bundle.test_wer, bundle.clean_wer, bundle.noisy_wer,
            SECTION_A_MODELS, out_dir / "wer.png",
            "A.5. WER (rozpoznawanie mowy)",
            clean_wer_per_gap=bundle.clean_wer_per_gap,
            noisy_wer_per_gap=bundle.noisy_wer_per_gap,
            extra_wer_per_gap={REF_MEL_CLEAN: bundle.mgr_clean_wer_per_gap})
    for grp in METRIC_GROUPS:
        if grp["key"] == "intruzyjne":
            continue   # blind set: brak referencji → brak metryk intruzyjnych
        fig_blind(bundle.blind, bundle.blind_noisy,
                  SECTION_A_MODELS, grp["metrics"],
                  out_dir / f"blind_{grp['key']}.png",
                  f"A.6 Ślepy zbiór testowy — {grp['label']}")
    fig_training_components(
        bundle.training,
        out_dir / "krzywe_uczenia_skladowe.png",
        "A.7.1 Krzywe uczenia MelReGAN — składowe straty",
    )
    fig_training_total(
        bundle.training,
        out_dir / "krzywe_uczenia_total.png",
        "A.7.2 Krzywe uczenia MelReGAN — strata całkowita i walidacyjna",
    )


def generate_section_b(data: DataBundle, out_dir: Path) -> None:
    print(f"\n=== Rozdział B: porównanie z innymi modelami — {out_dir} ===")
    bundle = _filter_bundle_for_section(data, SECTION_B_MODELS)
    _ensure_dir(out_dir)
    no_gaps = _ensure_dir(out_dir / "bez_przerw")
    przerwy = _ensure_dir(out_dir / "przerwy")

    for i, grp in enumerate(METRIC_GROUPS, start=1):
        key = grp["key"]
        glabel = grp["label"]
        fig_metrics_vs_snr_no_gaps(
            bundle.test_metrics, SECTION_B_MODELS, grp["metrics"],
            no_gaps / f"metryki_vs_snr_{key}.png",
            f"B.1.{i} {glabel} — porównanie modeli vs SNR (przerwa = 0 ms)",
        )
        fig_metrics_vs_snr_per_gap(
            bundle.test_metrics, SECTION_B_MODELS, grp["metrics"],
            przerwy / f"metryki_vs_snr_per_gap_{key}.png",
            f"B.2.{i} {glabel} — porównanie modeli vs SNR (różne przerwy)",
        )
        fig_metrics_vs_gap(
            bundle.test_metrics, SECTION_B_MODELS, grp["metrics"],
            przerwy / f"metryki_vs_gap_{key}.png",
            f"B.3.{i} {glabel} — porównanie modeli vs długość przerwy",
        )

    fig_wer(bundle.test_wer, bundle.clean_wer, bundle.noisy_wer,
            SECTION_B_MODELS, out_dir / "wer.png",
            "B.4. Porównanie modeli — WER",
            clean_wer_per_gap=bundle.clean_wer_per_gap,
            noisy_wer_per_gap=bundle.noisy_wer_per_gap)
    for grp in METRIC_GROUPS:
        if grp["key"] == "intruzyjne":
            continue
        fig_blind(bundle.blind, bundle.blind_noisy,
                  SECTION_B_MODELS, grp["metrics"],
                  out_dir / f"blind_{grp['key']}.png",
                  f"B.5 Porównanie modeli — ślepy zbiór testowy — {grp['label']}")
    fig_ranking(bundle.test_metrics, bundle.blind, bundle.test_wer,
                SECTION_B_MODELS, out_dir / "ranking.png",
                "B.6. Ranking modeli — jakość, zrozumiałość, wydajność (ranga 1 = najlepiej)")


# =============================================================================
# 11. MAIN
# =============================================================================


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Generuje wykresy z 'results' do pracy magisterskiej.",
    )
    parser.add_argument("--input-dir", type=Path,
                        default=repo_root / "results")
    parser.add_argument("--output-dir", type=Path,
                        default=repo_root / "figures" / "results")
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not input_dir.is_dir():
        raise SystemExit(f"Katalog wejściowy nie istnieje: {input_dir}")

    # Wczyść stare wykresy
    _wipe_dir(output_dir)

    sns.set_theme(style="whitegrid", context="paper")
    # Rozmiary fontów dobrane pod druk pracy magisterskiej na A4 — duże, bez bold.
    plt.rcParams.update({
        "font.size":             18,
        "axes.titlesize":        22,
        "axes.labelsize":        20,
        "xtick.labelsize":       17,
        "ytick.labelsize":       17,
        "legend.fontsize":       18,
        "legend.title_fontsize": 19,
        "figure.titlesize":      26,
        "lines.linewidth":       2.4,
        "lines.markersize":      6,
        "savefig.bbox":          "tight",
    })

    data = load_all(input_dir)
    _inject_reference_models(data)

    generate_section_a(data, output_dir / "rozdzial_a_zdolnosc")
    generate_section_b(data, output_dir / "rozdzial_b_porownanie")

    print(f"\nWykresy zapisano w: {output_dir}")


if __name__ == "__main__":
    main()
