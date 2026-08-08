#!/usr/bin/env python3
# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Per-model performance summary (processing time / RTF).

Reads manifests from ``results_performance/<model>/_enhancement_manifest-<gap>ms.csv``
and computes statistics (mean, median, std, min, max, percentiles) for
``real_time_factor`` and ``evaluation_time_seconds``.

Outputs:
  - figures/performance/performance_summary_overall.csv   (one row per model)
  - figures/performance/performance_summary_per_gap.csv    (model x gap)
  - figures/performance/performance_summary.md             (Markdown tables)
  - figures/performance/rtf_per_model.png                  (RTF bar chart)
  - figures/performance/rtf_boxplot.png                    (RTF distribution)
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PERF_DIR = ROOT / "results_performance"
OUT_DIR = ROOT / "figures" / "performance"

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from _catalog import MODEL_COLORS, MY_MODEL, PERF_LABEL as MODEL_LABELS

METRICS = {
    "real_time_factor": "RTF",
    "evaluation_time_seconds": "Czas [s]",
}


def bold_my_model(ax, name: str = MY_MODEL) -> None:
    """Pogrubia etykietę osi X odpowiadającą modelowi autorskiemu."""
    for lab in ax.get_xticklabels():
        if lab.get_text() == name:
            lab.set_fontweight("bold")

GAP_RE = re.compile(r"-(\d+)\s*ms", re.IGNORECASE)


def parse_gap(filename: str) -> int | None:
    m = GAP_RE.search(filename)
    return int(m.group(1)) if m else None


def load_all() -> pd.DataFrame:
    rows = []
    for model_dir in sorted(p for p in PERF_DIR.iterdir() if p.is_dir()):
        model = model_dir.name
        for csv_path in sorted(model_dir.glob("_enhancement_manifest-*.csv")):
            gap = parse_gap(csv_path.name)
            try:
                df = pd.read_csv(csv_path)
            except Exception as exc:  # noqa: BLE001
                print(f"[POMIJAM] {csv_path.name}: {exc}")
                continue
            df = df.copy()
            df["model"] = model
            df["gap_ms"] = gap
            rows.append(df)
    if not rows:
        raise SystemExit(f"Nie znaleziono manifestów w {PERF_DIR}")
    data = pd.concat(rows, ignore_index=True)
    # Oczyść metryki numeryczne
    for col in METRICS:
        data[col] = pd.to_numeric(data.get(col), errors="coerce")
    return data


def describe(series: pd.Series) -> dict:
    s = series.dropna()
    if s.empty:
        return {k: np.nan for k in
                ["n", "srednia", "mediana", "odch_std", "min", "max", "p25", "p75", "p95"]}
    return {
        "n": int(s.size),
        "srednia": s.mean(),
        "mediana": s.median(),
        "odch_std": s.std(ddof=1) if s.size > 1 else 0.0,
        "min": s.min(),
        "max": s.max(),
        "p25": s.quantile(0.25),
        "p75": s.quantile(0.75),
        "p95": s.quantile(0.95),
    }


def build_summary(data: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    out_rows = []
    for keys, grp in data.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        for metric, mlabel in METRICS.items():
            stats = describe(grp[metric])
            row = dict(base)
            row["metryka"] = mlabel
            row.update(stats)
            out_rows.append(row)
    res = pd.DataFrame(out_rows)
    if "model" in res.columns:
        res["model"] = res["model"].map(lambda m: MODEL_LABELS.get(m, m))
    return res


def fmt(v, prec=4):
    if pd.isna(v):
        return "—"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{v:.{prec}f}"


def to_markdown(overall: pd.DataFrame, per_gap: pd.DataFrame) -> str:
    lines: list[str] = []
    lines.append("# Zestawienie wydajności modeli\n")
    lines.append(
        "Dane źródłowe: `results_performance/<model>/_enhancement_manifest-*.csv`. "
        "RTF (real-time factor) = czas przetwarzania / długość nagrania "
        "(RTF < 1 oznacza działanie szybsze niż czas rzeczywisty).\n"
    )

    for metric_label in METRICS.values():
        sub = overall[overall["metryka"] == metric_label].copy()
        sub = sub.sort_values("srednia")
        lines.append(f"\n## {metric_label} — zestawienie zbiorcze (wszystkie przerwy)\n")
        lines.append("| Model | n | Średnia | Mediana | Odch. std | Min | Max | P25 | P75 | P95 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['model']} | {fmt(r['n'])} | {fmt(r['srednia'])} | {fmt(r['mediana'])} "
                f"| {fmt(r['odch_std'])} | {fmt(r['min'])} | {fmt(r['max'])} "
                f"| {fmt(r['p25'])} | {fmt(r['p75'])} | {fmt(r['p95'])} |"
            )

    # Tabela przekrojowa: średni RTF model x gap
    lines.append("\n## Średni RTF w podziale na długość przerwy (gap)\n")
    rtf = per_gap[per_gap["metryka"] == "RTF"].copy()
    pivot = rtf.pivot_table(index="model", columns="gap_ms", values="srednia")
    pivot = pivot.sort_index(axis=1)
    gap_cols = list(pivot.columns)
    header = "| Model | " + " | ".join(f"{int(g)} ms" for g in gap_cols) + " |"
    sep = "|---|" + "---:|" * len(gap_cols)
    lines.append(header)
    lines.append(sep)
    for model, row in pivot.iterrows():
        cells = " | ".join(fmt(row[g]) for g in gap_cols)
        lines.append(f"| {model} | {cells} |")

    lines.append("")
    return "\n".join(lines)


def make_plots(data: pd.DataFrame, overall: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 130, "font.size": 10})

    rtf_overall = overall[overall["metryka"] == "RTF"].sort_values("srednia")
    models = rtf_overall["model"].tolist()
    means = rtf_overall["srednia"].tolist()
    stds = rtf_overall["odch_std"].tolist()

    # 1) Wykres słupkowy: średni RTF z odchyleniem standardowym
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [MODEL_COLORS.get(m, "#888888") for m in models]
    bars = ax.bar(models, means, yerr=stds, capsize=4, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(1.0, color="red", ls="--", lw=1, label="RTF = 1 (czas rzeczywisty)")
    ax.set_ylabel("Średni RTF (± odch. std)")
    ax.set_title("Wydajność modeli — średni współczynnik czasu rzeczywistego (RTF)")
    ax.set_yscale("log")
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{m:.3f}",
                ha="center", va="bottom", fontsize=8)
    ax.legend()
    plt.xticks(rotation=20, ha="right")
    bold_my_model(ax)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "rtf_per_model.png")
    plt.close(fig)

    # 2) Boxplot rozrzutu RTF per model
    label_map = {m: MODEL_LABELS.get(m, m) for m in data["model"].unique()}
    order = [k for k, _ in sorted(label_map.items(),
             key=lambda kv: data.loc[data["model"] == kv[0], "real_time_factor"].median())]
    box_data = [data.loc[data["model"] == m, "real_time_factor"].dropna().values for m in order]
    fig, ax = plt.subplots(figsize=(9, 5))
    bp = ax.boxplot(box_data, tick_labels=[label_map[m] for m in order], showfliers=False,
                    patch_artist=True, medianprops=dict(color="black"))
    for patch, color in zip(bp["boxes"], [MODEL_COLORS.get(label_map[m], "#888888") for m in order]):
        patch.set_facecolor(color)
    ax.axhline(1.0, color="red", ls="--", lw=1, label="RTF = 1")
    ax.set_ylabel("RTF")
    ax.set_yscale("log")
    ax.set_title("Rozkład RTF na model (wykres pudełkowy, bez wartości odstających)")
    ax.legend()
    plt.xticks(rotation=20, ha="right")
    bold_my_model(ax)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "rtf_boxplot.png")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all()
    print(f"Wczytano {len(data)} rekordów z {data['model'].nunique()} modeli.")

    overall = build_summary(data, ["model"])
    per_gap = build_summary(data, ["model", "gap_ms"])

    overall_csv = OUT_DIR / "performance_summary_overall.csv"
    per_gap_csv = OUT_DIR / "performance_summary_per_gap.csv"
    overall.to_csv(overall_csv, index=False)
    per_gap.to_csv(per_gap_csv, index=False)

    md = to_markdown(overall, per_gap)
    (OUT_DIR / "performance_summary.md").write_text(md, encoding="utf-8")

    make_plots(data, overall)

    print(f"Zapisano:\n  {overall_csv}\n  {per_gap_csv}\n  "
          f"{OUT_DIR / 'performance_summary.md'}\n  "
          f"{OUT_DIR / 'rtf_per_model.png'}\n  {OUT_DIR / 'rtf_boxplot.png'}")
    print("\n=== Podgląd: zbiorcze RTF ===")
    print(overall[overall["metryka"] == "RTF"]
          .sort_values("srednia")[["model", "n", "srednia", "mediana", "odch_std", "min", "max"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
