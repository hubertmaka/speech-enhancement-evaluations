# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Compute all metrics used in the thesis chapter 4 + dump raw results.

Reads per-model CSVs from ``results/`` and per-model performance manifests
from ``results_performance/`` and produces one directory per aggregation
level with mean ± 95% CI values. Output is written to ``results_aggregated/``.

Output structure:
    results_aggregated/
        baseline_mean_ci.csv                        # all models × 6 metrics, gap=0
        gap_dnsmos_mean_ci.csv                      # all models × 6 gaps, DNSMOS P.808
        gap_wer_mean_ci.csv                         # all models × 6 gaps, WER
        blind_mean_ci.csv                           # all models × 5 metrics, blind
        perf_mean_ci.csv                            # all models × RTF, eval_time
        melregan_baseline_mean_ci.csv               # MelReGAN vs_clean/vs_hfg/noisy/hfg
        melregan_gap_mean_ci.csv                    # MelReGAN metrics vs gap
        melregan_blind_mean_ci.csv                  # MelReGAN blind vs noisy
        categories_emocja_{metric}_mean_ci.csv     # 5 metrics × 23 emotions × 9 models
        categories_styl_{metric}_mean_ci.csv       # 5 metrics × 8 styles × 9 models
        tex_snippets/                               # LaTeX rows ready to paste
            baseline.tex
            gap_dnsmos.tex
            gap_wer.tex
            blind.tex
            perf.tex
            melregan_baseline.tex
            melregan_gap.tex
            melregan_blind.tex
            cat_emo_{pesq,stoi,dnsmos,squim_mos,wer}.tex
            cat_styl_{pesq,stoi,dnsmos,squim_mos,wer}.tex
        summary.md                                  # human-readable summary
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PERF = ROOT / "results_performance"
CAT_CSV = ROOT / "test_categories.csv"
OUT = ROOT / "results_aggregated"
TEX_OUT = OUT / "tex_snippets"

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from _catalog import (
    EMO_ORDER, EMO_PL, GAPS, MODELS,
    NOISY_BLIND_BASE, NOISY_TEST_BASE,
    PERF_LABEL, STYLE_ORDER, STYLE_PL,
)

# ---------------------------------------------------------------------------
# Core stats helpers
# ---------------------------------------------------------------------------


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stats(values: list[float]) -> dict:
    """Return dict with n, mean, sd, ci95 for list of floats (skips NaN)."""
    xs = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(xs)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95": None}
    m = sum(xs) / n
    if n < 2:
        return {"n": n, "mean": m, "sd": 0.0, "ci95": 0.0}
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    sd = math.sqrt(var)
    return {"n": n, "mean": m, "sd": sd, "ci95": 1.96 * sd / math.sqrt(n)}


def extract_column(rows: list[dict], col: str) -> list[float]:
    out: list[float] = []
    for r in rows:
        if r.get("status") in ("summary", "error"):
            continue
        raw = r.get(col, "")
        if raw in ("", "NaN", None):
            continue
        try:
            f = float(raw)
            if not math.isnan(f):
                out.append(f)
        except (TypeError, ValueError):
            pass
    return out


def _get_intrusive_col(label: str, base_col: str) -> str:
    """MelReGAN reports vs_hfg for intrusive metrics; others report vs_clean."""
    if label == "MelReGAN" and base_col in {"tm_pesq", "tm_stoi", "tm_estoi", "tm_si_sdr"}:
        return f"{base_col}_vs_hfg"
    return base_col


# ---------------------------------------------------------------------------
# Aggregation building blocks
# ---------------------------------------------------------------------------


def load_test_metrics(basename: str, gap: int) -> list[dict]:
    suffix = "" if gap == 0 else f"-{gap}ms"
    return load_csv(RESULTS / f"{basename}{suffix}.csv")


def load_test_wer(basename: str, gap: int) -> list[dict]:
    suffix = "" if gap == 0 else f"-{gap}ms"
    return load_csv(RESULTS / f"{basename}{suffix}.csv")


def load_blind_metrics(basename: str) -> list[dict]:
    return load_csv(RESULTS / f"{basename}.csv")


# ---------------------------------------------------------------------------
# 1) Baseline table (gap=0) — PESQ, STOI, ESTOI, SI-SDR, DNSMOS, SQUIM MOS
# ---------------------------------------------------------------------------


BASELINE_METRICS = [
    ("PESQ",         "tm_pesq"),
    ("STOI",         "tm_stoi"),
    ("ESTOI",        "tm_estoi"),
    ("SI-SDR [dB]",  "tm_si_sdr"),
    ("DNSMOS P.808", "tm_dnsmos_p808_mos"),
    ("SQUIM MOS",    "squim_mos"),
]


def compute_baseline() -> list[dict]:
    out: list[dict] = []
    # noisy reference (from noisy_metrics.csv)
    noisy_rows = load_csv(RESULTS / f"{NOISY_TEST_BASE}.csv")
    for label_metric, col in BASELINE_METRICS:
        s = stats(extract_column(noisy_rows, col))
        out.append({"model": "X_noisy", "metric": label_metric, **s})
    for label, (base, _, _) in MODELS.items():
        rows = load_test_metrics(base, 0)
        for label_metric, col in BASELINE_METRICS:
            actual_col = _get_intrusive_col(label, col)
            s = stats(extract_column(rows, actual_col))
            out.append({"model": label, "metric": label_metric,
                        "column_used": actual_col, **s})
    return out


# ---------------------------------------------------------------------------
# 2) DNSMOS P.808 per gap (test)
# ---------------------------------------------------------------------------


def compute_gap_dnsmos() -> list[dict]:
    out: list[dict] = []
    for gap in GAPS:
        noisy_rows = load_csv(RESULTS / (f"{NOISY_TEST_BASE}.csv" if gap == 0
                                         else f"{NOISY_TEST_BASE}-{gap}ms.csv"))
        s = stats(extract_column(noisy_rows, "tm_dnsmos_p808_mos"))
        out.append({"model": "X_noisy", "gap_ms": gap, **s})
    for label, (base, _, _) in MODELS.items():
        for gap in GAPS:
            rows = load_test_metrics(base, gap)
            s = stats(extract_column(rows, "tm_dnsmos_p808_mos"))
            out.append({"model": label, "gap_ms": gap, **s})
    return out


# ---------------------------------------------------------------------------
# 3) WER per gap
# ---------------------------------------------------------------------------


def compute_gap_wer() -> list[dict]:
    out: list[dict] = []
    # clean granica (from clean_wer{-Xms}.csv)
    for gap in GAPS:
        p = RESULTS / (f"clean_wer.csv" if gap == 0 else f"clean_wer-{gap}ms.csv")
        rows = load_csv(p)
        s = stats(extract_column(rows, "wer"))
        out.append({"model": "clean_granica", "gap_ms": gap, **s})
    for gap in GAPS:
        p = RESULTS / (f"noisy_wer.csv" if gap == 0 else f"noisy_wer-{gap}ms.csv")
        rows = load_csv(p)
        s = stats(extract_column(rows, "wer"))
        out.append({"model": "X_noisy", "gap_ms": gap, **s})
    for label, (_, wer_base, _) in MODELS.items():
        for gap in GAPS:
            rows = load_test_wer(wer_base, gap)
            s = stats(extract_column(rows, "wer"))
            out.append({"model": label, "gap_ms": gap, **s})
    return out


# ---------------------------------------------------------------------------
# 4) Blind — DNSMOS P.808, OVRL, SQUIM PESQ/SI-SDR/MOS
# ---------------------------------------------------------------------------


BLIND_METRICS = [
    ("DNSMOS P.808",  "tm_dnsmos_p808_mos"),
    ("DNSMOS OVRL",   "tm_dnsmos_mos_ovr"),
    ("SQUIM PESQ",    "squim_pesq"),
    ("SQUIM SI-SDR",  "squim_si_sdr"),
    ("SQUIM MOS",     "squim_mos"),
]


def compute_blind() -> list[dict]:
    out: list[dict] = []
    noisy_rows = load_blind_metrics(NOISY_BLIND_BASE)
    for label_metric, col in BLIND_METRICS:
        s = stats(extract_column(noisy_rows, col))
        out.append({"model": "X_noisy", "metric": label_metric, **s})
    for label, (_, _, blind_base) in MODELS.items():
        rows = load_blind_metrics(blind_base)
        for label_metric, col in BLIND_METRICS:
            s = stats(extract_column(rows, col))
            out.append({"model": label, "metric": label_metric, **s})
    return out


# ---------------------------------------------------------------------------
# 5) Performance — RTF, eval time (from _enhancement_manifest-*.csv)
# ---------------------------------------------------------------------------


def compute_perf() -> list[dict]:
    out: list[dict] = []
    for model_dir in sorted(p for p in PERF.iterdir() if p.is_dir()):
        model_key = model_dir.name
        label = PERF_LABEL.get(model_key, model_key)
        rtf_vals: list[float] = []
        time_vals: list[float] = []
        for man in sorted(model_dir.glob("_enhancement_manifest-*.csv")):
            for r in load_csv(man):
                for k, dst in (("real_time_factor", rtf_vals),
                               ("evaluation_time_seconds", time_vals)):
                    v = r.get(k, "")
                    try:
                        f = float(v)
                        if not math.isnan(f):
                            dst.append(f)
                    except (TypeError, ValueError):
                        pass
        s_rtf = stats(rtf_vals)
        s_t = stats(time_vals)
        out.append({"model": label, "metric": "RTF", **s_rtf})
        out.append({"model": label, "metric": "eval_time_s", **s_t})
    return out


# ---------------------------------------------------------------------------
# 6) MelReGAN solo — baseline (vs_clean, vs_hfg, noisy, hfg-limit), gap, blind
# ---------------------------------------------------------------------------


MEL_BASELINE_INTRUSIVE = [
    ("PESQ",         "tm_pesq"),
    ("STOI",         "tm_stoi"),
    ("ESTOI",        "tm_estoi"),
    ("SI-SDR [dB]",  "tm_si_sdr"),
]
MEL_BASELINE_OTHER = [
    ("DNSMOS P.808",     "tm_dnsmos_p808_mos"),
    ("DNSMOS P.835 OVRL","tm_dnsmos_mos_ovr"),
    ("SQUIM PESQ",       "squim_pesq"),
    ("SQUIM STOI",       "squim_stoi"),
    ("SQUIM SI-SDR [dB]","squim_si_sdr"),
    ("SQUIM MOS",        "squim_mos"),
]


def compute_melregan_baseline() -> list[dict]:
    noisy = load_csv(RESULTS / f"{NOISY_TEST_BASE}.csv")
    mel = load_test_metrics("melregan_metrics", 0)
    hfg_limit = load_csv(RESULTS / "clean_hifigan_metrics.csv")
    out: list[dict] = []
    for label_metric, col in MEL_BASELINE_INTRUSIVE:
        col_h = f"{col}_vs_hfg"
        out.append({"metric": label_metric,
                    "column": "X_noisy",
                    **stats(extract_column(noisy, col))})
        out.append({"metric": label_metric,
                    "column": "MelReGAN vs_clean",
                    **stats(extract_column(mel, col))})
        out.append({"metric": label_metric,
                    "column": "MelReGAN vs_hfg",
                    **stats(extract_column(mel, col_h))})
        out.append({"metric": label_metric,
                    "column": "HiFi-GAN limit",
                    **stats(extract_column(hfg_limit, col))})
    for label_metric, col in MEL_BASELINE_OTHER:
        out.append({"metric": label_metric,
                    "column": "X_noisy",
                    **stats(extract_column(noisy, col))})
        out.append({"metric": label_metric,
                    "column": "MelReGAN",
                    **stats(extract_column(mel, col))})
        out.append({"metric": label_metric,
                    "column": "HiFi-GAN limit",
                    **stats(extract_column(hfg_limit, col))})
    return out


MEL_GAP_METRICS = [
    ("PESQ vs_hfg",       "tm_pesq_vs_hfg"),
    ("STOI vs_hfg",       "tm_stoi_vs_hfg"),
    ("ESTOI vs_hfg",      "tm_estoi_vs_hfg"),
    ("DNSMOS P.808",      "tm_dnsmos_p808_mos"),
    ("DNSMOS P.835 OVRL", "tm_dnsmos_mos_ovr"),
    ("SQUIM PESQ",        "squim_pesq"),
    ("SQUIM SI-SDR [dB]", "squim_si_sdr"),
    ("SQUIM MOS",         "squim_mos"),
]


def compute_melregan_gap() -> list[dict]:
    out: list[dict] = []
    for gap in GAPS:
        rows = load_test_metrics("melregan_metrics", gap)
        wer_rows = load_test_wer("melregan_wer", gap)
        for label_metric, col in MEL_GAP_METRICS:
            out.append({"metric": label_metric, "gap_ms": gap,
                        **stats(extract_column(rows, col))})
        out.append({"metric": "WER", "gap_ms": gap,
                    **stats(extract_column(wer_rows, "wer"))})
    return out


MEL_BLIND_METRICS = [
    ("DNSMOS P.808",     "tm_dnsmos_p808_mos"),
    ("DNSMOS P.835 SIG", "tm_dnsmos_mos_sig"),
    ("DNSMOS P.835 BAK", "tm_dnsmos_mos_bak"),
    ("DNSMOS P.835 OVRL","tm_dnsmos_mos_ovr"),
    ("SQUIM PESQ",       "squim_pesq"),
    ("SQUIM STOI",       "squim_stoi"),
    ("SQUIM SI-SDR [dB]","squim_si_sdr"),
    ("SQUIM MOS",        "squim_mos"),
]


def compute_melregan_blind() -> list[dict]:
    noisy = load_blind_metrics(NOISY_BLIND_BASE)
    mel = load_blind_metrics("blind_melregan_metrics")
    out: list[dict] = []
    for label_metric, col in MEL_BLIND_METRICS:
        n_s = stats(extract_column(noisy, col))
        m_s = stats(extract_column(mel, col))
        diff = None if (n_s["mean"] is None or m_s["mean"] is None) else m_s["mean"] - n_s["mean"]
        out.append({"metric": label_metric,
                    "column": "X_noisy", **n_s})
        out.append({"metric": label_metric,
                    "column": "MelReGAN", **m_s})
        out.append({"metric": label_metric,
                    "column": "Difference",
                    "n": None, "mean": diff, "sd": None, "ci95": None})
    return out


# ---------------------------------------------------------------------------
# 7) Category tables (emocja / styl)
# ---------------------------------------------------------------------------


def load_category_map() -> dict[str, tuple[str, str]]:
    m: dict[str, tuple[str, str]] = {}
    for r in load_csv(CAT_CSV):
        m[r["file_id"]] = (r.get("emotion", ""), r.get("style", ""))
    return m


CAT_MAP = load_category_map() if CAT_CSV.exists() else {}

FILE_ID_RE = re.compile(r"^p\d+/(\d+)")


def extract_file_id(rel_path: str) -> str | None:
    m = FILE_ID_RE.match(rel_path or "")
    return m.group(1) if m else None


CAT_METRIC_MAP = {
    "PESQ":         ("tm_pesq",             "vs_hfg"),   # MelReGAN uses vs_hfg
    "STOI":         ("tm_stoi",             "vs_hfg"),
    "DNSMOS P.808": ("tm_dnsmos_p808_mos",  None),
    "SQUIM MOS":    ("squim_mos",           None),
}


def _model_column(label: str, base_col: str, mel_suffix: str | None) -> str:
    if mel_suffix and label == "MelReGAN":
        return f"{base_col}_{mel_suffix}"
    return base_col


def group_values_per_cat(rows: list[dict], col: str, cat_type: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r.get("status") in ("summary", "error"):
            continue
        fid = extract_file_id(r.get("relative_path", ""))
        if not fid or fid not in CAT_MAP:
            continue
        emo, sty = CAT_MAP[fid]
        cat = emo if cat_type == "emocja" else sty
        if not cat:
            continue
        try:
            v = float(r.get(col, ""))
            if not math.isnan(v):
                out[cat].append(v)
        except (TypeError, ValueError):
            pass
    return out


def group_wer_per_cat(rows: list[dict], cat_type: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r.get("status") in ("summary", "error"):
            continue
        fid = (r.get("file_id") or extract_file_id(r.get("relative_path", ""))
               or extract_file_id(r.get("audio_path", "")))
        if not fid or fid not in CAT_MAP:
            continue
        emo, sty = CAT_MAP[fid]
        cat = emo if cat_type == "emocja" else sty
        if not cat:
            continue
        try:
            v = float(r.get("wer", ""))
            if not math.isnan(v):
                out[cat].append(v)
        except (TypeError, ValueError):
            pass
    return out


def compute_categories(cat_type: str) -> dict[str, list[dict]]:
    order = EMO_ORDER if cat_type == "emocja" else STYLE_ORDER
    name_map = EMO_PL if cat_type == "emocja" else STYLE_PL
    noisy_rows = load_csv(RESULTS / f"{NOISY_TEST_BASE}.csv")

    per_metric: dict[str, list[dict]] = {}
    for metric_name, (col, mel_suf) in CAT_METRIC_MAP.items():
        rows_out: list[dict] = []
        # X_noisy uses same intrusive column (no vs_hfg needed) for reference
        n_groups = group_values_per_cat(noisy_rows, col, cat_type)
        for cat in order:
            rows_out.append({"category_en": cat,
                             "category_pl": name_map[cat],
                             "model": "X_noisy",
                             **stats(n_groups.get(cat, []))})
        for label, (base, _, _) in MODELS.items():
            col_used = _model_column(label, col, mel_suf)
            model_rows = load_test_metrics(base, 0)
            groups = group_values_per_cat(model_rows, col_used, cat_type)
            for cat in order:
                rows_out.append({"category_en": cat,
                                 "category_pl": name_map[cat],
                                 "model": label,
                                 "column_used": col_used,
                                 **stats(groups.get(cat, []))})
        per_metric[metric_name] = rows_out

    # WER separately
    rows_wer: list[dict] = []
    for cat in order:
        rows_wer.append({"category_en": cat,
                         "category_pl": name_map[cat],
                         "model": "X_noisy",
                         **stats(group_wer_per_cat(load_csv(RESULTS / "noisy_wer.csv"), cat_type).get(cat, []))})
    for label, (_, wer_base, _) in MODELS.items():
        wer_rows = load_test_wer(wer_base, 0)
        groups = group_wer_per_cat(wer_rows, cat_type)
        for cat in order:
            rows_wer.append({"category_en": cat,
                             "category_pl": name_map[cat],
                             "model": label,
                             **stats(groups.get(cat, []))})
    per_metric["WER"] = rows_wer
    return per_metric


# ---------------------------------------------------------------------------
# TeX formatters
# ---------------------------------------------------------------------------


def _fmt_pl(value: float | None, prec: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:.{prec}f}".replace(".", "{,}")


def _cell(mean: float | None, ci95: float | None, prec: int = 3) -> str:
    if mean is None:
        return "—"
    if ci95 is None:
        return f"${_fmt_pl(mean, prec)}$"
    return f"${_fmt_pl(mean, prec)}_{{\\pm {_fmt_pl(ci95, prec)}}}$"


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def write_tex(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# LaTeX snippet generators
# ---------------------------------------------------------------------------


def tex_baseline(rows: list[dict]) -> str:
    by_model: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_model.setdefault(r["model"], {})[r["metric"]] = r
    order = ["X_noisy", "HiFi-GAN", "MetricGAN+", "Conv-TasNet", "CleanUNet",
             "CDiffuSE", "SGMSE+", "RVAE", "MelReGAN"]
    lines = []
    for m in order:
        if m not in by_model:
            continue
        display = "$\\mathbf{X}_{noisy}$" if m == "X_noisy" else (
            "MelReGAN (\\texttt{vs hfg})" if m == "MelReGAN" else (
                "RVAE (DVAE-VEM)" if m == "RVAE" else m))
        row_cells = [display]
        for label_metric, _ in BASELINE_METRICS:
            r = by_model[m].get(label_metric, {})
            prec = 2 if label_metric == "SI-SDR [dB]" else 3
            row_cells.append(_cell(r.get("mean"), r.get("ci95"), prec=prec))
        lines.append(" & ".join(row_cells) + r" \\")
    return "\n".join(lines)


def tex_gap(rows: list[dict], metric_key: str, prec: int = 3) -> str:
    by_model: dict[str, dict[int, dict]] = {}
    for r in rows:
        by_model.setdefault(r["model"], {})[r["gap_ms"]] = r
    order = ["X_noisy", "HiFi-GAN", "MetricGAN+", "Conv-TasNet", "CleanUNet",
             "CDiffuSE", "SGMSE+", "RVAE", "MelReGAN"]
    lines = []
    for m in order:
        if m not in by_model:
            continue
        display = "$\\mathbf{X}_{noisy}$" if m == "X_noisy" else m
        cells = [display]
        for g in GAPS:
            r = by_model[m].get(g, {})
            cells.append(_cell(r.get("mean"), r.get("ci95"), prec=prec))
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


def tex_wer(rows: list[dict]) -> str:
    by_model: dict[str, dict[int, dict]] = {}
    for r in rows:
        by_model.setdefault(r["model"], {})[r["gap_ms"]] = r
    order = ["clean_granica", "X_noisy", "HiFi-GAN", "MetricGAN+", "CDiffuSE",
             "SGMSE+", "CleanUNet", "MelReGAN", "RVAE", "Conv-TasNet"]
    lines = []
    for m in order:
        if m not in by_model:
            continue
        display = ("clean (granica)" if m == "clean_granica"
                   else ("$\\mathbf{X}_{noisy}$" if m == "X_noisy" else m))
        cells = [display]
        for g in GAPS:
            r = by_model[m].get(g, {})
            cells.append(_cell(r.get("mean"), r.get("ci95"), prec=3))
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


def tex_blind(rows: list[dict]) -> str:
    by_model: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_model.setdefault(r["model"], {})[r["metric"]] = r
    order = ["X_noisy", "HiFi-GAN", "MetricGAN+", "CDiffuSE",
             "Conv-TasNet", "CleanUNet", "SGMSE+", "RVAE", "MelReGAN"]
    lines = []
    for m in order:
        if m not in by_model:
            continue
        display = "$\\mathbf{X}_{noisy}$" if m == "X_noisy" else m
        cells = [display]
        for label_metric, _ in BLIND_METRICS:
            r = by_model[m].get(label_metric, {})
            prec = 2 if label_metric == "SQUIM SI-SDR" else 3
            cells.append(_cell(r.get("mean"), r.get("ci95"), prec=prec))
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


def tex_perf(rows: list[dict]) -> str:
    by_model: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_model.setdefault(r["model"], {})[r["metric"]] = r
    order = ["RVAE", "MetricGAN+", "CDiffuSE", "Conv-TasNet", "MelReGAN",
             "HiFi-GAN", "CleanUNet", "SGMSE+"]
    lines = []
    for m in order:
        if m not in by_model:
            continue
        r_rtf = by_model[m].get("RTF", {})
        r_t = by_model[m].get("eval_time_s", {})
        rtf_s = f"${r_rtf.get('mean', 0):.4f}$" if r_rtf.get("mean") is not None else "—"
        t_s = f"${r_t.get('mean', 0):.3f}$" if r_t.get("mean") is not None else "—"
        lines.append(f"{m} & — & — & {rtf_s} & {t_s} \\\\")
    return "\n".join(lines)


def tex_category(rows: list[dict], cat_order: list[str], cat_pl_map: dict[str, str]) -> str:
    by_cat: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category_en"], {})[r["model"]] = r
    order = ["X_noisy", "HiFi-GAN", "MetricGAN+", "Conv-TasNet", "CleanUNet",
             "CDiffuSE", "SGMSE+", "MelReGAN", "RVAE"]
    lines = []
    for cat in cat_order:
        cells = [cat_pl_map[cat]]
        for m in order:
            r = by_cat.get(cat, {}).get(m, {})
            cells.append(_cell(r.get("mean"), r.get("ci95"), prec=3))
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


def tex_mel_baseline(rows: list[dict]) -> str:
    by_metric: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_metric.setdefault(r["metric"], {})[r["column"]] = r
    order_intr = [("PESQ", 3), ("STOI", 3), ("ESTOI", 3), ("SI-SDR [dB]", 2)]
    order_other = [("DNSMOS P.808", 3), ("DNSMOS P.835 OVRL", 3),
                   ("SQUIM PESQ", 3), ("SQUIM STOI", 3),
                   ("SQUIM SI-SDR [dB]", 2), ("SQUIM MOS", 3)]
    lines: list[str] = []
    for m, prec in order_intr:
        r_n = by_metric.get(m, {}).get("X_noisy", {})
        r_vc = by_metric.get(m, {}).get("MelReGAN vs_clean", {})
        r_vh = by_metric.get(m, {}).get("MelReGAN vs_hfg", {})
        r_lim = by_metric.get(m, {}).get("HiFi-GAN limit", {})
        lines.append(f"{m} & {_cell(r_n.get('mean'), r_n.get('ci95'), prec)} & "
                     f"{_cell(r_vc.get('mean'), r_vc.get('ci95'), prec)} & "
                     f"{_cell(r_vh.get('mean'), r_vh.get('ci95'), prec)} & "
                     f"{_cell(r_lim.get('mean'), r_lim.get('ci95'), prec)} \\\\")
    lines.append(r"\midrule")
    for m, prec in order_other:
        r_n = by_metric.get(m, {}).get("X_noisy", {})
        r_m = by_metric.get(m, {}).get("MelReGAN", {})
        r_lim = by_metric.get(m, {}).get("HiFi-GAN limit", {})
        lines.append(f"{m} & {_cell(r_n.get('mean'), r_n.get('ci95'), prec)} & "
                     f"\\multicolumn{{2}}{{c}}{{{_cell(r_m.get('mean'), r_m.get('ci95'), prec)}}} & "
                     f"{_cell(r_lim.get('mean'), r_lim.get('ci95'), prec)} \\\\")
    return "\n".join(lines)


def tex_mel_gap(rows: list[dict]) -> str:
    by_metric: dict[str, dict[int, dict]] = {}
    for r in rows:
        by_metric.setdefault(r["metric"], {})[r["gap_ms"]] = r
    order = [("PESQ vs_hfg", "PESQ \\texttt{vs\\_hfg}", 3),
             ("STOI vs_hfg", "STOI \\texttt{vs\\_hfg}", 3),
             ("ESTOI vs_hfg", "ESTOI \\texttt{vs\\_hfg}", 3),
             ("DNSMOS P.808", "DNSMOS P.808", 3),
             ("DNSMOS P.835 OVRL", "DNSMOS P.835 OVRL", 3),
             ("SQUIM PESQ", "SQUIM PESQ", 3),
             ("SQUIM SI-SDR [dB]", "SQUIM SI-SDR [dB]", 2),
             ("SQUIM MOS", "SQUIM MOS", 3),
             ("WER", "WER", 3)]
    lines: list[str] = []
    for key, display, prec in order:
        cells = [display]
        for g in GAPS:
            r = by_metric.get(key, {}).get(g, {})
            cells.append(_cell(r.get("mean"), r.get("ci95"), prec))
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


def tex_mel_blind(rows: list[dict]) -> str:
    by_metric: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_metric.setdefault(r["metric"], {})[r["column"]] = r
    lines: list[str] = []
    order = [("DNSMOS P.808", 3), ("DNSMOS P.835 SIG", 3), ("DNSMOS P.835 BAK", 3),
             ("DNSMOS P.835 OVRL", 3), ("SQUIM PESQ", 3), ("SQUIM STOI", 3),
             ("SQUIM SI-SDR [dB]", 3), ("SQUIM MOS", 3)]
    for m, prec in order:
        r_n = by_metric.get(m, {}).get("X_noisy", {})
        r_m = by_metric.get(m, {}).get("MelReGAN", {})
        r_d = by_metric.get(m, {}).get("Difference", {})
        diff_mean = r_d.get("mean")
        diff_str = f"$+{_fmt_pl(diff_mean, prec)}$" if diff_mean is not None and diff_mean >= 0 else (
            f"${_fmt_pl(diff_mean, prec)}$" if diff_mean is not None else "—")
        lines.append(f"{m} & {_cell(r_n.get('mean'), r_n.get('ci95'), prec)} & "
                     f"{_cell(r_m.get('mean'), r_m.get('ci95'), prec)} & {diff_str} \\\\")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def build_summary(all_data: dict) -> str:
    lines = ["# Podsumowanie obliczeń metryk\n"]
    lines.append(f"Katalog danych źródłowych: `{RESULTS}`\n")
    lines.append(f"Katalog wydajności: `{PERF}`\n")
    lines.append(f"Kategoryzacja próbek: `{CAT_CSV}`\n")
    lines.append("\n## Formuły\n")
    lines.append("- Średnia $m = \\frac{1}{n}\\sum x_i$")
    lines.append("- Odchylenie standardowe (próbkowe, ddof=1): $s = \\sqrt{\\frac{1}{n-1}\\sum(x_i - m)^2}$")
    lines.append("- 95% CI: $\\overline{x} \\pm 1{,}96 \\cdot s / \\sqrt{n}$\n")
    lines.append("## Liczba próbek\n")
    n_baseline = {r["model"]: r["n"] for r in all_data["baseline"] if r["metric"] == "PESQ" or r["metric"] == "DNSMOS P.808"}
    lines.append("| Zbiór | n |")
    lines.append("|-------|---|")
    for m, n in sorted(n_baseline.items()):
        lines.append(f"| test/{m} | {n} |")
    lines.append("")
    lines.append("## Pliki wynikowe\n")
    for csv_name in [
        "baseline_mean_ci.csv", "gap_dnsmos_mean_ci.csv", "gap_wer_mean_ci.csv",
        "blind_mean_ci.csv", "perf_mean_ci.csv",
        "melregan_baseline_mean_ci.csv", "melregan_gap_mean_ci.csv",
        "melregan_blind_mean_ci.csv",
        "categories_emocja_PESQ_mean_ci.csv",
        "categories_emocja_STOI_mean_ci.csv",
        "categories_emocja_DNSMOS_P.808_mean_ci.csv",
        "categories_emocja_SQUIM_MOS_mean_ci.csv",
        "categories_emocja_WER_mean_ci.csv",
        "categories_styl_PESQ_mean_ci.csv",
        "categories_styl_STOI_mean_ci.csv",
        "categories_styl_DNSMOS_P.808_mean_ci.csv",
        "categories_styl_SQUIM_MOS_mean_ci.csv",
        "categories_styl_WER_mean_ci.csv",
    ]:
        lines.append(f"- `{csv_name}`")
    lines.append("")
    lines.append("Snippety LaTeX (bez otoczki `\\begin{tabular}`) w `tex_snippets/`.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    TEX_OUT.mkdir(parents=True, exist_ok=True)

    print(f"[info] Reading source CSVs from: {RESULTS}")
    print(f"[info] Reading perf manifests from: {PERF}")
    print(f"[info] Writing results to: {OUT}")

    # 1) baseline
    baseline = compute_baseline()
    write_csv(baseline, OUT / "baseline_mean_ci.csv")
    write_tex(tex_baseline(baseline), TEX_OUT / "baseline.tex")

    # 2) gap DNSMOS
    gap_dnsmos = compute_gap_dnsmos()
    write_csv(gap_dnsmos, OUT / "gap_dnsmos_mean_ci.csv")
    write_tex(tex_gap(gap_dnsmos, "DNSMOS", prec=3), TEX_OUT / "gap_dnsmos.tex")

    # 3) gap WER
    gap_wer = compute_gap_wer()
    write_csv(gap_wer, OUT / "gap_wer_mean_ci.csv")
    write_tex(tex_wer(gap_wer), TEX_OUT / "gap_wer.tex")

    # 4) blind
    blind = compute_blind()
    write_csv(blind, OUT / "blind_mean_ci.csv")
    write_tex(tex_blind(blind), TEX_OUT / "blind.tex")

    # 5) perf
    perf = compute_perf()
    write_csv(perf, OUT / "perf_mean_ci.csv")
    write_tex(tex_perf(perf), TEX_OUT / "perf.tex")

    # 6) MelReGAN solo
    mel_base = compute_melregan_baseline()
    write_csv(mel_base, OUT / "melregan_baseline_mean_ci.csv")
    write_tex(tex_mel_baseline(mel_base), TEX_OUT / "melregan_baseline.tex")

    mel_gap = compute_melregan_gap()
    write_csv(mel_gap, OUT / "melregan_gap_mean_ci.csv")
    write_tex(tex_mel_gap(mel_gap), TEX_OUT / "melregan_gap.tex")

    mel_blind = compute_melregan_blind()
    write_csv(mel_blind, OUT / "melregan_blind_mean_ci.csv")
    write_tex(tex_mel_blind(mel_blind), TEX_OUT / "melregan_blind.tex")

    # 7) categories (emocja + styl)
    for cat_type, order, name_map in (("emocja", EMO_ORDER, EMO_PL),
                                       ("styl", STYLE_ORDER, STYLE_PL)):
        cat_data = compute_categories(cat_type)
        for metric_name, rows in cat_data.items():
            fname_metric = metric_name.replace(" ", "_")
            write_csv(rows, OUT / f"categories_{cat_type}_{fname_metric}_mean_ci.csv")
            write_tex(tex_category(rows, order, name_map),
                      TEX_OUT / f"cat_{cat_type}_{fname_metric.lower()}.tex")

    # summary
    all_data = {"baseline": baseline}
    write_tex(build_summary(all_data), OUT / "summary.md")

    print(f"[info] Done. Wrote:")
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(OUT)}")


if __name__ == "__main__":
    main()
