# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Consolidate all thesis numeric results into a single flat directory.

Produces ``raw_thesis_data/`` containing:

1. **Source CSVs** (per-file measurements) copied from ``results/``
   and ``results_performance/``, renamed with unambiguous prefixes.

2. **Aggregated numerics** — one CSV per thesis table with columns:
   ``model, metric, category, gap_ms, n, mean, sd, ci95, source_file``.

3. **Master long-format table** ``0_all_thesis_numerics.csv`` — every
   number reported in the thesis with full context.

4. **README.md** describing what is where and how each value was derived.

Usage::

    .venv/bin/python evaluation/collect_raw_thesis_data.py
"""
from __future__ import annotations

import csv
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PERF = ROOT / "results_performance"
CAT_CSV = ROOT / "test_categories.csv"
OUT = ROOT / "raw_thesis_data"

# ---------------------------------------------------------------------------
# Catalog mirrored from compute_thesis_metrics.py
# ---------------------------------------------------------------------------

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from _catalog import EMO_ORDER, GAPS, MODELS, STYLE_ORDER
from _catalog import NOISY_BLIND_BASE as NOISY_BLIND
from _catalog import NOISY_TEST_BASE as NOISY_TEST

BASELINE_METRICS = [
    ("PESQ",         "tm_pesq"),
    ("STOI",         "tm_stoi"),
    ("ESTOI",        "tm_estoi"),
    ("SI-SDR_dB",    "tm_si_sdr"),
    ("DNSMOS_P808",  "tm_dnsmos_p808_mos"),
    ("SQUIM_MOS",    "squim_mos"),
]
BLIND_METRICS = [
    ("DNSMOS_P808",  "tm_dnsmos_p808_mos"),
    ("DNSMOS_OVRL",  "tm_dnsmos_mos_ovr"),
    ("DNSMOS_SIG",   "tm_dnsmos_mos_sig"),
    ("DNSMOS_BAK",   "tm_dnsmos_mos_bak"),
    ("SQUIM_PESQ",   "squim_pesq"),
    ("SQUIM_STOI",   "squim_stoi"),
    ("SQUIM_SI-SDR", "squim_si_sdr"),
    ("SQUIM_MOS",    "squim_mos"),
]
CAT_METRICS = {
    "PESQ":         "tm_pesq",
    "STOI":         "tm_stoi",
    "DNSMOS_P808":  "tm_dnsmos_p808_mos",
    "SQUIM_MOS":    "squim_mos",
}
MEL_GAP_METRICS = [
    ("PESQ_vs_hfg",       "tm_pesq_vs_hfg"),
    ("STOI_vs_hfg",       "tm_stoi_vs_hfg"),
    ("ESTOI_vs_hfg",      "tm_estoi_vs_hfg"),
    ("DNSMOS_P808",       "tm_dnsmos_p808_mos"),
    ("DNSMOS_OVRL",       "tm_dnsmos_mos_ovr"),
    ("SQUIM_PESQ",        "squim_pesq"),
    ("SQUIM_SI-SDR_dB",   "squim_si_sdr"),
    ("SQUIM_MOS",         "squim_mos"),
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FILE_ID_RE = re.compile(r"^p\d+/(\d+)")


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_cat_map() -> dict[str, tuple[str, str]]:
    m: dict[str, tuple[str, str]] = {}
    if not CAT_CSV.exists():
        return m
    for r in load_csv(CAT_CSV):
        m[r["file_id"]] = (r.get("emotion", ""), r.get("style", ""))
    return m


CAT_MAP = load_cat_map()


def extract_file_id(rel_path: str) -> str | None:
    m = FILE_ID_RE.match(rel_path or "")
    return m.group(1) if m else None


def stats(values: list[float]) -> dict:
    xs = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(xs)
    if n == 0:
        return {"n": 0, "mean": "", "sd": "", "ci95": ""}
    m = sum(xs) / n
    if n < 2:
        return {"n": n, "mean": f"{m:.10g}", "sd": "0", "ci95": "0"}
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    sd = math.sqrt(var)
    return {"n": n, "mean": f"{m:.10g}", "sd": f"{sd:.10g}",
            "ci95": f"{1.96 * sd / math.sqrt(n):.10g}"}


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


def _model_col(label: str, base: str, intrusive: bool) -> str:
    if intrusive and label == "MelReGAN" and base in {
        "tm_pesq", "tm_stoi", "tm_estoi", "tm_si_sdr"
    }:
        return f"{base}_vs_hfg"
    return base


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Copy raw source CSVs into flat dir with disambiguating prefixes
# ---------------------------------------------------------------------------


def copy_raw_sources() -> list[str]:
    """Copy per-file measurement CSVs to OUT/rawA_source_*/ (flat)."""
    copied: list[str] = []
    src_dir = OUT / "rawA_source_measurements"
    src_dir.mkdir(parents=True, exist_ok=True)

    # metrics + wer + blind
    for p in sorted(RESULTS.glob("*.csv")):
        target = src_dir / p.name
        shutil.copy2(p, target)
        copied.append(str(target.relative_to(OUT)))

    # perf manifests: rename to avoid collisions (numeric suffix per model)
    perf_dir = OUT / "rawB_source_performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    for model_dir in sorted(p for p in PERF.iterdir() if p.is_dir()):
        for man in sorted(model_dir.glob("_enhancement_manifest*.csv")):
            target = perf_dir / f"{model_dir.name}__{man.name}"
            shutil.copy2(man, target)
            copied.append(str(target.relative_to(OUT)))

    if CAT_CSV.exists():
        shutil.copy2(CAT_CSV, OUT / "rawA_source_measurements" / "test_categories.csv")
        copied.append("rawA_source_measurements/test_categories.csv")
    return copied


# ---------------------------------------------------------------------------
# Aggregate numeric emitters — every row appended to master + per-table CSV
# ---------------------------------------------------------------------------


MASTER: list[dict] = []


def add(table_id: str, model: str, metric: str, source_file: str,
        stats_dict: dict, category: str = "", gap_ms: str = "",
        column_used: str = "") -> None:
    MASTER.append({
        "table_id": table_id,
        "model": model,
        "metric": metric,
        "category": category,
        "gap_ms": gap_ms,
        "column_used": column_used,
        **stats_dict,
        "source_file": source_file,
    })


def emit_baseline() -> None:
    rows: list[dict] = []
    # X_noisy
    src = f"results/{NOISY_TEST}.csv"
    noisy = load_csv(RESULTS / f"{NOISY_TEST}.csv")
    for m, col in BASELINE_METRICS:
        s = stats(extract_column(noisy, col))
        rec = {"model": "X_noisy", "metric": m, "column_used": col, **s}
        rows.append(rec)
        add("baseline_test_gap0", "X_noisy", m, src, s, column_used=col)
    for label, (base, _, _) in MODELS.items():
        src = f"results/{base}.csv"
        data = load_csv(RESULTS / f"{base}.csv")
        for m, col in BASELINE_METRICS:
            actual = _model_col(label, col, intrusive=True)
            s = stats(extract_column(data, actual))
            rec = {"model": label, "metric": m, "column_used": actual, **s}
            rows.append(rec)
            add("baseline_test_gap0", label, m, src, s, column_used=actual)
    write_csv(rows, OUT / "agg_01_baseline_test_gap0.csv")


def emit_gap_dnsmos() -> None:
    rows: list[dict] = []
    for gap in GAPS:
        sfx = "" if gap == 0 else f"-{gap}ms"
        src = f"results/{NOISY_TEST}{sfx}.csv"
        data = load_csv(RESULTS / f"{NOISY_TEST}{sfx}.csv")
        s = stats(extract_column(data, "tm_dnsmos_p808_mos"))
        rec = {"model": "X_noisy", "gap_ms": gap, **s}
        rows.append(rec)
        add("gap_dnsmos_test", "X_noisy", "DNSMOS_P808", src, s, gap_ms=str(gap),
            column_used="tm_dnsmos_p808_mos")
    for label, (base, _, _) in MODELS.items():
        for gap in GAPS:
            sfx = "" if gap == 0 else f"-{gap}ms"
            src = f"results/{base}{sfx}.csv"
            data = load_csv(RESULTS / f"{base}{sfx}.csv")
            s = stats(extract_column(data, "tm_dnsmos_p808_mos"))
            rec = {"model": label, "gap_ms": gap, **s}
            rows.append(rec)
            add("gap_dnsmos_test", label, "DNSMOS_P808", src, s,
                gap_ms=str(gap), column_used="tm_dnsmos_p808_mos")
    write_csv(rows, OUT / "agg_02_gap_dnsmos_test.csv")


def emit_gap_wer() -> None:
    rows: list[dict] = []
    for label, sub in (("clean_granica", "clean_wer"), ("X_noisy", "noisy_wer")):
        for gap in GAPS:
            sfx = "" if gap == 0 else f"-{gap}ms"
            src = f"results/{sub}{sfx}.csv"
            data = load_csv(RESULTS / f"{sub}{sfx}.csv")
            s = stats(extract_column(data, "wer"))
            rec = {"model": label, "gap_ms": gap, **s}
            rows.append(rec)
            add("gap_wer_test", label, "WER", src, s, gap_ms=str(gap),
                column_used="wer")
    for label, (_, wer_base, _) in MODELS.items():
        for gap in GAPS:
            sfx = "" if gap == 0 else f"-{gap}ms"
            src = f"results/{wer_base}{sfx}.csv"
            data = load_csv(RESULTS / f"{wer_base}{sfx}.csv")
            s = stats(extract_column(data, "wer"))
            rec = {"model": label, "gap_ms": gap, **s}
            rows.append(rec)
            add("gap_wer_test", label, "WER", src, s, gap_ms=str(gap),
                column_used="wer")
    write_csv(rows, OUT / "agg_03_gap_wer_test.csv")


def emit_blind() -> None:
    rows: list[dict] = []
    src = f"results/{NOISY_BLIND}.csv"
    noisy = load_csv(RESULTS / f"{NOISY_BLIND}.csv")
    for m, col in BLIND_METRICS:
        s = stats(extract_column(noisy, col))
        rec = {"model": "X_noisy", "metric": m, "column_used": col, **s}
        rows.append(rec)
        add("blind", "X_noisy", m, src, s, column_used=col)
    for label, (_, _, blind_base) in MODELS.items():
        src = f"results/{blind_base}.csv"
        data = load_csv(RESULTS / f"{blind_base}.csv")
        for m, col in BLIND_METRICS:
            s = stats(extract_column(data, col))
            rec = {"model": label, "metric": m, "column_used": col, **s}
            rows.append(rec)
            add("blind", label, m, src, s, column_used=col)
    write_csv(rows, OUT / "agg_04_blind.csv")


def emit_perf() -> None:
    rows: list[dict] = []
    for model_dir in sorted(p for p in PERF.iterdir() if p.is_dir()):
        rtf_vals: list[float] = []
        t_vals: list[float] = []
        source_files: list[str] = []
        for man in sorted(model_dir.glob("_enhancement_manifest-*.csv")):
            source_files.append(f"results_performance/{model_dir.name}/{man.name}")
            for r in load_csv(man):
                for k, dst in (("real_time_factor", rtf_vals),
                               ("evaluation_time_seconds", t_vals)):
                    try:
                        f = float(r.get(k, ""))
                        if not math.isnan(f):
                            dst.append(f)
                    except (TypeError, ValueError):
                        pass
        src_joined = ";".join(source_files)
        for metric_label, vals in (("RTF", rtf_vals), ("eval_time_s", t_vals)):
            s = stats(vals)
            rec = {"model": model_dir.name, "metric": metric_label, **s}
            rows.append(rec)
            add("performance", model_dir.name, metric_label, src_joined, s)
    write_csv(rows, OUT / "agg_05_performance.csv")


def emit_melregan_baseline() -> None:
    rows: list[dict] = []
    noisy = load_csv(RESULTS / f"{NOISY_TEST}.csv")
    mel = load_csv(RESULTS / "melregan_metrics.csv")
    hfg = load_csv(RESULTS / "clean_hifigan_metrics.csv")
    intrusive = [("PESQ", "tm_pesq", 3), ("STOI", "tm_stoi", 3),
                 ("ESTOI", "tm_estoi", 3), ("SI-SDR_dB", "tm_si_sdr", 2)]
    non_intr = [("DNSMOS_P808", "tm_dnsmos_p808_mos"),
                ("DNSMOS_OVRL", "tm_dnsmos_mos_ovr"),
                ("SQUIM_PESQ", "squim_pesq"), ("SQUIM_STOI", "squim_stoi"),
                ("SQUIM_SI-SDR_dB", "squim_si_sdr"), ("SQUIM_MOS", "squim_mos")]
    for m, col, _ in intrusive:
        for tag, ds, col_use in (
            ("X_noisy",           noisy, col),
            ("MelReGAN_vs_clean", mel,   col),
            ("MelReGAN_vs_hfg",   mel,   f"{col}_vs_hfg"),
            ("HiFi-GAN_limit",    hfg,   col),
        ):
            s = stats(extract_column(ds, col_use))
            rec = {"metric": m, "column": tag, "column_used": col_use, **s}
            rows.append(rec)
            src = ("results/" +
                   ("noisy_metrics.csv" if tag == "X_noisy" else
                    "melregan_metrics.csv" if "MelReGAN" in tag else
                    "clean_hifigan_metrics.csv"))
            add("melregan_baseline_intrusive", tag, m, src, s, column_used=col_use)
    for m, col in non_intr:
        for tag, ds in (("X_noisy", noisy), ("MelReGAN", mel), ("HiFi-GAN_limit", hfg)):
            s = stats(extract_column(ds, col))
            rec = {"metric": m, "column": tag, "column_used": col, **s}
            rows.append(rec)
            src = ("results/" +
                   ("noisy_metrics.csv" if tag == "X_noisy" else
                    "melregan_metrics.csv" if tag == "MelReGAN" else
                    "clean_hifigan_metrics.csv"))
            add("melregan_baseline_nonref", tag, m, src, s, column_used=col)
    write_csv(rows, OUT / "agg_06_melregan_baseline.csv")


def emit_melregan_gap() -> None:
    rows: list[dict] = []
    for gap in GAPS:
        sfx = "" if gap == 0 else f"-{gap}ms"
        src_metrics = f"results/melregan_metrics{sfx}.csv"
        src_wer = f"results/melregan_wer{sfx}.csv"
        data = load_csv(RESULTS / f"melregan_metrics{sfx}.csv")
        wer = load_csv(RESULTS / f"melregan_wer{sfx}.csv")
        for m, col in MEL_GAP_METRICS:
            s = stats(extract_column(data, col))
            rec = {"metric": m, "gap_ms": gap, "column_used": col, **s}
            rows.append(rec)
            add("melregan_gap", "MelReGAN", m, src_metrics, s,
                gap_ms=str(gap), column_used=col)
        s = stats(extract_column(wer, "wer"))
        rec = {"metric": "WER", "gap_ms": gap, "column_used": "wer", **s}
        rows.append(rec)
        add("melregan_gap", "MelReGAN", "WER", src_wer, s,
            gap_ms=str(gap), column_used="wer")
    write_csv(rows, OUT / "agg_07_melregan_gap.csv")


def emit_melregan_blind() -> None:
    rows: list[dict] = []
    noisy = load_csv(RESULTS / f"{NOISY_BLIND}.csv")
    mel = load_csv(RESULTS / "blind_melregan_metrics.csv")
    for m, col in BLIND_METRICS:
        n_s = stats(extract_column(noisy, col))
        m_s = stats(extract_column(mel, col))
        try:
            diff = float(m_s["mean"]) - float(n_s["mean"])
            diff_str = f"{diff:.10g}"
        except (TypeError, ValueError):
            diff_str = ""
        rows.append({"metric": m, "column": "X_noisy", "column_used": col, **n_s})
        rows.append({"metric": m, "column": "MelReGAN", "column_used": col, **m_s})
        rows.append({"metric": m, "column": "Difference",
                     "column_used": col,
                     "n": "", "mean": diff_str, "sd": "", "ci95": ""})
        add("melregan_blind", "X_noisy", m, f"results/{NOISY_BLIND}.csv",
            n_s, column_used=col)
        add("melregan_blind", "MelReGAN", m,
            "results/blind_melregan_metrics.csv", m_s, column_used=col)
        add("melregan_blind", "difference", m,
            "computed from previous two rows",
            {"n": "", "mean": diff_str, "sd": "", "ci95": ""}, column_used=col)
    write_csv(rows, OUT / "agg_08_melregan_blind.csv")


def _group_per_cat(rows: list[dict], col: str,
                    cat_type: str) -> dict[str, list[float]]:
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
            v = float(r.get(col, ""))
            if not math.isnan(v):
                out[cat].append(v)
        except (TypeError, ValueError):
            pass
    return out


def emit_categories() -> None:
    """One CSV per (cat_type, metric)."""
    for cat_type, order in (("emocja", EMO_ORDER), ("styl", STYLE_ORDER)):
        table_id = f"cat_{cat_type}"
        idx = 9  # keep numbering after agg_08_*
        for metric_label, base_col in CAT_METRICS.items():
            idx += 1
            rows: list[dict] = []
            # X_noisy
            src = f"results/{NOISY_TEST}.csv"
            groups = _group_per_cat(load_csv(RESULTS / f"{NOISY_TEST}.csv"),
                                    base_col, cat_type)
            for cat in order:
                s = stats(groups.get(cat, []))
                rec = {"category": cat, "model": "X_noisy",
                       "column_used": base_col, **s}
                rows.append(rec)
                add(f"{table_id}_{metric_label}", "X_noisy", metric_label, src, s,
                    category=cat, column_used=base_col)
            for label, (base, _, _) in MODELS.items():
                col_use = _model_col(label, base_col, intrusive=True)
                src = f"results/{base}.csv"
                groups = _group_per_cat(load_csv(RESULTS / f"{base}.csv"),
                                        col_use, cat_type)
                for cat in order:
                    s = stats(groups.get(cat, []))
                    rec = {"category": cat, "model": label,
                           "column_used": col_use, **s}
                    rows.append(rec)
                    add(f"{table_id}_{metric_label}", label, metric_label, src, s,
                        category=cat, column_used=col_use)
            write_csv(rows,
                      OUT / f"agg_{idx:02d}_cat_{cat_type}_{metric_label}.csv")

        # WER
        idx += 1
        rows: list[dict] = []
        src = "results/noisy_wer.csv"
        groups = _group_per_cat(load_csv(RESULTS / "noisy_wer.csv"), "wer",
                                cat_type)
        for cat in order:
            s = stats(groups.get(cat, []))
            rec = {"category": cat, "model": "X_noisy",
                   "column_used": "wer", **s}
            rows.append(rec)
            add(f"{table_id}_WER", "X_noisy", "WER", src, s,
                category=cat, column_used="wer")
        for label, (_, wer_base, _) in MODELS.items():
            src = f"results/{wer_base}.csv"
            groups = _group_per_cat(load_csv(RESULTS / f"{wer_base}.csv"), "wer",
                                    cat_type)
            for cat in order:
                s = stats(groups.get(cat, []))
                rec = {"category": cat, "model": label,
                       "column_used": "wer", **s}
                rows.append(rec)
                add(f"{table_id}_WER", label, "WER", src, s,
                    category=cat, column_used="wer")
        write_csv(rows, OUT / f"agg_{idx:02d}_cat_{cat_type}_WER.csv")


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------


README = """# Raw numeric thesis data (`raw_thesis_data/`)

This directory holds every number reported in chapter 4 of the thesis:
the unmodified per-file source measurements and the statistical aggregates
(mean, SD, 95% CI) that end up in tables and figures.

## Layout

### 1. `0_all_thesis_numerics.csv`
Master file in long format: **one value per row**. Columns:

| column | meaning |
|--------|---------|
| `table_id`    | table identifier (e.g. `baseline_test_gap0`, `gap_dnsmos_test`, `cat_emocja_PESQ`) |
| `model`       | model name (e.g. `MelReGAN`, `RVAE`, `X_noisy`) |
| `metric`      | metric name (`PESQ`, `STOI`, `DNSMOS_P808`, `WER`, `RTF`, ...) |
| `category`    | emotion / speaking-style category (empty for tables without split) |
| `gap_ms`      | transmission gap length in ms (empty for tables without split) |
| `column_used` | source CSV column used for the aggregate |
| `n`           | sample count |
| `mean`        | arithmetic mean |
| `sd`          | sample standard deviation (ddof=1) |
| `ci95`        | 95% confidence interval half-width (`1.96 * SD / sqrt(n)`) |
| `source_file` | source CSV the values were read from |

### 2. `agg_XX_*.csv`
Per-table aggregates:

| file | thesis table |
|------|--------------|
| `agg_01_baseline_test_gap0.csv` | tab:porownanie_baseline |
| `agg_02_gap_dnsmos_test.csv`    | tab:porownanie_gap_dnsmos |
| `agg_03_gap_wer_test.csv`       | tab:porownanie_wer |
| `agg_04_blind.csv`              | tab:porownanie_blind |
| `agg_05_performance.csv`        | tab:porownanie_perf |
| `agg_06_melregan_baseline.csv`  | tab:melregan_baseline |
| `agg_07_melregan_gap.csv`       | tab:melregan_gap |
| `agg_08_melregan_blind.csv`     | tab:melregan_blind |
| `agg_10..14_cat_emocja_*.csv`   | tab:cat_emo_{pesq,stoi,dnsmos,squim_mos,wer} |
| `agg_15..19_cat_styl_*.csv`     | tab:cat_styl_{pesq,stoi,dnsmos,squim_mos,wer} |

### 3. `rawA_source_measurements/`
Copies of the per-file (per-audio) CSVs from `results/`:
- intrusive + reference-free metrics for every model x every gap,
- WER measurements,
- blind-set measurements,
- `test_categories.csv` (file_id -> emotion + style mapping).

### 4. `rawB_source_performance/`
Copies of the performance manifests (`_enhancement_manifest-*.csv`) from
`results_performance/`. Each file is prefixed with the model name to avoid
collisions.

## Formulas

- mean:   `mean = (1/n) * sum(x_i)`
- std:    `s = sqrt( (1/(n-1)) * sum((x_i - mean)^2) )`
- 95% CI: `mean +/- 1.96 * s / sqrt(n)`

NaN values and rows with `status = error` are dropped before aggregation.

## MelReGAN -- the `vs_hfg` convention

For intrusive metrics (PESQ, STOI, ESTOI, SI-SDR) MelReGAN reports both
`_vs_hfg` and `_vs_clean` variants. The thesis uses `vs_hfg` because it
subtracts the HiFi-GAN vocoder loss present in the clean reference; the
other models use the default `_vs_clean` variant. The `column_used` column
always records which variant was aggregated.

## Reproducing

```bash
.venv/bin/python evaluation/collect_raw_thesis_data.py
```

The script is deterministic -- the same source CSVs produce identical outputs.
"""


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    print(f"[info] Sources: {RESULTS} + {PERF}")
    print(f"[info] Writing consolidated data to: {OUT}")

    copied = copy_raw_sources()
    print(f"[info] Copied {len(copied)} source CSVs")

    emit_baseline()
    emit_gap_dnsmos()
    emit_gap_wer()
    emit_blind()
    emit_perf()
    emit_melregan_baseline()
    emit_melregan_gap()
    emit_melregan_blind()
    emit_categories()

    write_csv(MASTER, OUT / "0_all_thesis_numerics.csv")
    (OUT / "README.md").write_text(README, encoding="utf-8")

    # size summary
    total_files = sum(1 for _ in OUT.rglob("*") if _.is_file())
    total_bytes = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"[info] Wrote {total_files} files ({total_bytes / 1024:.1f} KB)")
    print(f"[info] Master rows: {len(MASTER)}")
    print(f"[info] Output: {OUT}")


if __name__ == "__main__":
    main()
