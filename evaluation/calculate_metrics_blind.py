# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Compute reference-free audio quality metrics for a blind directory.

This script computes metrics that do NOT require a clean/reference file:
- DNSMOS (torchmetrics DeepNoiseSuppressionMeanOpinionScore)
- SQUIM objective (torchaudio SQUIM_OBJECTIVE)
- SQUIM subjective (requires an NMR file supplied via --nmr_dir)

The script reuses helpers from the existing `calculate_metrics.py` by
importing it dynamically (so we don't duplicate large helper logic).
"""
import argparse
import importlib.util
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _metrics_core import collect_audio_files, pick_nmr_file, safe_mean, write_csv


def load_module_from_path(path: Path):
    spec = importlib.util.spec_from_file_location("calc_metrics_module", str(path))
    mod = importlib.util.module_from_spec(spec)
    loader = spec.loader
    assert loader is not None
    loader.exec_module(mod)
    return mod


def parse_args():
    p = argparse.ArgumentParser(description="Compute blind (no-reference) audio metrics for a directory")
    p.add_argument("--blind_dir", type=str, required=True, help="Directory with enhanced / blind audio files")
    p.add_argument(
        "--noisy_dir",
        type=str,
        default=None,
        help=(
            "Optional directory with raw noisy/blind inputs (before enhancement). "
            "When provided, DNSMOS and SQUIM are also computed for these files "
            "and stored with a 'noisy_' prefix for direct comparison."
        ),
    )
    p.add_argument("--output_csv", type=str, required=True, help="Output CSV path")
    p.add_argument("--extensions", type=str, default=".wav,.flac", help="Comma-separated extensions to scan")
    p.add_argument("--nmr_dir", type=str, default=None, help="Optional directory with Non-Matching Reference files for SQUIM subjective MOS")
    p.add_argument("--device", type=str, default="cpu", help='Device: "cpu" or "cuda"')
    p.add_argument("--dnsmos_fs", type=int, default=16000, help="DNSMOS sampling frequency")
    p.add_argument("--dnsmos_personalized", action="store_true", help="Use personalized DNSMOS variant if available")
    p.add_argument("--seed", type=int, default=1337, help="Seed for NMR sampling")
    return p.parse_args()


BASE_BLIND_KEYS = (
    "tm_dnsmos_p808_mos",
    "tm_dnsmos_mos_sig",
    "tm_dnsmos_mos_bak",
    "tm_dnsmos_mos_ovr",
    "squim_pesq",
    "squim_stoi",
    "squim_estoi",
    "squim_si_sdr",
    "squim_mos",
)


def compute_signal_metrics(cm, runner, wave, sr, device):
    """Compute non-intrusive metrics (DNSMOS, SQUIM objective, SQUIM subjective)
    for a single signal. Returns (values_dict, error_note_str)."""
    values: dict[str, float] = {k: float("nan") for k in BASE_BLIND_KEYS}
    errors: list[str] = []

    try:
        wave_16k = cm.resample_if_needed(wave, sr, 16000).to(device)
    except Exception as exc:
        return values, f"resample: {exc}"

    # DNSMOS
    if runner.tm_dnsmos is not None:
        try:
            wave_dns = cm.resample_if_needed(wave, sr, runner.dnsmos_fs).to(device)
            dns_out = runner.tm_dnsmos(wave_dns)
            if isinstance(dns_out, torch.Tensor):
                dns_flat = dns_out.detach().cpu().reshape(-1).tolist()
                if len(dns_flat) >= 4:
                    values["tm_dnsmos_p808_mos"] = float(dns_flat[0])
                    values["tm_dnsmos_mos_sig"] = float(dns_flat[1])
                    values["tm_dnsmos_mos_bak"] = float(dns_flat[2])
                    values["tm_dnsmos_mos_ovr"] = float(dns_flat[3])
        except Exception as exc:
            errors.append(f"DNSMOS: {exc}")

    # SQUIM objective
    if runner.squim_objective is not None:
        try:
            with torch.no_grad():
                obj_out = runner.squim_objective(wave_16k)
            if isinstance(obj_out, (tuple, list)):
                if len(obj_out) >= 1:
                    values["squim_stoi"] = cm.tensor_to_float(obj_out[0])
                if len(obj_out) >= 2:
                    values["squim_pesq"] = cm.tensor_to_float(obj_out[1])
                if len(obj_out) >= 3:
                    values["squim_si_sdr"] = cm.tensor_to_float(obj_out[2])
                if len(obj_out) >= 4:
                    values["squim_estoi"] = cm.tensor_to_float(obj_out[3])
            elif isinstance(obj_out, torch.Tensor):
                if obj_out.ndim == 2 and obj_out.shape[1] >= 3:
                    values["squim_stoi"] = cm.tensor_to_float(obj_out[:, 0])
                    values["squim_pesq"] = cm.tensor_to_float(obj_out[:, 1])
                    values["squim_si_sdr"] = cm.tensor_to_float(obj_out[:, 2])
        except Exception as exc:
            errors.append(f"SQUIM_OBJ: {exc}")

    # SQUIM subjective (requires NMR)
    if runner.squim_subjective is not None and runner._nmr_cache is not None:
        try:
            nmr = runner._get_nmr(runner._nmr_cache).to(device)
            nmr_aligned = cm.align_pair(nmr, wave_16k)[0]
            with torch.no_grad():
                mos = runner.squim_subjective(wave_16k, nmr_aligned)
            values["squim_mos"] = cm.tensor_to_float(mos)
        except Exception as exc:
            errors.append(f"SQUIM_SUBJ: {exc}")

    return values, " | ".join(errors)


def main():
    args = parse_args()

    extensions = tuple(ext.strip().lower() for ext in args.extensions.split(",") if ext.strip())
    blind_dir = Path(args.blind_dir).resolve()
    output_csv = Path(args.output_csv).resolve()
    device = torch.device(args.device)

    if not blind_dir.exists():
        raise RuntimeError("blind_dir does not exist")

    noisy_dir: Path | None = Path(args.noisy_dir).resolve() if args.noisy_dir else None
    if noisy_dir is not None and not noisy_dir.exists():
        raise RuntimeError(f"noisy_dir does not exist: {noisy_dir}")

    # Load helpers and MetricsRunner from the main calculate_metrics script
    calc_path = Path(__file__).resolve().parent / "calculate_metrics.py"
    if not calc_path.exists():
        raise RuntimeError(f"Expected helper: {calc_path} not found")
    cm = load_module_from_path(calc_path)

    # Instantiate MetricsRunner to access DNSMOS / SQUIM models
    nmr_dir = Path(args.nmr_dir).resolve() if args.nmr_dir else None
    nmr_path = pick_nmr_file(nmr_dir, extensions, args.seed) if nmr_dir is not None else None
    if nmr_path is not None:
        print(f"[info] Using NMR file for SQUIM subjective: {nmr_path}")

    runner = cm.MetricsRunner(
        device=device,
        nmr_path=nmr_path,
        dnsmos_fs=args.dnsmos_fs,
        dnsmos_personalized=args.dnsmos_personalized,
    )

    print("[info] Indexing blind files...")
    blind_map = collect_audio_files(blind_dir, extensions)
    print(f"[info] Blind files: {len(blind_map)}")

    noisy_map: dict[str, Path] = {}
    if noisy_dir is not None:
        noisy_map = collect_audio_files(noisy_dir, extensions)
        print(f"[info] Noisy files: {len(noisy_map)}")

    def _resolve_noisy(rel_key: str, enhanced_path: Path) -> Path | None:
        if not noisy_map:
            return None
        if rel_key in noisy_map:
            return noisy_map[rel_key]
        # fallback: try by file name / stem
        candidates = [Path(rel_key).name, enhanced_path.name, Path(rel_key).stem, enhanced_path.stem]
        for cand in candidates:
            for k, v in noisy_map.items():
                if Path(k).name == cand or Path(k).stem == cand:
                    return v
        return None

    rows: list[dict[str, str]] = []
    agg: dict[str, list[float]] = {k: [] for k in BASE_BLIND_KEYS}
    if noisy_dir is not None:
        for k in BASE_BLIND_KEYS:
            agg[f"noisy_{k}"] = []

    for idx, (rel_key, enhanced_path) in enumerate(sorted(blind_map.items()), start=1):
        print(f"[info] [{idx}/{len(blind_map)}] {rel_key}")
        noisy_path = _resolve_noisy(rel_key, enhanced_path) if noisy_dir is not None else None
        row: dict[str, str] = {
            "relative_path": rel_key,
            "enhanced_path": str(enhanced_path),
            "noisy_path": str(noisy_path) if noisy_path is not None else "",
            "status": "ok",
            "error": "",
        }
        # placeholders for all metric columns
        for k in BASE_BLIND_KEYS:
            row[k] = "NaN"
        if noisy_dir is not None:
            for k in BASE_BLIND_KEYS:
                row[f"noisy_{k}"] = "NaN"

        try:
            enhanced_wave, enhanced_sr = cm.load_mono(enhanced_path)
        except Exception as exc:
            row["status"] = "error"
            row["error"] = str(exc)
            rows.append(row)
            continue

        enh_values, enh_err = compute_signal_metrics(cm, runner, enhanced_wave, enhanced_sr, device)
        for k, v in enh_values.items():
            if not math.isnan(v):
                row[k] = f"{v:.8f}"
                agg[k].append(v)
        if enh_err:
            row["error"] = enh_err

        if noisy_dir is not None and noisy_path is not None:
            try:
                noisy_wave, noisy_sr = cm.load_mono(noisy_path)
                n_values, n_err = compute_signal_metrics(cm, runner, noisy_wave, noisy_sr, device)
                for k, v in n_values.items():
                    if not math.isnan(v):
                        row[f"noisy_{k}"] = f"{v:.8f}"
                        agg[f"noisy_{k}"].append(v)
                if n_err:
                    row["error"] = f"{row['error']} | noisy: {n_err}" if row["error"] else f"noisy: {n_err}"
            except Exception as exc:
                row["error"] = f"{row['error']} | noisy load: {exc}" if row["error"] else f"noisy load: {exc}"
        elif noisy_dir is not None and noisy_path is None:
            row["error"] = f"{row['error']} | noisy match missing" if row["error"] else "noisy match missing"

        rows.append(row)

    # Summary row
    summary = {k: "NaN" for k in rows[0].keys()} if rows else {}
    if rows:
        summary.update({
            "relative_path": "__MEAN__",
            "enhanced_path": "",
            "noisy_path": "",
            "status": "summary",
            "error": "",
        })
        for key in agg.keys():
            val = safe_mean(agg.get(key, []))
            summary[key] = f"{val:.8f}" if not math.isnan(val) else "NaN"
        rows.append(summary)

    write_csv(rows, output_csv)
    print(f"[info] Saved CSV: {output_csv}")


if __name__ == "__main__":
    main()
