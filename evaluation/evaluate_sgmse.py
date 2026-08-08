# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
import argparse
import os
import sys
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

# Make local repo package importable when running from workspace root.
REPO_ROOT = Path(__file__).resolve().parents[1]
SGMSE_PROJECT_ROOT = REPO_ROOT / "sgmse"
if str(SGMSE_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(SGMSE_PROJECT_ROOT))


def create_filepaths(root_dir: str, subset: str, extension: str = ".wav") -> dict[str, list[str]]:
    """Create lists of file paths for noisy and clean audio files in the specified subset."""
    subset_path = os.path.join(root_dir, subset)
    noisy_dir = os.path.join(subset_path, "noisy")
    clean_dir = os.path.join(subset_path, "clean")

    noisy_files: list[str] = []
    clean_files: list[str] = []

    for person, _, files in os.walk(noisy_dir):
        for file_name in files:
            if file_name.endswith(extension):
                noisy_files.append(os.path.join(person, file_name))

    if os.path.isdir(clean_dir):
        for person, _, files in os.walk(clean_dir):
            for file_name in files:
                if file_name.endswith(extension):
                    clean_files.append(os.path.join(person, file_name))

    return {
        "noisy": sorted(noisy_files),
        "clean": sorted(clean_files),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SGMSE enhancement on a test subset")
    parser.add_argument("--root_dir", type=str, default="..", help="Root directory with subsets (train/valid/test)")
    parser.add_argument("--subset", type=str, default="test", help="Subset name (e.g. test)")
    parser.add_argument("--enhanced_dir", type=str, required=True, help="Output directory for enhanced audio")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--extension", type=str, default=".wav", help="File extension to process")
    parser.add_argument("--start_idx", type=int, default=None, help="Start index (inclusive) in sorted noisy file list")
    parser.add_argument("--end_idx", type=int, default=None, help="End index (exclusive) in sorted noisy file list")
    parser.add_argument("--sampler_type", type=str, default="pc", help="Sampler type: pc or ode")
    parser.add_argument("--corrector", type=str, choices=("ald", "langevin", "none"), default="ald")
    parser.add_argument("--corrector_steps", type=int, default=1, help="Number of corrector steps")
    parser.add_argument("--snr", type=float, default=0.5, help="SNR for Langevin dynamics")
    parser.add_argument("--N", type=int, default=30, help="Number of reverse steps")
    parser.add_argument("--device", type=str, default="cuda", help="Device used for inference")
    parser.add_argument("--t_eps", type=float, default=0.03, help="Minimum diffusion process time")
    parser.add_argument("--enable_time_holes", action="store_true", help="Enable random time-hole cutting before model input")
    parser.add_argument("--hole_interval_ms", type=float, default=1000.0, help="Max one hole per this interval (milliseconds)")
    parser.add_argument("--hole_length_ms", type=float, default=100.0, help="Length of each removed hole (milliseconds)")
    parser.add_argument("--hole_seed", type=int, default=1337, help="Random seed for time-hole placement")
    return parser.parse_args()


def run_command(command: list[str], title: str) -> None:
    print(f"\n[{title}] Running command:")
    print(" ".join(command))
    subprocess.run(command, check=True)


def apply_time_holes(audio: np.ndarray, sr: int, interval_ms: float, hole_ms: float, seed: int) -> np.ndarray:
    if audio.size == 0:
        return audio
    interval_samples = max(1, int(sr * interval_ms / 1000.0))
    hole_samples = max(0, int(sr * hole_ms / 1000.0))
    if hole_samples <= 0:
        return audio

    rng = np.random.default_rng(seed)
    out = audio.copy()
    n = out.shape[0]

    for start in range(0, n, interval_samples):
        end = min(start + interval_samples, n)
        segment_len = end - start
        cut_len = min(hole_samples, segment_len)
        if cut_len <= 0:
            continue
        max_off = segment_len - cut_len
        offset = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
        out[start + offset : start + offset + cut_len] = 0.0
    return out


def select_files_by_range(noisy_files: list[str], start_idx: int | None, end_idx: int | None) -> list[str]:
    n = len(noisy_files)
    start = 0 if start_idx is None else start_idx
    end = n if end_idx is None else end_idx

    if start < 0 or end < 0:
        raise ValueError("start_idx/end_idx must be >= 0")
    if start > end:
        raise ValueError("start_idx cannot be greater than end_idx")

    start = min(start, n)
    end = min(end, n)
    return noisy_files[start:end]


def build_selected_noisy_dir(
    args: argparse.Namespace,
    noisy_root: Path,
    enhanced_root: Path,
    selected_noisy_files: list[str],
) -> Path:
    tmp_noisy_root = enhanced_root / "_sgmse_tmp_input" / "noisy"
    if tmp_noisy_root.parent.exists():
        shutil.rmtree(tmp_noisy_root.parent)
    tmp_noisy_root.mkdir(parents=True, exist_ok=True)

    for i, noisy_file in enumerate(selected_noisy_files):
        src = Path(noisy_file).resolve()
        rel = src.relative_to(noisy_root)
        dst = tmp_noisy_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)

        if args.enable_time_holes:
            audio, sr = sf.read(str(src), dtype="float32")
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            holed = apply_time_holes(audio, sr, args.hole_interval_ms, args.hole_length_ms, args.hole_seed + i)
            sf.write(str(dst), holed, sr)
        else:
            shutil.copy2(str(src), str(dst))

    return tmp_noisy_root


def main() -> None:
    args = parse_args()

    filepaths = create_filepaths(args.root_dir, args.subset, args.extension)
    noisy_files = filepaths["noisy"]
    selected_noisy_files = select_files_by_range(noisy_files, args.start_idx, args.end_idx)

    print(f"Found {len(noisy_files)} noisy files.")
    print(
        f"Selected {len(selected_noisy_files)} files "
        f"(start_idx={args.start_idx if args.start_idx is not None else 0}, "
        f"end_idx={args.end_idx if args.end_idx is not None else len(noisy_files)})."
    )
    if not selected_noisy_files:
        raise RuntimeError("No noisy files found. Check root_dir/subset/extension.")

    noisy_root = Path(args.root_dir) / args.subset / "noisy"
    enhanced_root = Path(args.enhanced_dir)
    enhanced_root.mkdir(parents=True, exist_ok=True)
    metadata_csv = enhanced_root / "_enhancement_manifest.csv"

    use_tmp_input = args.enable_time_holes or args.start_idx is not None or args.end_idx is not None
    model_input_noisy_root = noisy_root
    if use_tmp_input:
        model_input_noisy_root = build_selected_noisy_dir(
            args,
            noisy_root.resolve(),
            enhanced_root.resolve(),
            selected_noisy_files,
        )
        print(f"Using temporary model input dir: {model_input_noisy_root}")

    enhancement_cmd = [
        sys.executable,
        str(SGMSE_PROJECT_ROOT / "enhancement.py"),
        "--test_dir",
        str(model_input_noisy_root),
        "--enhanced_dir",
        str(enhanced_root),
        "--ckpt",
        args.ckpt,
        "--sampler_type",
        args.sampler_type,
        "--corrector",
        args.corrector,
        "--corrector_steps",
        str(args.corrector_steps),
        "--snr",
        str(args.snr),
        "--N",
        str(args.N),
        "--device",
        args.device,
        "--t_eps",
        str(args.t_eps),
        "--metadata_csv",
        str(metadata_csv),
    ]
    run_command(enhancement_cmd, "Enhancement")

    print(f"Saved enhanced files to: {enhanced_root}")
    print(f"Saved manifest: {metadata_csv}")


if __name__ == "__main__":
    main()