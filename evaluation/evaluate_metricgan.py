# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from librosa import resample
from tqdm import tqdm


def create_filepaths(root_dir: str, subset: str, extension: str = ".wav") -> dict[str, list[str]]:
    subset_path = os.path.join(root_dir, subset)
    noisy_dir = os.path.join(subset_path, "noisy")
    clean_dir = os.path.join(subset_path, "clean")

    noisy_files: list[str] = []
    clean_files: list[str] = []

    for base, _, files in os.walk(noisy_dir):
        for file_name in files:
            if file_name.endswith(extension):
                noisy_files.append(os.path.join(base, file_name))

    if os.path.isdir(clean_dir):
        for base, _, files in os.walk(clean_dir):
            for file_name in files:
                if file_name.endswith(extension):
                    clean_files.append(os.path.join(base, file_name))

    return {"noisy": sorted(noisy_files), "clean": sorted(clean_files)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MetricGAN+ enhancement and save metadata")
    parser.add_argument("--root_dir", type=str, default=".", help="Root directory with subset folders")
    parser.add_argument("--subset", type=str, default="test", help="Subset name, e.g. test")
    parser.add_argument("--enhanced_dir", type=str, required=True, help="Output directory for enhanced wav files")
    parser.add_argument("--extension", type=str, default=".wav", help="File extension to process")
    parser.add_argument("--start_idx", type=int, default=None, help="Start index (inclusive) in sorted noisy file list")
    parser.add_argument("--end_idx", type=int, default=None, help="End index (exclusive) in sorted noisy file list")
    parser.add_argument("--device", type=str, default="cpu", help="Device used for inference")
    parser.add_argument(
        "--model_source",
        type=str,
        default="speechbrain/metricgan-plus-voicebank",
        help="SpeechBrain model source identifier",
    )
    parser.add_argument(
        "--savedir",
        type=str,
        default="pretrained_models/metricgan-plus-voicebank",
        help="Directory to cache downloaded MetricGAN+ model",
    )
    parser.add_argument("--sample_rate", type=int, default=16000, help="Target sample rate for model input/output")
    parser.add_argument(
        "--input_target_peak",
        type=float,
        default=0.9,
        help="Peak level used to normalize input waveform before inference",
    )
    parser.add_argument(
        "--output_peak_limit",
        type=float,
        default=0.99,
        help="Max absolute peak allowed at output (soft scaling instead of clipping)",
    )
    parser.add_argument(
        "--restore_input_scale",
        action="store_true",
        help="If set, restore original pre-normalization scale after inference",
    )
    parser.add_argument("--enable_time_holes", action="store_true", help="Enable random time-hole cutting before model input")
    parser.add_argument("--hole_interval_ms", type=float, default=1000.0, help="Max one hole per this interval (milliseconds)")
    parser.add_argument("--hole_length_ms", type=float, default=100.0, help="Length of each removed hole (milliseconds)")
    parser.add_argument("--hole_seed", type=int, default=1337, help="Random seed for time-hole placement")
    return parser.parse_args()


def prepare_audio(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    if audio.ndim == 2:
        return audio.mean(axis=1)
    raise ValueError(f"Unsupported audio shape: {audio.shape}")


def peak_normalize(audio: np.ndarray, target_peak: float) -> tuple[np.ndarray, float, float]:
    input_peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
    if input_peak <= 1e-12 or target_peak <= 0:
        return audio, input_peak, 1.0
    scale = target_peak / input_peak
    return audio * scale, input_peak, scale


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


def load_metricgan_model(args: argparse.Namespace):
    # Compatibility shim for torchaudio >=2.10 where list_audio_backends may be missing.
    try:
        import torchaudio  # type: ignore[import-not-found]

        if not hasattr(torchaudio, "list_audio_backends"):
            torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]
    except Exception:
        pass

    try:
        from speechbrain.inference.enhancement import SpectralMaskEnhancement  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "SpeechBrain is not installed. Install it with: pip install speechbrain"
        ) from exc

    run_opts = {"device": args.device}
    return SpectralMaskEnhancement.from_hparams(
        source=args.model_source,
        savedir=args.savedir,
        run_opts=run_opts,
    )


def main() -> None:
    args = parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, switching to CPU.")
        args.device = "cpu"

    root_dir = Path(args.root_dir).resolve()
    noisy_root = root_dir / args.subset / "noisy"
    enhanced_root = Path(args.enhanced_dir).resolve()
    enhanced_root.mkdir(parents=True, exist_ok=True)

    filepaths = create_filepaths(str(root_dir), args.subset, args.extension)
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

    enhance_model = load_metricgan_model(args)

    rows: list[dict[str, str]] = []
    for i, noisy_file in enumerate(tqdm(selected_noisy_files, desc="MetricGAN+ enhancement")):
        noisy_path = Path(noisy_file).resolve()
        rel_path = noisy_path.relative_to(noisy_root)
        out_path = enhanced_root / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

        audio, sr = sf.read(str(noisy_path), dtype="float32")
        audio = prepare_audio(audio)
        original_len = int(audio.shape[0])

        if sr != args.sample_rate:
            audio = resample(audio, orig_sr=sr, target_sr=args.sample_rate)

        if args.enable_time_holes:
            audio = apply_time_holes(audio, args.sample_rate, args.hole_interval_ms, args.hole_length_ms, args.hole_seed + i)

        audio_norm, input_peak_before_norm, input_scale = peak_normalize(audio, args.input_target_peak)
        noisy_tensor = torch.from_numpy(audio_norm).float().unsqueeze(0)

        start = time.perf_counter()
        with torch.no_grad():
            enhanced_tensor = enhance_model.enhance_batch(noisy_tensor, lengths=torch.tensor([1.0]))
        eval_time_seconds = time.perf_counter() - start

        enhanced = enhanced_tensor.squeeze(0).detach().cpu().numpy()

        if args.restore_input_scale and input_scale > 1e-12:
            enhanced = enhanced / input_scale

        output_peak_before_limit = float(np.max(np.abs(enhanced))) if enhanced.size > 0 else 0.0
        output_gain_applied = 1.0
        if args.output_peak_limit > 0 and output_peak_before_limit > args.output_peak_limit:
            output_gain_applied = args.output_peak_limit / output_peak_before_limit
            enhanced = enhanced * output_gain_applied

        output_peak_after_limit = float(np.max(np.abs(enhanced))) if enhanced.size > 0 else 0.0
        enhanced = np.clip(enhanced, -1.0, 1.0)

        sf.write(str(out_path), enhanced, args.sample_rate)

        duration_seconds = float(enhanced.shape[0] / args.sample_rate) if args.sample_rate > 0 else 0.0
        rtf = eval_time_seconds / duration_seconds if duration_seconds > 0 else 0.0

        rows.append(
            {
                "input_noisy": str(noisy_path),
                "output_enhanced": str(out_path),
                "relative_path": str(rel_path),
                "input_sample_rate_hz": str(sr),
                "output_sample_rate_hz": str(args.sample_rate),
                "input_num_samples": str(original_len),
                "output_num_samples": str(enhanced.shape[0]),
                "input_peak_before_norm": f"{input_peak_before_norm:.6f}",
                "input_scale_applied": f"{input_scale:.6f}",
                "restore_input_scale": str(args.restore_input_scale),
                "time_holes_enabled": str(args.enable_time_holes),
                "hole_interval_ms": f"{args.hole_interval_ms:.3f}",
                "hole_length_ms": f"{args.hole_length_ms:.3f}",
                "output_peak_before_limit": f"{output_peak_before_limit:.6f}",
                "output_peak_after_limit": f"{output_peak_after_limit:.6f}",
                "output_gain_applied": f"{output_gain_applied:.6f}",
                "evaluation_time_seconds": f"{eval_time_seconds:.6f}",
                "audio_duration_seconds": f"{duration_seconds:.6f}",
                "real_time_factor": f"{rtf:.6f}",
            }
        )

    manifest_path = enhanced_root / "_enhancement_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "input_noisy",
                "output_enhanced",
                "relative_path",
                "input_sample_rate_hz",
                "output_sample_rate_hz",
                "input_num_samples",
                "output_num_samples",
                "input_peak_before_norm",
                "input_scale_applied",
                "restore_input_scale",
                "time_holes_enabled",
                "hole_interval_ms",
                "hole_length_ms",
                "output_peak_before_limit",
                "output_peak_after_limit",
                "output_gain_applied",
                "evaluation_time_seconds",
                "audio_duration_seconds",
                "real_time_factor",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved enhanced files to: {enhanced_root}")
    print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
