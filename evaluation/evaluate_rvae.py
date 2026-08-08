# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Run RVAE (DVAE_SE) speech enhancement on a test or blind set.

RVAE uses unsupervised VEM (Variational EM) at inference time: model weights
are partially adapted per file. This is significantly slower than feed-forward
models — each file requires `niter` VEM iterations.

Pretrained checkpoint (VoiceBank-DEMAND) is shipped inside the cloned repo at
`DVAE_SE/trained_models/vb_rvae/RVAE_final_epoch277.pt` together with the
`config.ini` describing model + STFT params.
"""
import argparse
import csv
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm


# DVAE_SE repo lives next to this script's parent (project root).
REPO_ROOT = Path(__file__).resolve().parents[1]
DVAE_REPO = REPO_ROOT / "DVAE_SE"


def _install_pypesq_stub() -> None:
	"""src/utils/__init__ imports eval_metric which hard-imports pypesq, pesq, pystoi.

	We never call those metrics (we compute metrics elsewhere via
	calculate_metrics.py), so no-op stubs are sufficient and avoid pulling
	these libraries into our environment.
	"""
	for name in ("pypesq", "pesq", "pystoi"):
		if name in sys.modules:
			continue
		mod = types.ModuleType(name)
		if name == "pystoi":
			mod.stoi = lambda *a, **k: 0.0
		else:
			mod.pesq = lambda *a, **k: 0.0
		sys.modules[name] = mod


def _import_dvae():
	"""Make DVAE_SE importable and return (build_RVAE, VEM, myconf)."""
	_install_pypesq_stub()
	if str(DVAE_REPO) not in sys.path:
		sys.path.insert(0, str(DVAE_REPO))
	from src.model import build_RVAE  # type: ignore[import-not-found]
	from src.se.em_algorithm import VEM  # type: ignore[import-not-found]
	from src.utils.read_config import myconf  # type: ignore[import-not-found]
	return build_RVAE, VEM, myconf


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
	parser = argparse.ArgumentParser(description="Run RVAE (DVAE_SE) enhancement and write manifest")
	parser.add_argument("--root_dir", type=str, default=".", help="Root directory with subset folders")
	parser.add_argument("--subset", type=str, default="test", help="Subset name, e.g. test")
	parser.add_argument("--enhanced_dir", type=str, required=True, help="Output directory for enhanced wav files")
	parser.add_argument("--extension", type=str, default=".wav", help="File extension to process")
	parser.add_argument("--start_idx", type=int, default=None, help="Start index (inclusive)")
	parser.add_argument("--end_idx", type=int, default=None, help="End index (exclusive)")
	parser.add_argument("--device", type=str, default="cpu", help="Device for inference (cpu/cuda/mps)")

	# RVAE checkpoint + config (VoiceBank-DEMAND trained, ships with DVAE_SE repo).
	parser.add_argument(
		"--saved_model",
		type=str,
		default=str(DVAE_REPO / "trained_models" / "vb_rvae"),
		help="Directory containing config.ini and RVAE_final_*.pt",
	)
	parser.add_argument(
		"--state_dict_file",
		type=str,
		default="RVAE_final_epoch277.pt",
		help="Checkpoint file name (relative to saved_model)",
	)

	# VEM hyperparameters (defaults match the canonical SE values from the repo).
	parser.add_argument("--niter", type=int, default=200, help="Number of VEM iterations per file")
	parser.add_argument("--nmf_rank", type=int, default=8, help="NMF rank for noise model")
	parser.add_argument("--nepochs_E_step", type=int, default=1, help="E-step gradient epochs per VEM iter")
	parser.add_argument("--nsamples_E_step", type=int, default=1, help="Latent samples in E-step")
	parser.add_argument("--nsamples_WF", type=int, default=1, help="Latent samples for Wiener filter")
	parser.add_argument("--lr", type=float, default=1e-3, help="Encoder learning rate during VEM")
	parser.add_argument("--seed", type=int, default=123456789, help="Random seed for reproducibility")

	# Time-hole augmentation (same semantics as evaluate_cleanunet.py / evaluate_sgmse.py).
	parser.add_argument("--enable_time_holes", action="store_true", help="Cut random gaps before model input")
	parser.add_argument("--hole_interval_ms", type=float, default=1000.0, help="One hole per this interval (ms)")
	parser.add_argument("--hole_length_ms", type=float, default=100.0, help="Length of each removed hole (ms)")
	parser.add_argument("--hole_seed", type=int, default=1337, help="Random seed for hole placement")

	# RVAE numerical stability: with exact-zero hole segments the |X|^2 spectrogram has
	# all-zero columns. VEM divides by sums of Vx^-1 / Vx^-2 derived from those zeros and
	# collapses (output becomes silence). Flooring |X|^2 keeps the model + NMF stable
	# without changing the input audio passed to other models.
	parser.add_argument(
		"--xabs2_floor",
		type=float,
		default=1e-8,
		help="Minimum value for |X|^2 inside VEM (prevents collapse on exact-zero hole frames)",
	)

	return parser.parse_args()


def prepare_audio(audio: np.ndarray) -> np.ndarray:
	if audio.ndim == 1:
		return audio
	if audio.ndim == 2:
		return audio.mean(axis=1)
	raise ValueError(f"Unsupported audio shape: {audio.shape}")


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


def compute_stft_params(cfg) -> dict:
	wlen_sec = cfg.getfloat("STFT", "wlen_sec")
	hop_percent = cfg.getfloat("STFT", "hop_percent")
	fs = cfg.getint("STFT", "fs")
	zp_percent = cfg.getint("STFT", "zp_percent")
	wlen = wlen_sec * fs
	wlen = int(np.power(2, np.ceil(np.log2(wlen))))
	hop = int(hop_percent * wlen)
	nfft = wlen + zp_percent * wlen
	win = np.sin(np.arange(0.5, wlen + 0.5) / wlen * np.pi)
	return {"fs": fs, "wlen": wlen, "hop": hop, "nfft": nfft, "win": win}


def build_model(args, build_RVAE, myconf, device: torch.device):
	cfg_path = Path(args.saved_model) / "config.ini"
	if not cfg_path.exists():
		raise RuntimeError(f"Missing RVAE config.ini: {cfg_path}")

	cfg = myconf()
	cfg.read(str(cfg_path))
	model_name = cfg.get("Network", "name")
	if model_name != "RVAE":
		raise RuntimeError(f"Expected RVAE config, got: {model_name}")

	model = build_RVAE(cfg=cfg, device=device)
	ckpt_path = Path(args.saved_model) / args.state_dict_file
	if not ckpt_path.exists():
		raise RuntimeError(f"Missing checkpoint: {ckpt_path}")
	state = torch.load(str(ckpt_path), map_location=device)
	model.load_state_dict(state)
	beta = cfg.getfloat("Training", "beta")
	stft = compute_stft_params(cfg)
	return model, cfg, beta, stft, ckpt_path


def freeze_layers_except_encoder(model) -> None:
	"""Match enhancement.enhance(): freeze all params then re-enable encoder layers."""
	for p in model.parameters():
		p.requires_grad = False
	for layer in [
		model.mlp_x_gx,
		model.rnn_g_x,
		model.mlp_z_gz,
		model.rnn_g_z,
		model.mlp_g_z,
		model.inf_mean,
		model.inf_logvar,
	]:
		for p in layer.parameters():
			p.requires_grad = True


def enhance_one_file(
	src_path: Path,
	out_path: Path,
	args,
	build_RVAE,
	VEM,
	myconf,
	device: torch.device,
	stft: dict,
	file_index: int,
) -> dict:
	import librosa  # local import keeps cold-start light if module already loaded

	audio, sr_in = sf.read(str(src_path), dtype="float32")
	audio = prepare_audio(audio)
	original_len = int(audio.shape[0])

	if sr_in != stft["fs"]:
		audio = librosa.resample(audio, orig_sr=sr_in, target_sr=stft["fs"])

	if args.enable_time_holes:
		audio = apply_time_holes(
			audio, stft["fs"], args.hole_interval_ms, args.hole_length_ms, args.hole_seed + file_index
		)

	# Match enhancement.enhance(): peak-normalize whole mixture by max(|x|).
	peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
	if peak > 0:
		audio = audio / peak

	# Build a fresh model per file because VEM updates encoder weights.
	model, _, beta, _, _ = build_model(args, build_RVAE, myconf, device)
	freeze_layers_except_encoder(model)
	optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

	X = librosa.stft(
		audio,
		n_fft=stft["nfft"],
		hop_length=stft["hop"],
		win_length=stft["wlen"],
		window=stft["win"],
	)
	F, N = X.shape
	eps = np.finfo(float).eps
	W_init = np.maximum(np.random.rand(F, args.nmf_rank), eps)
	H_init = np.maximum(np.random.rand(args.nmf_rank, N), eps)
	g_init = np.ones(N)

	vem = VEM(
		X=X,
		W=W_init,
		H=H_init,
		g=g_init,
		dvae=model,
		optimizer=optimizer,
		beta=beta,
		niter=args.niter,
		lr=args.lr,
		nepochs_E_step=args.nepochs_E_step,
		nsamples_E_step=args.nsamples_E_step,
		nsamples_WF=args.nsamples_WF,
		device=device,
	)

	if args.xabs2_floor > 0:
		vem.X_abs_2 = torch.clamp(vem.X_abs_2, min=args.xabs2_floor)

	start = time.perf_counter()
	vem.run_EM()
	eval_time_seconds = time.perf_counter() - start

	S_hat = vem.S_hat
	s_hat = librosa.istft(
		S_hat,
		hop_length=stft["hop"],
		win_length=stft["wlen"],
		window=stft["win"],
		length=audio.shape[0],
	).astype(np.float32)

	out_path.parent.mkdir(parents=True, exist_ok=True)
	sf.write(str(out_path), s_hat, stft["fs"])

	duration_seconds = float(s_hat.shape[0] / stft["fs"]) if stft["fs"] > 0 else 0.0
	rtf = eval_time_seconds / duration_seconds if duration_seconds > 0 else 0.0

	# Free per-file resources to avoid GPU/RAM creep across long runs.
	del vem, model, optimizer
	if device.type == "cuda":
		torch.cuda.empty_cache()

	return {
		"input_sample_rate_hz": sr_in,
		"output_sample_rate_hz": stft["fs"],
		"input_num_samples": original_len,
		"output_num_samples": int(s_hat.shape[0]),
		"evaluation_time_seconds": eval_time_seconds,
		"audio_duration_seconds": duration_seconds,
		"real_time_factor": rtf,
	}


def main() -> None:
	args = parse_args()

	device_str = args.device
	if device_str.startswith("cuda") and not torch.cuda.is_available():
		print("CUDA not available, falling back to CPU.")
		device_str = "cpu"
	if device_str == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
		print("MPS not available, falling back to CPU.")
		device_str = "cpu"
	device = torch.device(device_str)

	np.random.seed(args.seed)
	torch.manual_seed(args.seed)
	if device.type == "cuda":
		torch.cuda.manual_seed_all(args.seed)

	build_RVAE, VEM, myconf = _import_dvae()

	root_dir = Path(args.root_dir).resolve()
	noisy_root = (root_dir / args.subset / "noisy").resolve()
	enhanced_root = Path(args.enhanced_dir).resolve()
	enhanced_root.mkdir(parents=True, exist_ok=True)

	filepaths = create_filepaths(str(root_dir), args.subset, args.extension)
	noisy_files = filepaths["noisy"]
	selected = select_files_by_range(noisy_files, args.start_idx, args.end_idx)
	print(f"Found {len(noisy_files)} noisy files; processing {len(selected)} of them.")
	if not selected:
		raise RuntimeError(f"No noisy files under: {noisy_root}")

	# Pre-load model once just to validate config + checkpoint path.
	_, _, _, stft, ckpt_path = build_model(args, build_RVAE, myconf, device)
	print(f"Using checkpoint: {ckpt_path}")
	print(f"STFT: fs={stft['fs']} nfft={stft['nfft']} wlen={stft['wlen']} hop={stft['hop']}")
	print(
		f"VEM: niter={args.niter} nmf_rank={args.nmf_rank} "
		f"nepochs_E_step={args.nepochs_E_step} nsamples_E_step={args.nsamples_E_step} "
		f"nsamples_WF={args.nsamples_WF} lr={args.lr}"
	)

	rows: list[dict[str, str]] = []
	for i, noisy_file in enumerate(tqdm(selected, desc="RVAE enhancement")):
		noisy_path = Path(noisy_file).resolve()
		rel_path = noisy_path.relative_to(noisy_root)
		out_path = enhanced_root / rel_path

		info = enhance_one_file(
			src_path=noisy_path,
			out_path=out_path,
			args=args,
			build_RVAE=build_RVAE,
			VEM=VEM,
			myconf=myconf,
			device=device,
			stft=stft,
			file_index=i,
		)

		rows.append(
			{
				"input_noisy": str(noisy_path),
				"output_enhanced": str(out_path),
				"relative_path": str(rel_path),
				"checkpoint_path": str(ckpt_path),
				"input_sample_rate_hz": str(info["input_sample_rate_hz"]),
				"output_sample_rate_hz": str(info["output_sample_rate_hz"]),
				"input_num_samples": str(info["input_num_samples"]),
				"output_num_samples": str(info["output_num_samples"]),
				"niter": str(args.niter),
				"nmf_rank": str(args.nmf_rank),
				"nepochs_E_step": str(args.nepochs_E_step),
				"nsamples_E_step": str(args.nsamples_E_step),
				"nsamples_WF": str(args.nsamples_WF),
				"lr": f"{args.lr:.6f}",
				"xabs2_floor": f"{args.xabs2_floor:.3e}",
				"time_holes_enabled": str(args.enable_time_holes),
				"hole_interval_ms": f"{args.hole_interval_ms:.3f}",
				"hole_length_ms": f"{args.hole_length_ms:.3f}",
				"evaluation_time_seconds": f"{info['evaluation_time_seconds']:.6f}",
				"audio_duration_seconds": f"{info['audio_duration_seconds']:.6f}",
				"real_time_factor": f"{info['real_time_factor']:.6f}",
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
				"checkpoint_path",
				"input_sample_rate_hz",
				"output_sample_rate_hz",
				"input_num_samples",
				"output_num_samples",
				"niter",
				"nmf_rank",
				"nepochs_E_step",
				"nsamples_E_step",
				"nsamples_WF",
				"lr",
				"xabs2_floor",
				"time_holes_enabled",
				"hole_interval_ms",
				"hole_length_ms",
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
