# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
import argparse
import csv
import importlib
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torchaudio
import torchaudio.functional as AF

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _metrics_core import collect_audio_files, pick_nmr_file, safe_mean, write_csv  # noqa: E402


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description=(
			"Compute speech-quality metrics for noisy/clean/enhanced triplets and save CSV report."
		)
	)
	parser.add_argument("--noisy_dir", type=str, required=True, help="Root directory with noisy files")
	parser.add_argument("--clean_dir", type=str, required=True, help="Root directory with clean files")
	parser.add_argument(
		"--hfg_clean_dir",
		type=str,
		default=None,
		help=(
			"Optional directory with clean files passed through HiFi-GAN (mel→vocoder). "
			"When provided, intrusive metrics (PESQ/STOI/ESTOI/SI-SDR/SI-SNR/C-SI-SNR) "
			"will also be computed using this signal as the reference, with column suffix '_vs_hfg'."
		),
	)
	parser.add_argument(
		"--enhanced_dir",
		type=str,
		required=True,
		help="Root directory with enhanced files (model outputs)",
	)
	parser.add_argument("--output_csv", type=str, required=True, help="Output CSV path")
	parser.add_argument(
		"--extensions",
		type=str,
		default=".wav,.flac",
		help="Comma-separated extensions to scan",
	)
	parser.add_argument(
		"--nmr_dir",
		type=str,
		default=None,
		help=(
			"Optional directory with Non-Matching Reference files for SQUIM MOS. "
			"If missing, clean file will be used as fallback reference."
		),
	)
	parser.add_argument(
		"--device",
		type=str,
		default="cpu",
		help='Device for metrics/models: "cpu", "cuda", "cuda:0"',
	)
	parser.add_argument(
		"--dnsmos_fs",
		type=int,
		default=16000,
		help="DNSMOS sampling frequency passed to DeepNoiseSuppressionMeanOpinionScore",
	)
	parser.add_argument(
		"--dnsmos_personalized",
		action="store_true",
		help="Enable personalized DNSMOS model variant",
	)
	parser.add_argument(
		"--c_si_snr_zero_mean",
		action="store_true",
		help="Use zero_mean=True for ComplexScaleInvariantSignalNoiseRatio",
	)
	parser.add_argument(
		"--seed",
		type=int,
		default=1337,
		help="Random seed for deterministic NMR sampling",
	)
	parser.add_argument(
		"--strict",
		action="store_true",
		help="Fail if any file pair is missing instead of skipping",
	)
	return parser.parse_args()


def collect_enhanced_files(enhanced_dir: Path, extensions: tuple[str, ...]) -> tuple[dict[str, Path], str | None]:
	"""Collect enhanced files, preferring manifest-based mapping when available.

	Some enhancement scripts (e.g. CDiffuSE) may transform output filenames internally
	and then store the original dataset mapping in _enhancement_manifest.csv.
	"""
	manifest_path = enhanced_dir / "_enhancement_manifest.csv"
	if manifest_path.exists():
		mapped: dict[str, Path] = {}
		with manifest_path.open("r", newline="", encoding="utf-8") as f:
			reader = csv.DictReader(f)
			for row in reader:
				rel_key = str(row.get("relative_path", "")).strip().replace("\\", "/")
				output_path_raw = str(row.get("output_enhanced", "")).strip()
				if not rel_key or not output_path_raw:
					continue

				output_path = Path(output_path_raw)
				if not output_path.is_absolute():
					output_path = (enhanced_dir / output_path).resolve()
				else:
					output_path = output_path.resolve()

				if not output_path.exists():
					continue
				if output_path.suffix.lower() not in extensions:
					continue

				mapped[rel_key] = output_path

		if mapped:
			return mapped, f"manifest:{manifest_path}"

	return collect_audio_files(enhanced_dir, extensions), None


def build_basename_index(mapping: dict[str, Path]) -> dict[str, list[tuple[str, Path]]]:
	idx: dict[str, list[tuple[str, Path]]] = defaultdict(list)
	for rel_key, path in mapping.items():
		idx[path.name].append((rel_key, path))
	return idx


def build_stem_index(mapping: dict[str, Path]) -> dict[str, list[tuple[str, Path]]]:
	idx: dict[str, list[tuple[str, Path]]] = defaultdict(list)
	for rel_key, path in mapping.items():
		idx[path.stem].append((rel_key, path))
	return idx


def to_mono(waveform: torch.Tensor) -> torch.Tensor:
	if waveform.ndim != 2:
		raise ValueError(f"Expected waveform shape [channels, time], got {tuple(waveform.shape)}")
	if waveform.shape[0] == 1:
		return waveform
	return waveform.mean(dim=0, keepdim=True)


def load_mono(path: Path) -> tuple[torch.Tensor, int]:
	waveform, sample_rate = torchaudio.load(str(path))
	waveform = to_mono(waveform).float()
	return waveform, int(sample_rate)


def resample_if_needed(waveform: torch.Tensor, sr_in: int, sr_out: int) -> torch.Tensor:
	if sr_in == sr_out:
		return waveform
	return AF.resample(waveform, sr_in, sr_out)


def align_pair(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
	n = min(a.shape[-1], b.shape[-1])
	if n <= 0:
		raise ValueError("Waveform has zero length after alignment")
	return a[..., :n], b[..., :n]


def tensor_to_float(x: torch.Tensor | float | int) -> float:
	if isinstance(x, torch.Tensor):
		if x.numel() == 0:
			return float("nan")
		return float(x.detach().cpu().reshape(-1)[0].item())
	return float(x)


class MetricsRunner:
	def __init__(
		self,
		device: torch.device,
		nmr_path: Path | None = None,
		dnsmos_fs: int = 16000,
		dnsmos_personalized: bool = False,
		c_si_snr_zero_mean: bool = False,
	):
		self.device = device
		self.nmr_path = nmr_path
		self.dnsmos_fs = dnsmos_fs
		self.dnsmos_personalized = dnsmos_personalized
		self.c_si_snr_zero_mean = c_si_snr_zero_mean

		self.tm_c_si_snr = None
		self.tm_dnsmos = None
		self.tm_pesq = None
		self.tm_si_sdr = None
		self.tm_si_snr = None
		self.tm_stoi = None
		self.tm_estoi = None

		self.squim_objective = None
		self.squim_subjective = None

		self.notes: list[str] = []
		self._nmr_cache: torch.Tensor | None = None

		self._init_torchmetrics()
		self._init_squim()

	def _note(self, text: str) -> None:
		self.notes.append(text)
		print(f"[info] {text}")

	def _safe_import(self, module_name: str):
		try:
			return importlib.import_module(module_name)
		except Exception as exc:
			self._note(f"Import failed: {module_name} ({exc})")
			return None

	def _init_torchmetrics(self) -> None:
		tm_audio = self._safe_import("torchmetrics.audio")
		if tm_audio is None:
			return

		try:
			self.tm_si_snr = tm_audio.ScaleInvariantSignalNoiseRatio().to(self.device)
		except Exception as exc:
			self._note(f"SI-SNR unavailable: {exc}")

		try:
			self.tm_si_sdr = tm_audio.ScaleInvariantSignalDistortionRatio().to(self.device)
		except Exception as exc:
			self._note(f"SI-SDR unavailable: {exc}")

		try:
			pesq_mod = self._safe_import("torchmetrics.audio.pesq")
			if pesq_mod is not None:
				self.tm_pesq = pesq_mod.PerceptualEvaluationSpeechQuality(16000, "wb").to(self.device)
		except Exception as exc:
			self._note(f"PESQ unavailable (missing pesq dependency?): {exc}")

		try:
			stoi_mod = self._safe_import("torchmetrics.audio.stoi")
			if stoi_mod is not None:
				self.tm_stoi = stoi_mod.ShortTimeObjectiveIntelligibility(fs=16000, extended=False).to(self.device)
				self.tm_estoi = stoi_mod.ShortTimeObjectiveIntelligibility(fs=16000, extended=True).to(self.device)
		except Exception as exc:
			self._note(f"STOI/ESTOI unavailable (missing pystoi dependency?): {exc}")

		try:
			if hasattr(tm_audio, "ComplexScaleInvariantSignalNoiseRatio"):
				self.tm_c_si_snr = tm_audio.ComplexScaleInvariantSignalNoiseRatio(
					zero_mean=self.c_si_snr_zero_mean,
				).to(self.device)
			else:
				self._note("C-SI-SNR class not available in current TorchMetrics version")
		except Exception as exc:
			self._note(f"C-SI-SNR unavailable: {exc}")

		try:
			dnsmos_mod = self._safe_import("torchmetrics.audio.dnsmos")
			if dnsmos_mod is not None and hasattr(dnsmos_mod, "DeepNoiseSuppressionMeanOpinionScore"):
				self.tm_dnsmos = dnsmos_mod.DeepNoiseSuppressionMeanOpinionScore(
					fs=self.dnsmos_fs,
					personalized=self.dnsmos_personalized,
				).to(self.device)
			else:
				self._note("DNSMOS class not available in current TorchMetrics version")
		except Exception as exc:
			self._note(f"DNSMOS unavailable: {exc}")

	def _init_squim(self) -> None:
		try:
			from torchaudio.pipelines import SQUIM_OBJECTIVE, SQUIM_SUBJECTIVE

			self.squim_objective = SQUIM_OBJECTIVE.get_model().to(self.device).eval()
			self.squim_subjective = SQUIM_SUBJECTIVE.get_model().to(self.device).eval()
		except Exception as exc:
			self._note(f"SQUIM unavailable: {exc}")

	def _get_nmr(self, clean_16k: torch.Tensor) -> torch.Tensor:
		if self._nmr_cache is not None:
			return self._nmr_cache

		if self.nmr_path is not None:
			nmr_wave, nmr_sr = load_mono(self.nmr_path)
			nmr_wave = resample_if_needed(nmr_wave, nmr_sr, 16000)
			self._nmr_cache = nmr_wave.to(self.device)
			return self._nmr_cache

		# Fallback: use clean speech if no external non-matching reference is provided.
		self._nmr_cache = clean_16k.to(self.device)
		return self._nmr_cache

	def _compute_tm_c_si_snr(self, enhanced_16k: torch.Tensor, clean_16k: torch.Tensor) -> float:
		if self.tm_c_si_snr is None:
			return float("nan")
		n_fft = 512
		hop = 128
		window = torch.hann_window(n_fft, device=enhanced_16k.device)
		pred_c = torch.stft(
			enhanced_16k.squeeze(0),
			n_fft=n_fft,
			hop_length=hop,
			win_length=n_fft,
			window=window,
			return_complex=True,
		).unsqueeze(0)
		targ_c = torch.stft(
			clean_16k.squeeze(0),
			n_fft=n_fft,
			hop_length=hop,
			win_length=n_fft,
			window=window,
			return_complex=True,
		).unsqueeze(0)
		score = self.tm_c_si_snr(pred_c, targ_c)
		return tensor_to_float(score)

	# ---- Intrusive metric block (callable for many (pred, ref) pairs) -------
	INTRUSIVE_BASE_KEYS: tuple[str, ...] = (
		"tm_pesq",
		"tm_stoi",
		"tm_estoi",
		"tm_si_sdr",
		"tm_si_snr",
		"tm_c_si_snr",
	)

	def _compute_intrusive_block(
		self,
		pred_16k: torch.Tensor,
		ref_16k: torch.Tensor,
	) -> dict[str, float]:
		"""Liczy zestaw metryk referencyjnych (PESQ/STOI/ESTOI/SI-SDR/SI-SNR/C-SI-SNR).

		Oczekuje tensorów już zresamplowanych do 16 kHz; wewnętrznie wykonuje
		wyrównanie długości i wszystkie 6 metryk; zwraca słownik z kluczami
		identycznymi jak nazwy bazowe (bez sufiksu) – wołający dopisuje sufiks.
		"""
		pred, ref = align_pair(pred_16k.to(self.device), ref_16k.to(self.device))
		out = {k: float("nan") for k in self.INTRUSIVE_BASE_KEYS}

		if self.tm_si_snr is not None:
			try:
				out["tm_si_snr"] = tensor_to_float(self.tm_si_snr(pred, ref))
			except Exception:
				pass
		if self.tm_si_sdr is not None:
			try:
				out["tm_si_sdr"] = tensor_to_float(self.tm_si_sdr(pred, ref))
			except Exception:
				pass
		if self.tm_pesq is not None:
			try:
				out["tm_pesq"] = tensor_to_float(self.tm_pesq(pred, ref))
			except Exception:
				pass
		if self.tm_stoi is not None:
			try:
				out["tm_stoi"] = tensor_to_float(self.tm_stoi(pred, ref))
			except Exception:
				pass
		if self.tm_estoi is not None:
			try:
				out["tm_estoi"] = tensor_to_float(self.tm_estoi(pred, ref))
			except Exception:
				pass
		if self.tm_c_si_snr is not None:
			try:
				out["tm_c_si_snr"] = self._compute_tm_c_si_snr(pred, ref)
			except Exception:
				pass
		return out

	@classmethod
	def intrusive_keys_for(cls, prefix: str, suffix: str) -> list[str]:
		return [f"{prefix}{k}{suffix}" for k in cls.INTRUSIVE_BASE_KEYS]

	def compute(
		self,
		noisy: torch.Tensor,
		noisy_sr: int,
		clean: torch.Tensor,
		clean_sr: int,
		enhanced: torch.Tensor,
		enhanced_sr: int,
		hfg_clean: torch.Tensor | None = None,
		hfg_clean_sr: int | None = None,
	) -> dict[str, float]:
		out: dict[str, float] = {
			# Bazowe nazwy (enhanced vs clean) – kompatybilność wsteczna
			"tm_c_si_snr": float("nan"),
			"tm_dnsmos_p808_mos": float("nan"),
			"tm_dnsmos_mos_sig": float("nan"),
			"tm_dnsmos_mos_bak": float("nan"),
			"tm_dnsmos_mos_ovr": float("nan"),
			"tm_pesq": float("nan"),
			"tm_si_sdr": float("nan"),
			"tm_si_snr": float("nan"),
			"tm_stoi": float("nan"),
			"tm_estoi": float("nan"),
			"squim_pesq": float("nan"),
			"squim_stoi": float("nan"),
			"squim_estoi": float("nan"),
			"squim_si_sdr": float("nan"),
			"squim_mos": float("nan"),
		}
		# Warianty: enhanced vs HiFi-GAN-clean, noisy vs clean, noisy vs HiFi-GAN-clean
		for key in self.intrusive_keys_for("", "_vs_hfg"):
			out[key] = float("nan")
		for key in self.intrusive_keys_for("noisy_", "_vs_clean"):
			out[key] = float("nan")
		for key in self.intrusive_keys_for("noisy_", "_vs_hfg"):
			out[key] = float("nan")

		clean_16k = resample_if_needed(clean, clean_sr, 16000).to(self.device)
		enhanced_16k = resample_if_needed(enhanced, enhanced_sr, 16000).to(self.device)
		noisy_16k = resample_if_needed(noisy, noisy_sr, 16000).to(self.device)
		hfg_clean_16k: torch.Tensor | None = None
		if hfg_clean is not None and hfg_clean_sr is not None:
			hfg_clean_16k = resample_if_needed(hfg_clean, hfg_clean_sr, 16000).to(self.device)

		# (1) Enhanced vs clean – bazowe kolumny
		base_block = self._compute_intrusive_block(enhanced_16k, clean_16k)
		for k, v in base_block.items():
			out[k] = v

		# (2) Enhanced vs HiFi-GAN-clean -> sufiks `_vs_hfg`
		if hfg_clean_16k is not None:
			hfg_block = self._compute_intrusive_block(enhanced_16k, hfg_clean_16k)
			for k, v in hfg_block.items():
				out[f"{k}_vs_hfg"] = v

		# (3) Noisy vs clean -> prefiks `noisy_`, sufiks `_vs_clean`
		noisy_clean_block = self._compute_intrusive_block(noisy_16k, clean_16k)
		for k, v in noisy_clean_block.items():
			out[f"noisy_{k}_vs_clean"] = v

		# (4) Noisy vs HiFi-GAN-clean -> prefiks `noisy_`, sufiks `_vs_hfg`
		if hfg_clean_16k is not None:
			noisy_hfg_block = self._compute_intrusive_block(noisy_16k, hfg_clean_16k)
			for k, v in noisy_hfg_block.items():
				out[f"noisy_{k}_vs_hfg"] = v

		# Bezreferencyjne (DNSMOS, SQUIM) – zależą tylko od enhanced
		if self.tm_dnsmos is not None:
			try:
				enhanced_dns = resample_if_needed(enhanced, enhanced_sr, self.dnsmos_fs).to(self.device)
				dns_out = self.tm_dnsmos(enhanced_dns)
				if isinstance(dns_out, torch.Tensor):
					dns_flat = dns_out.detach().cpu().reshape(-1).tolist()
					if len(dns_flat) >= 4:
						out["tm_dnsmos_p808_mos"] = float(dns_flat[0])
						out["tm_dnsmos_mos_sig"] = float(dns_flat[1])
						out["tm_dnsmos_mos_bak"] = float(dns_flat[2])
						out["tm_dnsmos_mos_ovr"] = float(dns_flat[3])
			except Exception:
				pass

		if self.squim_objective is not None:
			try:
				with torch.no_grad():
					obj_out = self.squim_objective(enhanced_16k)
				if isinstance(obj_out, (tuple, list)):
					if len(obj_out) >= 1:
						out["squim_stoi"] = tensor_to_float(obj_out[0])
					if len(obj_out) >= 2:
						out["squim_pesq"] = tensor_to_float(obj_out[1])
					if len(obj_out) >= 3:
						out["squim_si_sdr"] = tensor_to_float(obj_out[2])
					if len(obj_out) >= 4:
						out["squim_estoi"] = tensor_to_float(obj_out[3])
				elif isinstance(obj_out, torch.Tensor):
					if obj_out.ndim == 2 and obj_out.shape[1] >= 3:
						out["squim_stoi"] = tensor_to_float(obj_out[:, 0])
						out["squim_pesq"] = tensor_to_float(obj_out[:, 1])
						out["squim_si_sdr"] = tensor_to_float(obj_out[:, 2])
						if obj_out.shape[1] >= 4:
							out["squim_estoi"] = tensor_to_float(obj_out[:, 3])
			except Exception:
				pass

		if self.squim_subjective is not None:
			try:
				nmr = self._get_nmr(clean_16k)
				nmr = nmr.to(self.device)
				nmr = align_pair(nmr, enhanced_16k)[0]
				with torch.no_grad():
					mos = self.squim_subjective(enhanced_16k, nmr)
				out["squim_mos"] = tensor_to_float(mos)
			except Exception:
				pass

		_ = noisy_16k  # zachowuje dotychczasowe API (zmienna używana wyżej)
		return out


def match_triplets(
	noisy_map: dict[str, Path],
	clean_map: dict[str, Path],
	enhanced_map: dict[str, Path],
	strict: bool,
	hfg_clean_map: dict[str, Path] | None = None,
) -> tuple[list[tuple[str, Path, Path, Path, Path | None]], list[str]]:
	pairs: list[tuple[str, Path, Path, Path, Path | None]] = []
	issues: list[str] = []

	noisy_by_name = build_basename_index(noisy_map)
	clean_by_name = build_basename_index(clean_map)
	noisy_by_stem = build_stem_index(noisy_map)
	clean_by_stem = build_stem_index(clean_map)
	hfg_by_name: dict[str, list[tuple[str, Path]]] = (
		build_basename_index(hfg_clean_map) if hfg_clean_map else {}
	)
	hfg_by_stem: dict[str, list[tuple[str, Path]]] = (
		build_stem_index(hfg_clean_map) if hfg_clean_map else {}
	)

	for rel_key, enhanced_path in sorted(enhanced_map.items()):
		noisy_path = noisy_map.get(rel_key)
		clean_path = clean_map.get(rel_key)
		hfg_clean_path = hfg_clean_map.get(rel_key) if hfg_clean_map else None

		if noisy_path is None:
			cands = noisy_by_name.get(enhanced_path.name, [])
			if len(cands) == 1:
				noisy_path = cands[0][1]
			elif len(cands) == 0:
				stem_cands = noisy_by_stem.get(enhanced_path.stem, [])
				if len(stem_cands) == 1:
					noisy_path = stem_cands[0][1]

		if clean_path is None:
			cands = clean_by_name.get(enhanced_path.name, [])
			if len(cands) == 1:
				clean_path = cands[0][1]
			elif len(cands) == 0:
				stem_cands = clean_by_stem.get(enhanced_path.stem, [])
				if len(stem_cands) == 1:
					clean_path = stem_cands[0][1]

		if noisy_path is None or clean_path is None:
			msg = f"Missing pair for {rel_key}: noisy={noisy_path is not None}, clean={clean_path is not None}"
			issues.append(msg)
			if strict:
				raise RuntimeError(msg)
			continue

		if hfg_clean_map is not None and hfg_clean_path is None:
			cands = hfg_by_name.get(enhanced_path.name, [])
			if len(cands) == 1:
				hfg_clean_path = cands[0][1]
			elif len(cands) == 0:
				stem_cands = hfg_by_stem.get(enhanced_path.stem, [])
				if len(stem_cands) == 1:
					hfg_clean_path = stem_cands[0][1]
			# Fallback: spróbuj dopasować po nazwie czystego pliku (np. clean_aligned)
			if hfg_clean_path is None and clean_path is not None:
				cands = hfg_by_name.get(clean_path.name, [])
				if len(cands) == 1:
					hfg_clean_path = cands[0][1]
				elif len(cands) == 0:
					stem_cands = hfg_by_stem.get(clean_path.stem, [])
					if len(stem_cands) == 1:
						hfg_clean_path = stem_cands[0][1]
			if hfg_clean_path is None:
				issues.append(f"Missing hfg_clean for {rel_key}")
				# Nie blokujemy procesowania – hfg metryki będą NaN dla tego rekordu.

		pairs.append((rel_key, noisy_path, clean_path, enhanced_path, hfg_clean_path))

	return pairs, issues


def _all_metric_keys() -> list[str]:
	"""Pełna lista nazw kolumn metryk (bez kolumn meta) używana w summary i error fill."""
	base = [
		"tm_c_si_snr",
		"tm_dnsmos_p808_mos",
		"tm_dnsmos_mos_sig",
		"tm_dnsmos_mos_bak",
		"tm_dnsmos_mos_ovr",
		"tm_pesq",
		"tm_si_sdr",
		"tm_si_snr",
		"tm_stoi",
		"tm_estoi",
		"squim_pesq",
		"squim_stoi",
		"squim_estoi",
		"squim_si_sdr",
		"squim_mos",
	]
	intrusive_extra = list(MetricsRunner.intrusive_keys_for("", "_vs_hfg"))
	noisy_clean = list(MetricsRunner.intrusive_keys_for("noisy_", "_vs_clean"))
	noisy_hfg = list(MetricsRunner.intrusive_keys_for("noisy_", "_vs_hfg"))
	return base + intrusive_extra + noisy_clean + noisy_hfg


def main() -> None:
	args = parse_args()

	extensions = tuple(ext.strip().lower() for ext in args.extensions.split(",") if ext.strip())
	if not extensions:
		raise RuntimeError("No valid extensions provided")

	noisy_dir = Path(args.noisy_dir).resolve()
	clean_dir = Path(args.clean_dir).resolve()
	enhanced_dir = Path(args.enhanced_dir).resolve()
	output_csv = Path(args.output_csv).resolve()
	hfg_clean_dir: Path | None = (
		Path(args.hfg_clean_dir).resolve() if args.hfg_clean_dir else None
	)

	if not noisy_dir.exists() or not clean_dir.exists() or not enhanced_dir.exists():
		raise RuntimeError("One of input directories does not exist")
	if hfg_clean_dir is not None and not hfg_clean_dir.exists():
		raise RuntimeError(f"hfg_clean_dir does not exist: {hfg_clean_dir}")

	device = torch.device(args.device)
	if device.type == "cuda" and not torch.cuda.is_available():
		print("[warn] CUDA requested but unavailable. Falling back to CPU.")
		device = torch.device("cpu")

	nmr_dir = Path(args.nmr_dir).resolve() if args.nmr_dir else None
	nmr_path = pick_nmr_file(nmr_dir, extensions, args.seed)
	if nmr_path is not None:
		print(f"[info] Using NMR file for SQUIM MOS: {nmr_path}")

	print("[info] Indexing files...")
	noisy_map = collect_audio_files(noisy_dir, extensions)
	clean_map = collect_audio_files(clean_dir, extensions)
	enhanced_map, enhanced_source = collect_enhanced_files(enhanced_dir, extensions)
	hfg_clean_map: dict[str, Path] | None = None
	if hfg_clean_dir is not None:
		hfg_clean_map = collect_audio_files(hfg_clean_dir, extensions)
		print(f"[info] HiFi-GAN clean files: {len(hfg_clean_map)}")
	print(f"[info] Noisy files: {len(noisy_map)}")
	print(f"[info] Clean files: {len(clean_map)}")
	print(f"[info] Enhanced files: {len(enhanced_map)}")
	if enhanced_source is not None:
		print(f"[info] Enhanced mapping source: {enhanced_source}")

	pairs, match_issues = match_triplets(
		noisy_map, clean_map, enhanced_map, args.strict,
		hfg_clean_map=hfg_clean_map,
	)

	print(f"[info] Matched triplets: {len(pairs)}")
	if match_issues:
		print(f"[warn] Unmatched files: {len(match_issues)}")
	if not pairs:
		raise RuntimeError("No matched noisy/clean/enhanced triplets found")

	runner = MetricsRunner(
		device=device,
		nmr_path=nmr_path,
		dnsmos_fs=args.dnsmos_fs,
		dnsmos_personalized=args.dnsmos_personalized,
		c_si_snr_zero_mean=args.c_si_snr_zero_mean,
	)

	rows: list[dict[str, str]] = []
	agg: dict[str, list[float]] = defaultdict(list)

	for idx, (rel_key, noisy_path, clean_path, enhanced_path, hfg_clean_path) in enumerate(pairs, start=1):
		print(f"[info] [{idx}/{len(pairs)}] {rel_key}")
		row: dict[str, str] = {
			"relative_path": rel_key,
			"noisy_path": str(noisy_path),
			"clean_path": str(clean_path),
			"hfg_clean_path": str(hfg_clean_path) if hfg_clean_path else "",
			"enhanced_path": str(enhanced_path),
			"status": "ok",
			"error": "",
		}

		try:
			noisy_wave, noisy_sr = load_mono(noisy_path)
			clean_wave, clean_sr = load_mono(clean_path)
			enhanced_wave, enhanced_sr = load_mono(enhanced_path)
			hfg_clean_wave: torch.Tensor | None = None
			hfg_clean_sr: int | None = None
			if hfg_clean_path is not None:
				try:
					hfg_clean_wave, hfg_clean_sr = load_mono(hfg_clean_path)
				except Exception as exc:
					row["error"] = f"hfg_clean load: {exc}"

			metrics = runner.compute(
				noisy=noisy_wave,
				noisy_sr=noisy_sr,
				clean=clean_wave,
				clean_sr=clean_sr,
				enhanced=enhanced_wave,
				enhanced_sr=enhanced_sr,
				hfg_clean=hfg_clean_wave,
				hfg_clean_sr=hfg_clean_sr,
			)
			for key, value in metrics.items():
				row[key] = f"{value:.8f}" if not math.isnan(value) else "NaN"
				agg[key].append(value)
		except Exception as exc:
			row["status"] = "error"
			row["error"] = str(exc)
			for key in _all_metric_keys():
				row[key] = "NaN"

		rows.append(row)

	summary_row: dict[str, str] = {
		"relative_path": "__MEAN__",
		"noisy_path": "",
		"clean_path": "",
		"hfg_clean_path": "",
		"enhanced_path": "",
		"status": "summary",
		"error": "",
	}
	for key in _all_metric_keys():
		mean_val = safe_mean(agg[key])
		summary_row[key] = f"{mean_val:.8f}" if not math.isnan(mean_val) else "NaN"
	rows.append(summary_row)

	write_csv(rows, output_csv)

	if match_issues:
		issues_path = output_csv.with_suffix(output_csv.suffix + ".unmatched.txt")
		issues_path.write_text("\n".join(match_issues), encoding="utf-8")
		print(f"[info] Saved unmatched list: {issues_path}")

	if runner.notes:
		notes_path = output_csv.with_suffix(output_csv.suffix + ".notes.txt")
		notes_path.write_text("\n".join(runner.notes), encoding="utf-8")
		print(f"[info] Saved backend notes: {notes_path}")

	print(f"[info] Saved CSV: {output_csv}")


if __name__ == "__main__":
	main()
