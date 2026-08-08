# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""
Calculate Word Error Rate (WER) for audio files in a folder.

The script:
1. Accepts a folder with audio files (potentially in subfolders)
2. Extracts ID from filename (e.g., "00000" from "00000_-1.6dB.wav")
3. Looks up the speech_file in test.csv using the ID
4. Retrieves the reference transcript from transcripts.json
5. Transcribes the audio file using a pre-trained ASR model
6. Computes WER between reference and hypothesis transcripts
7. Saves results to a CSV report

Usage:
    python calculate_wer.py --audio_dir <folder> --output_csv <output.csv> [--transcripts_json <path>] [--test_csv <path>]
"""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import torch
import torchaudio
import torchaudio.functional as AF


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Calculate WER for audio files in a folder using reference transcripts from test.csv and transcripts.json"
	)
	parser.add_argument(
		"--audio_dir",
		type=str,
		required=True,
		help="Root directory with audio files (can have subfolders)",
	)
	parser.add_argument(
		"--output_csv",
		type=str,
		required=True,
		help="Output CSV path for WER results",
	)
	parser.add_argument(
		"--test_csv",
		type=str,
		default="test.csv",
		help="Path to test.csv file with ID and speech_file mappings",
	)
	parser.add_argument(
		"--transcripts_json",
		type=str,
		default="transcripts.json",
		help="Path to transcripts.json file with reference transcripts",
	)
	parser.add_argument(
		"--extensions",
		type=str,
		default=".wav,.flac",
		help="Comma-separated extensions to scan",
	)
	parser.add_argument(
		"--device",
		type=str,
		default="cpu",
		help='Device for ASR model: "cpu", "cuda", "cuda:0"',
	)
	parser.add_argument(
		"--wer_bundle",
		type=str,
		default="WAV2VEC2_ASR_BASE_960H",
		help="Torchaudio ASR pipeline bundle name",
	)
	parser.add_argument(
		"--skip_wer",
		action="store_true",
		help="Skip WER computation (only validate matching)",
	)
	parser.add_argument(
		"--strict",
		action="store_true",
		help="Fail if any file is missing its transcript",
	)
	return parser.parse_args()


def load_test_csv(path: Path) -> dict[str, dict[str, str]]:
	"""Load test.csv and create mapping: id -> {columns}"""
	if not path.exists():
		raise RuntimeError(f"test.csv not found: {path}")
	
	mapping = {}
	with path.open("r", newline="", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		for row in reader:
			if row and "id" in row:
				file_id = row["id"].strip()
				mapping[file_id] = row
	return mapping


def load_transcripts_json(path: Path) -> dict[str, str]:
	"""Load transcripts.json mapping: speech_file -> transcript"""
	if not path.exists():
		raise RuntimeError(f"transcripts.json not found: {path}")
	
	data = json.loads(path.read_text(encoding="utf-8"))
	if not isinstance(data, dict):
		raise RuntimeError("transcripts.json must be a JSON object")
	
	parsed: dict[str, str] = {}
	for key, value in data.items():
		if isinstance(key, str) and isinstance(value, str):
			parsed[key] = value
	return parsed


def collect_audio_files(root_dir: Path, extensions: tuple[str, ...]) -> dict[str, Path]:
	"""Recursively collect audio files from root_dir"""
	files: dict[str, Path] = {}
	for path in root_dir.rglob("*"):
		if not path.is_file():
			continue
		if path.suffix.lower() not in extensions:
			continue
		rel_key = path.relative_to(root_dir).as_posix()
		files[rel_key] = path.resolve()
	return files


def extract_id_from_filename(filename: str) -> str | None:
	"""Extract ID from filename like '00000_-1.6dB.wav' or '00000.wav'"""
	stem = Path(filename).stem
	# Try to extract leading digits (ID format is typically 5 digits like 00000)
	match = re.match(r"^(\d+)", stem)
	if match:
		return match.group(1)
	return None


def normalize_text_for_wer(text: str) -> str:
	"""Normalize text for WER calculation"""
	text = text.lower().strip()
	text = re.sub(r"[^a-z0-9\s']", " ", text)
	text = re.sub(r"\s+", " ", text)
	return text.strip()


def levenshtein_distance_words(ref_words: list[str], hyp_words: list[str]) -> int:
	"""Calculate word-level Levenshtein distance"""
	r_len = len(ref_words)
	h_len = len(hyp_words)
	dp = [[0] * (h_len + 1) for _ in range(r_len + 1)]
	
	for i in range(r_len + 1):
		dp[i][0] = i
	for j in range(h_len + 1):
		dp[0][j] = j
	
	for i in range(1, r_len + 1):
		for j in range(1, h_len + 1):
			cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
			dp[i][j] = min(
				dp[i - 1][j] + 1,
				dp[i][j - 1] + 1,
				dp[i - 1][j - 1] + cost,
			)
	return dp[r_len][h_len]


def to_mono(waveform: torch.Tensor) -> torch.Tensor:
	"""Convert to mono if necessary"""
	if waveform.ndim != 2:
		raise ValueError(f"Expected waveform shape [channels, time], got {tuple(waveform.shape)}")
	if waveform.shape[0] == 1:
		return waveform
	return waveform.mean(dim=0, keepdim=True)


def load_mono(path: Path) -> tuple[torch.Tensor, int]:
	"""Load audio as mono"""
	waveform, sample_rate = torchaudio.load(str(path))
	waveform = to_mono(waveform).float()
	return waveform, int(sample_rate)


def resample_if_needed(waveform: torch.Tensor, sr_in: int, sr_out: int) -> torch.Tensor:
	"""Resample if sample rates differ"""
	if sr_in == sr_out:
		return waveform
	return AF.resample(waveform, sr_in, sr_out)


class WerRunner:
	"""ASR model wrapper for transcription and WER computation"""
	
	def __init__(self, device: torch.device, bundle_name: str):
		self.device = device
		self.bundle_name = bundle_name
		self.model = None
		self.labels: tuple[str, ...] = tuple()
		self.sample_rate = 16000
		self.blank_idx = 0
		self.enabled = False
		self.error_note = ""
		self._init_model()
	
	def _init_model(self) -> None:
		try:
			from torchaudio import pipelines
			bundle = getattr(pipelines, self.bundle_name)
			self.model = bundle.get_model().to(self.device).eval()
			self.labels = tuple(bundle.get_labels())
			self.sample_rate = int(bundle.sample_rate)
			self.enabled = True
		except Exception as exc:
			self.error_note = f"ASR unavailable ({exc})"
			self.enabled = False
	
	def _decode(self, token_ids: list[int]) -> str:
		"""Decode token IDs to text"""
		collapsed: list[int] = []
		prev = None
		for idx in token_ids:
			if idx != prev:
				collapsed.append(idx)
			prev = idx
		
		chars: list[str] = []
		for idx in collapsed:
			if idx == self.blank_idx:
				continue
			if idx < 0 or idx >= len(self.labels):
				continue
			chars.append(self.labels[idx])
		
		text = "".join(chars).replace("|", " ")
		return normalize_text_for_wer(text)
	
	def transcribe(self, waveform: torch.Tensor, sample_rate: int) -> str:
		"""Transcribe audio to text"""
		if not self.enabled or self.model is None:
			return ""
		
		wave = resample_if_needed(waveform, sample_rate, self.sample_rate).to(self.device)
		with torch.no_grad():
			emissions, _ = self.model(wave)
		tokens = emissions[0].argmax(dim=-1).detach().cpu().tolist()
		return self._decode(tokens)


def safe_mean(values: list[float]) -> float:
	"""Calculate mean of valid (non-NaN) values"""
	valid = [v for v in values if not math.isnan(v)]
	if not valid:
		return float("nan")
	return float(sum(valid) / len(valid))


def write_csv(rows: list[dict[str, str]], out_path: Path) -> None:
	"""Write results to CSV"""
	out_path.parent.mkdir(parents=True, exist_ok=True)
	if not rows:
		with out_path.open("w", newline="", encoding="utf-8") as f:
			f.write("\n")
		return
	
	fieldnames = list(rows[0].keys())
	with out_path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(rows)


def main() -> None:
	args = parse_args()
	
	# Parse extensions
	extensions = tuple(ext.strip().lower() for ext in args.extensions.split(",") if ext.strip())
	if not extensions:
		raise RuntimeError("No valid extensions provided")
	
	# Resolve paths
	audio_dir = Path(args.audio_dir).resolve()
	output_csv = Path(args.output_csv).resolve()
	test_csv_path = Path(args.test_csv).resolve()
	transcripts_json_path = Path(args.transcripts_json).resolve()
	
	if not audio_dir.exists():
		raise RuntimeError(f"audio_dir does not exist: {audio_dir}")
	
	# Load mappings
	print("[info] Loading test.csv...")
	test_csv_map = load_test_csv(test_csv_path)
	print(f"[info] Loaded {len(test_csv_map)} entries from test.csv")
	
	print("[info] Loading transcripts.json...")
	transcripts = load_transcripts_json(transcripts_json_path)
	print(f"[info] Loaded {len(transcripts)} transcripts")
	
	# Collect audio files
	print("[info] Scanning for audio files...")
	audio_files = collect_audio_files(audio_dir, extensions)
	print(f"[info] Found {len(audio_files)} audio files")
	
	# Match files to transcripts
	print("[info] Matching files to transcripts...")
	matches: list[tuple[str, Path, str, str]] = []  # (rel_path, audio_path, ref_transcript, file_id)
	unmatched: list[str] = []
	
	for rel_path, audio_path in sorted(audio_files.items()):
		file_id = extract_id_from_filename(audio_path.name)
		if file_id is None:
			msg = f"Could not extract ID from filename: {audio_path.name}"
			unmatched.append(msg)
			if args.strict:
				raise RuntimeError(msg)
			continue
		
		# Lookup in test.csv
		if file_id not in test_csv_map:
			msg = f"ID {file_id} not found in test.csv (file: {rel_path})"
			unmatched.append(msg)
			if args.strict:
				raise RuntimeError(msg)
			continue
		
		row = test_csv_map[file_id]
		speech_file = row.get("speech_file", "").strip()
		if not speech_file:
			msg = f"No speech_file for ID {file_id} (file: {rel_path})"
			unmatched.append(msg)
			if args.strict:
				raise RuntimeError(msg)
			continue
		
		# Lookup in transcripts.json
		if speech_file not in transcripts:
			msg = f"Transcript not found for speech_file '{speech_file}' (ID: {file_id}, file: {rel_path})"
			unmatched.append(msg)
			if args.strict:
				raise RuntimeError(msg)
			continue
		
		ref_transcript = transcripts[speech_file]
		matches.append((rel_path, audio_path, ref_transcript, file_id))
	
	print(f"[info] Matched {len(matches)} files with transcripts")
	if unmatched:
		print(f"[warn] Unmatched files: {len(unmatched)}")
	
	if not matches:
		raise RuntimeError("No files with matching transcripts found")
	
	# Initialize WER runner
	device = torch.device(args.device)
	if device.type == "cuda" and not torch.cuda.is_available():
		print("[warn] CUDA requested but unavailable. Falling back to CPU.")
		device = torch.device("cpu")
	
	wer_runner: WerRunner | None = None
	if not args.skip_wer:
		print("[info] Initializing ASR model...")
		wer_runner = WerRunner(device=device, bundle_name=args.wer_bundle)
		if not wer_runner.enabled:
			print(f"[error] {wer_runner.error_note}")
			if args.strict:
				raise RuntimeError(wer_runner.error_note)
	
	# Process files
	rows: list[dict[str, str]] = []
	agg: dict[str, list[float]] = defaultdict(list)
	
	for idx, (rel_path, audio_path, ref_transcript, file_id) in enumerate(matches, start=1):
		print(f"[info] [{idx}/{len(matches)}] {rel_path}")
		
		row: dict[str, str] = {
			"relative_path": rel_path,
			"audio_path": str(audio_path),
			"file_id": file_id,
			"transcript_ref": ref_transcript,
			"transcript_hyp": "",
			"wer": "NaN",
			"status": "ok",
			"error": "",
		}
		
		try:
			# Load audio
			wave, sr = load_mono(audio_path)
			
			# Transcribe
			if (not args.skip_wer) and (wer_runner is not None) and wer_runner.enabled:
				try:
					hyp_text = wer_runner.transcribe(wave, sr)
					row["transcript_hyp"] = hyp_text
					
					# Calculate WER
					ref_norm = normalize_text_for_wer(ref_transcript)
					ref_words = ref_norm.split()
					hyp_words = hyp_text.split()
					
					if len(ref_words) == 0:
						wer = float("nan")
					else:
						edits = levenshtein_distance_words(ref_words, hyp_words)
						wer = edits / float(len(ref_words))
					
					row["wer"] = f"{wer:.8f}" if not math.isnan(wer) else "NaN"
					agg["wer"].append(wer)
				except Exception as exc:
					row["wer"] = "NaN"
					row["error"] = f"WER computation failed: {exc}"
			else:
				row["wer"] = "NaN"
		
		except Exception as exc:
			row["status"] = "error"
			row["error"] = str(exc)
			row["wer"] = "NaN"
		
		rows.append(row)
	
	# Add summary row
	summary_row: dict[str, str] = {
		"relative_path": "__MEAN__",
		"audio_path": "",
		"file_id": "",
		"transcript_ref": "",
		"transcript_hyp": "",
		"status": "summary",
		"error": "",
	}
	mean_wer = safe_mean(agg["wer"])
	summary_row["wer"] = f"{mean_wer:.8f}" if not math.isnan(mean_wer) else "NaN"
	rows.append(summary_row)
	
	# Write CSV
	write_csv(rows, output_csv)
	print(f"[info] Saved CSV report: {output_csv}")
	
	# Save unmatched list
	if unmatched:
		unmatched_path = output_csv.with_suffix(output_csv.suffix + ".unmatched.txt")
		unmatched_path.write_text("\n".join(unmatched), encoding="utf-8")
		print(f"[info] Saved unmatched files list: {unmatched_path}")


if __name__ == "__main__":
	main()
