# Speech Enhancement Evaluation Suite

This repository reproduces the numerical and audio results of the master's
thesis *"MelReGAN: mel-spectrogram-domain speech enhancement"*. It bundles

- the author's model, **MelReGAN**, in a stand-alone [`MelReGAN/`](MelReGAN/) package;
- inference wrappers for seven third-party baselines (CDiffuSE, CleanUNet,
  Conv-TasNet, HiFi-GAN, MetricGAN+, RVAE, SGMSE+);
- metric drivers (intrusive: PESQ, STOI, ESTOI, SI-SDR; reference-free:
  DNSMOS, SQUIM; ASR-based: WER);
- aggregation and plotting scripts that produce every table and figure in
  chapter 4 of the thesis;
- the EARS × WHAM! 16 kHz [`test/`](test/) subset (aligned clean +
  noisy WAVs) and the [`blind_testset/`](blind_testset/) recordings.

## Key results

| Model | DNSMOS ↑ | SQUIM-MOS ↑ | Parameters at inference |
|---|---:|---:|---:|
| Noisy input | 2.65 | 2.66 | – |
| Conv-TasNet | 3.33 | 3.91 | 5.0 M |
| CleanUNet | 3.43 | 3.79 | 46.1 M |
| SGMSE+ (diffusion) | **3.84** | **4.28** | 65.6 M |
| **MelReGAN (this work)** | 3.75 | 4.23 | 25.2 M |

Mean scores on the EARS-WHAM! test set (597 enhanced files per model; the noisy row uses 290).
DNSMOS and SQUIM-MOS estimate perceived quality without a reference recording.
MelReGAN's parameter count is the generator (11.25 M) plus the HiFi-GAN vocoder (13.94 M).

Sources: [`agg_01_baseline_test_gap0.csv`](raw_thesis_data/agg_01_baseline_test_gap0.csv) and
[`model_sizes.csv`](figures/performance/model_sizes.csv).
MelReGAN's PESQ, STOI, ESTOI and SI-SDR use a vocoder-resynthesised reference
(the `_vs_hfg` columns), so do not compare them directly with the other models.

## Directory layout

| Path | Purpose |
|------|---------|
| `MelReGAN/`             | Author's model: architecture, inference, CLI, example generator |
| `CDiffuSE/`, `CleanUNet/`, `DVAE_SE/`, `sgmse/` | Vendored third-party model sources (unmodified) |
| `evaluation/`           | Metric / WER / aggregation scripts and shell drivers |
| `checkpoints/melregan/` | MelReGAN Lightning checkpoint used everywhere |
| `pretrained_models/`    | Cached SpeechBrain HiFi-GAN + MetricGAN+ weights |
| `test/`                 | EARS × WHAM! 16 kHz test set: `noisy/`, `clean/`, `clean_aligned/`, `clean_hifigan/`, `clean_src/` |
| `blind_testset/`        | Real-world noisy WAVs, no clean reference |
| `results/`              | Per-file metric CSVs (per model x gap x subset) |
| `results_performance/`  | Enhancement manifests with per-file timings |
| `results_aggregated/`   | mean / SD / 95% CI CSVs consumed by the thesis tables |
| `raw_thesis_data/`      | Consolidated dump of every number reported in the thesis |
| `figures/`              | Plots — `figures/{results,thesis,dataset,performance}` |
| `examples/`             | Deterministic MelReGAN input / output showcase (generated) |
| `test.csv`, `test_categories.csv`, `transcripts.json`, `high_res_metadata.csv`, `speaker_statistics.json`, `WHAM48kHz_audio_files 2.csv` | Metadata used by evaluation scripts |
| `generate_ears_wham.py` | Recreates the mixed EARS × WHAM! set from scratch |

## Setup

The repo tracks source + result CSVs only. Weights, audio, and the venv are
excluded via `.gitignore` because they either cost bandwidth (checkpoints,
datasets ~4 GB) or regenerate deterministically (venv, `enhanced/`,
`examples/`). Setup is therefore a five-step bootstrap.

### 1. Python + virtual env

Requires **Python 3.11+** (3.13 is what the reference `.venv` used). NVIDIA GPU
optional — CPU works but is ~30x slower than CUDA and ~5x slower than MPS.

```bash
python3 -m venv .venv
source .venv/bin/activate
bash install_deps.sh
```

`install_deps.sh` installs the torch stack from the CUDA wheel index; on
macOS / CPU-only Linux swap the index for the CPU wheels
(`--index-url https://download.pytorch.org/whl/cpu`).

All commands below assume `.venv/bin/python` is on `PATH` (either via
`source .venv/bin/activate` or by prefixing every command with
`./.venv/bin/python`).

### 2. MelReGAN checkpoint

Place the generator state-dict at:

```
checkpoints/melregan/generator.pt   # ~45 MB
```

The file ships as an unrestricted-load-safe `torch.save(state_dict)` — it can
be loaded with `torch.load(..., weights_only=True)` without side effects.

### 3. SpeechBrain caches (auto-downloaded on first run)

`MelReGAN/inference.py` triggers `speechbrain.inference.vocoders.HIFIGAN`
which caches weights on the fly:

```
pretrained_models/speechbrain-hifigan-16k/    # HiFi-GAN 16 kHz vocoder
pretrained_models/metricgan-plus-voicebank/   # only needed for MetricGAN+ baseline
```

No manual download required — the first `MelReGAN/scripts/*.sh` run will
populate them. On a fresh clone this adds ~200 MB.

Third-party model weights are NOT vendored (too large for GitHub). Follow
the upstream READMEs to fetch them:

- `CleanUNet/exp/DNS-large-{full,high}/checkpoint/pretrained.pkl` — see
  [`CleanUNet/README.md`](CleanUNet/README.md) (NVIDIA CleanUNet release).
- `DVAE_SE/trained_models/` — see [`DVAE_SE/README.md`](DVAE_SE/README.md).
- CDiffuSE, sgmse — checkpoints referenced by their own `evaluate_*.py`
  drivers; see the sub-directory READMEs.

### 4. Test set (EARS × WHAM! 16 kHz mix)

`test/` is the pre-baked evaluation subset (~1.9 GB, 597 (speaker, clip, SNR)
tuples for the four held-out EARS speakers p104–p107). Regenerate with:

```bash
# 1. Download the source corpora (agree to their respective licenses).
#    EARS       — https://sp-uhh.github.io/ears_dataset/   (~30 GB)
#    WHAM! 48k  — https://wham.whisper.ai/                (~17 GB)
# 2. Point the mixer at the parent directory that holds EARS/ and WHAM48kHz/:
python generate_ears_wham.py --data_dir path/to/parent --16k

# 3. The mixer emits <data_dir>/EARS-WHAM_v2_16k/{train,valid,test}/{noisy,clean}/;
#    move (or symlink) the test/ subdirectory to this repo:
mv path/to/parent/EARS-WHAM_v2_16k/test  ./test
```

After that:
- `test/noisy/<speaker>/<clip_id>_<snr>dB.wav` and `test/clean/<speaker>/<clip_id>.wav`
  are produced by the mixer.
- `test/clean_aligned/` — clean reference length-aligned to the noisy file.
  Build with `evaluation/build_clean_aligned.py`.
- `test/clean_hifigan/` — clean signal passed through HiFi-GAN (used for the
  `*_vs_hfg` variant). Build with `evaluation/run_hifigan_vocoder.py`.
- `test/clean_src/` — a copy of `test/clean_aligned/` under a `noisy/`
  subdirectory, so `MelReGAN.evaluate --subset clean_src` sees the expected
  layout. Symlink is sufficient.

### 5. Blind test set

`blind_testset/` is a flat directory of 744 real-world 16 kHz recordings
without a clean reference. It is **not part of any public dataset** — the
recordings were captured for the thesis and are gated by the author. Request
access via the thesis mailbox and drop the WAVs into `blind_testset/*.wav`.

Skip this step if you only care about reproducing the `test/` results; the
blind pipeline (`MelReGAN/scripts/run_blind.sh`, `blind_*_metrics.csv`) will
simply be inactive.

## Test data

- `test/noisy/` — 597 noisy WAVs, one per (speaker, clip, SNR) tuple. SNR is
  encoded in the filename. Layout: `test/noisy/<speaker>/<clip>.wav`.
- `test/clean/` — the matching clean reference at the original sampling rate.
- `test/clean_aligned/` — clean reference aligned to the noisy WAV length,
  used for intrusive metrics.
- `test/clean_hifigan/` — clean reference passed through HiFi-GAN (the
  `*_vs_hfg` variant reported for MelReGAN removes the vocoder loss present
  in `clean_aligned/`).
- `test/clean_src/` — same clean files exposed under a `noisy/` directory so
  `MelReGAN.evaluate` can be pointed at them via `--subset clean_src`.
- `blind_testset/` — 744 flat `*.wav` recordings with no clean reference;
  only reference-free metrics (DNSMOS, SQUIM) apply.

Aux files used by the evaluation:

- `test.csv` — file_id → clip metadata for the test set,
- `test_categories.csv` — file_id → emotion + speaking-style,
- `transcripts.json` — ground-truth transcripts (WER reference),
- `high_res_metadata.csv`, `speaker_statistics.json` — dataset statistics
  consumed by `plot_dataset_stats.py`.

## Running MelReGAN inference

Enhance every file in `test/noisy/`:

```bash
python -m MelReGAN.evaluate \
    --root_dir . --subset test \
    --enhanced_dir enhanced/melregan_test \
    --ckpt checkpoints/melregan/generator.pt \
    --device cpu
```

Repeat with `--enable_time_holes --hole_length_ms {20,40,60,80,100}` to
reproduce the gap-inpainting rows. Convenience shell drivers live under
`MelReGAN/scripts/`:

| Script | What it runs |
|--------|--------------|
| `MelReGAN/scripts/run_test_baseline.sh`  | Baseline test-set enhancement (gap ∈ {0, 20} ms) |
| `MelReGAN/scripts/run_test_gaps.sh`      | Enhancement with equal-power overlap-add crossfade + metric run |
| `MelReGAN/scripts/run_clean_gaps.sh`     | Enhancement on the clean signal with injected gaps + WER |
| `MelReGAN/scripts/run_blind.sh`          | Enhancement on `blind_testset/` (stages hardlinks) |

Every driver honours `DEVICE`, `SEG_BATCH`, `GAPS`, `CKPT` env-vars.

## Running the third-party model evaluations

All third-party drivers live in `evaluation/` and share the same CLI shape:
they take a noisy dir + a clean dir (or a blind flat dir) and produce
enhanced WAVs plus a per-file metric CSV under `results/`.

| Model | Driver | Notes |
|-------|--------|-------|
| CDiffuSE     | `evaluation/evaluate_cdiffuse.py`     | Consumes `test/noisy/` and expects `CDiffuSE/` cloned |
| CleanUNet    | `evaluation/evaluate_cleanunet.py`    | Uses `CleanUNet/` weights (`CleanUNet/exp/`) |
| Conv-TasNet  | `evaluation/evaluate_convtasnet.py`   | Asteroid checkpoint downloaded on first run |
| HiFi-GAN     | `evaluation/evaluate_hifigan.py`      | Mel → HiFi-GAN vocoder cascade (baseline) |
| MetricGAN+   | `evaluation/evaluate_metricgan.py`    | SpeechBrain `speechbrain/metricgan-plus-voicebank` |
| RVAE         | `evaluation/evaluate_rvae.py`         | Uses `DVAE_SE/trained_models/` weights; batch drivers `evaluation/run_rvae_*.sh` |
| SGMSE+       | `evaluation/evaluate_sgmse.py`        | Expects an `sgmse/` checkpoint in the sibling repository |

Example (Conv-TasNet on the noisy test set):

```bash
python evaluation/evaluate_convtasnet.py \
    --noisy_dir test/noisy \
    --clean_dir test/clean_aligned \
    --output_dir enhanced/convtasnet \
    --metrics_csv results/convtasnet_metrics.csv \
    --device cpu
```

The RVAE shell drivers batch-run every gap variant:

```bash
bash evaluation/run_rvae_all_sequential.sh
bash evaluation/run_rvae_test_gaps.sh
bash evaluation/run_rvae_blind.sh
```

## Computing metrics

After enhancement, run one of:

| Script | Input | Output |
|--------|-------|--------|
| `evaluation/calculate_metrics.py`         | `--enhanced_dir` + clean refs | Per-file PESQ/STOI/ESTOI/SI-SDR + DNSMOS/SQUIM |
| `evaluation/calculate_metrics_blind.py`   | `--enhanced_dir` + `--noisy_dir` blind | Reference-free metrics on blind set |
| `evaluation/calculate_wer.py`             | `--audio_dir` + `transcripts.json` + `test.csv` | Wav2Vec2 WER |
| `evaluation/calculate_wer_per_gap.py`     | `--tag {clean,noisy} --src <dir>` | WER after injecting {20,40,60,80,100} ms holes |
| `evaluation/calculate_noisy_with_gaps.py` | -- | Metrics on the noisy signal with holes (used as reference floor) |
| `evaluation/calculate_hifigan_dnsmos_per_gap.py` | `--csv_dir results` | Backfills DNSMOS on the HiFi-GAN CSVs |

Every command writes its output into `results/` under a
`<model>_metrics[-{gap}ms][_vs_hfg].csv` or `<model>_wer[-{gap}ms].csv`
name so aggregation can pick it up automatically.

## Building thesis tables

Two-step pipeline:

```bash
# 1. Copy every source CSV and produce the master long-format numeric table.
.venv/bin/python evaluation/collect_raw_thesis_data.py
# -> raw_thesis_data/{0_all_thesis_numerics.csv, agg_*.csv, rawA_*, rawB_*, README.md}

# 2. Compute mean +/- 95% CI aggregates ready for direct paste into LaTeX.
.venv/bin/python evaluation/compute_thesis_metrics.py
# -> results_aggregated/*.csv + results_aggregated/tex_snippets/*.tex
```

The `agg_XX_*.csv` naming maps directly to thesis tables (see
`raw_thesis_data/README.md`).

## Reproducing figures

```bash
python evaluation/plot_results.py --input-dir results --output-dir figures/results
python evaluation/plot_dataset_stats.py
python evaluation/summarize_performance.py
python evaluation/summarize_model_sizes.py
```

`plot_results.py` produces sections A (MelReGAN alone) and B (MelReGAN vs the
other models). Chart labels are kept in Polish so the PNGs paste directly into
the thesis.

## Examples

`MelReGAN/generate_examples.py` renders a small deterministic showcase into
`examples/`. Each entry contains the noisy input fed into MelReGAN, the
MelReGAN-enhanced output, and (for `test/`) the aligned clean reference.

```bash
python -m MelReGAN.generate_examples \
    --root_dir . \
    --test_subset test --blind_dir blind_testset \
    --n_test 20 --n_blind 10 --seed 1337 \
    --out examples --device cpu
```

Full listing lives in [`examples/README.md`](examples/README.md).

## Attribution

Third-party model sources are vendored under their original licenses — see
the `LICENSE` files inside `CDiffuSE/`, `CleanUNet/`, `DVAE_SE/`, `sgmse/`
and inside the SpeechBrain caches under `pretrained_models/`. MelReGAN and
every script under `evaluation/` and `MelReGAN/` are the author's own work.
