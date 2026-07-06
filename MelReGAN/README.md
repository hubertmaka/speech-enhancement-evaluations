# MelReGAN

MelReGAN is a mel-spectrogram-domain speech enhancement generator (BigGAN residual U-Net with attention gates) trained on the EARS × WHAM! 16 kHz benchmark. Inference is a two-stage cascade:

```
noisy waveform ──► mel-spectrogram (STFT, 80 mel bins)
              ──► MelReGAN generator (denoises + fills time-holes)
              ──► SpeechBrain HiFi-GAN vocoder ──► enhanced waveform
```

## Layout

```
MelReGAN/
├── __init__.py            re-exports the public API
├── config.py              dataclasses + default configs
├── data.py                mel/dB/normalizer/trim pipeline
├── model.py               AttentionGate, BigGANResBlock, MelReGANGenerator
├── inference.py           checkpoint loader, overlap-add crossfade, enhance_file()
├── evaluate.py            CLI: run enhancement on <root>/<subset>/noisy → dir + manifest
├── generate_examples.py   CLI: render 20 test + 10 blind showcase samples
└── scripts/               shell drivers used to reproduce thesis runs
    ├── run_test_baseline.sh   MelReGAN on test/noisy for gap ∈ {0, 20} ms
    ├── run_test_gaps.sh       MelReGAN with equal-power overlap crossfade, gaps ∈ {0, 40, 80} ms
    ├── run_clean_gaps.sh      MelReGAN on the clean signal with injected gaps + WER
    └── run_blind.sh           MelReGAN on the flat blind_testset directory
```

## Checkpoint

Training checkpoint used for every thesis result: `checkpoints/melregan/generator.pt` (relative to the repository root; not moved by this refactor).

## CLI usage

Baseline enhancement on the local test subset:

```bash
python -m MelReGAN.evaluate \
    --root_dir . --subset test \
    --enhanced_dir enhanced/melregan_test \
    --ckpt checkpoints/melregan/generator.pt \
    --device cpu
```

Enhance while injecting 40 ms holes every 1000 ms (gap-inpainting mode):

```bash
python -m MelReGAN.evaluate \
    --root_dir . --subset test \
    --enhanced_dir enhanced/melregan_test_40ms \
    --enable_time_holes --hole_length_ms 40 --hole_interval_ms 1000 --hole_seed 1337
```

Blind test set (flat directory of `*.wav`): use `scripts/run_blind.sh`, which materialises hardlinks under `<STAGE_SUBSET>/noisy` so the directory layout matches `evaluate.py`'s expectations.

Render the README showcase:

```bash
python -m MelReGAN.generate_examples \
    --root_dir . --n_test 20 --n_blind 10 --out examples --device cpu
```

## Key knobs (`evaluate.py`)

| Flag | Default | Meaning |
| ---- | ------- | ------- |
| `--segment_sec` | 2.096 | Segment length before mel transform |
| `--overlap_sec` | 0.384 | Equal-power crossfade overlap between neighbouring segments |
| `--segment_batch_size` | 16 | Segments forwarded per generator call |
| `--g_filters` | 128 | Generator base channel width; must match checkpoint |
| `--device` | cpu | `cpu`, `mps` or `cuda:0` |

Every run writes an `_enhancement_manifest.csv` next to the enhanced WAVs with per-file timings and configuration used, so downstream metric scripts (`evaluation/calculate_metrics.py`, `evaluation/calculate_wer.py`) can link outputs back to their invocation.
