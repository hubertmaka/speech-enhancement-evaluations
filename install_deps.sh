#!/usr/bin/env bash
set -euo pipefail

python -m pip install -U pip wheel

# Torch stack from the PyTorch CUDA wheel index; no version pins.
python -m pip install \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple \
  torch torchaudio

# Project dependencies without explicit versions.
python -m pip install \
  numpy scipy scikit-learn \
  librosa soundfile tqdm \
  speechbrain asteroid torchmetrics \
  pesq pystoi pyroomacoustics sdeint \
  torch-ema torch-pesq

echo "Dependencies installed."