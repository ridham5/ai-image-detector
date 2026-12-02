#!/usr/bin/env bash
# Test the trained detectors on Midjourney and BigGAN images. Set DEVICE=cpu on a Mac.
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE=${DEVICE:-auto}

python scripts/download_genimage_tiny.py --generators Midjourney BigGAN
for G in midjourney biggan; do
  python scripts/evaluate.py --method fft_svm    --test-dir data/genimage/$G/val --test-name $G
  python scripts/evaluate.py --method resnet50   --test-dir data/genimage/$G/val --test-name $G --device $DEVICE
  python scripts/evaluate.py --method clip_probe --test-dir data/genimage/$G/val --test-name $G
done
python scripts/make_tables.py --main-test cifake
