#!/usr/bin/env bash
# Cross-generator experiment (Mac): download Tiny-GenImage validation images, test all 3 trained
# detectors on Midjourney and BigGAN, rebuild the tables. Usage: bash scripts/run_genimage.sh
set -e
cd "$(dirname "$0")/.."
caffeinate -i -w $$ &
echo "Started: $(date)"
pip install -q pyarrow huggingface_hub
python scripts/download_genimage_tiny.py --generators Midjourney BigGAN
for G in midjourney biggan; do
  python scripts/evaluate.py --method fft_svm    --test-dir data/genimage/$G/val --test-name $G
  python scripts/evaluate.py --method resnet50   --test-dir data/genimage/$G/val --test-name $G --num-workers 0 --device cpu
  python scripts/evaluate.py --method clip_probe --test-dir data/genimage/$G/val --test-name $G --num-workers 0
done
python scripts/make_tables.py --main-test cifake
echo "ALL DONE: $(date)"
