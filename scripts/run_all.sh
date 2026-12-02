#!/usr/bin/env bash
# Train and evaluate all three detectors on CIFAKE. Set DEVICE=cpu on a Mac.
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE=${DEVICE:-auto}
TRAIN=data/cifake/train
TEST=data/cifake/test
command -v caffeinate >/dev/null && { caffeinate -i -w $$ & }

python scripts/figures.py --data-dir $TEST
python scripts/train.py --method fft_svm    --train-dir $TRAIN --max-per-class 10000
python scripts/train.py --method resnet50   --train-dir $TRAIN --max-per-class 10000 --device $DEVICE
python scripts/train.py --method clip_probe --train-dir $TRAIN --max-per-class 10000
for M in fft_svm resnet50 clip_probe; do
  D=auto; [ "$M" = resnet50 ] && D=$DEVICE
  python scripts/evaluate.py --method $M --test-dir $TEST --test-name cifake --max-per-class 2000 --robustness --device $D
done
python scripts/make_tables.py --main-test cifake
python scripts/gradcam_figure.py --test-dir $TEST --n 3 --device $DEVICE
