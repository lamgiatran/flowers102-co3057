#!/usr/bin/env bash
# Run all experiments in order. Remove --amp if the CPU does not support bfloat16.
set -euo pipefail
cd "$(dirname "$0")/src"
python classical.py
python probe.py resnet34
python probe.py mobilenetv3_large_100
python train.py --name scratch_s0 --scratch --epochs 40 --amp
python train.py --name ft_noaug_s0 --no-aug --epochs 15 --amp
python train.py --name mnv3_ft_s0 --arch mobilenetv3_large_100 --epochs 15
for s in 0 1 2; do
  python train.py --name ft_aug_s$s --epochs 15 --seed $s --amp
  python train.py --name lpft_s$s --lp-init --epochs 15 --seed $s --amp
done
python train.py --name ft_robust_s0 --robust-aug --epochs 15 --amp
python robustness.py
python restore.py
python figures.py
