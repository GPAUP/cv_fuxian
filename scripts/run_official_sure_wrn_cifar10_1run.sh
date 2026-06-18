#!/usr/bin/env bash
set -euo pipefail
cd /data/coding/fuxian/SURE
mkdir -p results/logs results/checkpoints/official_sure_wrn_cifar10_1run
exec /data/miniconda/envs/torch/bin/python main.py \
  --batch-size 128 \
  --gpu 0 \
  --epochs 200 \
  --nb-run 1 \
  --model-name wrn \
  --optim-name fmfp \
  --crl-weight 0.5 \
  --mixup-weight 0.5 \
  --mixup-beta 10 \
  --use-cosine \
  --save-dir ./results/checkpoints/official_sure_wrn_cifar10_1run \
  Cifar10 \
  2>&1 | tee results/logs/official_sure_wrn_cifar10_1run.console.log
