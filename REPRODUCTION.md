# SURE CIFAR-10 Reproduction

This repository contains my reproduction of the CVPR 2024 paper **SURE: SUrvey REcipes for building reliable and robust deep networks** on CIFAR-10.

## Main Setting

- Model: WRN
- Dataset: CIFAR-10
- Epochs: 200
- Batch size: 128
- Optimizer recipe: FMFP
- RegMixup weight: 0.5
- CRL weight: 0.5
- Mixup beta: 10
- Cosine classifier: enabled

## Training

```bash
python main.py \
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
  Cifar10
```

## Test

```bash
python test.py \
  --batch-size 128 \
  --gpu 0 \
  --nb-run 1 \
  --model-name wrn \
  --optim-name fmfp \
  --crl-weight 0.5 \
  --mixup-weight 0.5 \
  --use-cosine \
  --save-dir ./results/checkpoints/official_sure_wrn_cifar10_1run \
  --skip-cifar10c \
  Cifar10
```

The `--skip-cifar10c` option was added for this coursework reproduction so that the test script can evaluate CIFAR-10 without downloading CIFAR10-C.

## Reproduced Result

| Split | Acc. | FPR | AUROC | AUPR | AURC | EAURC | AUPR Succ. | ECE | NLL | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Val best | 97.18 | 19.858 | 96.713 | 42.944 | 1.372 | 0.971 | 99.901 | 1.197 | 0.902 | 4.261 |
| Test | 96.94 | 20.588 | 96.152 | 43.447 | 1.767 | 1.294 | 99.867 | 1.134 | 0.975 | 4.558 |

Lightweight result tables and figures are kept under `results/tables/` and `report_assets/`. Large datasets and checkpoints are intentionally excluded from git.
