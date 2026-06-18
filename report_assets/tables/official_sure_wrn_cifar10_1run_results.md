# Official SURE CIFAR-10 1-run results

Experiment: CIFAR-10, WRN, SURE recipe (`fmfp`, `crl_weight=0.5`, `mixup_weight=0.5`, cosine classifier), 200 epochs, `nb-run=1`.

## Best validation result

Best validation accuracy checkpoint was saved at epoch 197.

| Split | Epoch/Checkpoint | Acc. | FPR | AUROC | AUPR | AURC | EAURC | AUPR Succ. | ECE | NLL | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Val | best checkpoint | 97.18 | 19.858 | 96.713 | 42.944 | 1.372 | 0.971 | 99.901 | 1.197 | 0.902 | 4.261 |
| Val | final epoch 201 | 97.18 | 19.858 | 96.741 | 43.320 | 1.363 | 0.962 | 99.902 | 1.057 | 0.901 | 4.257 |

## Test result

The test result uses `best_acc_net_1.pth` and skips CIFAR10-C evaluation.

| Split | Acc. | FPR | AUROC | AUPR | AURC | EAURC | AUPR Succ. | ECE | NLL | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Test | 96.94 | 20.588 | 96.152 | 43.447 | 1.767 | 1.294 | 99.867 | 1.134 | 0.975 | 4.558 |

Note: the official repository writes `mean±std` in `test_results.csv`. Because this reproduction uses `nb-run=1`, standard deviation is undefined and appears as `nan` in the original CSV. The table above reports the single-run values directly.
