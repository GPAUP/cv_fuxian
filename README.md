# CVPR 2024 SURE 论文复现

本仓库是我对 CVPR 2024 论文 **SURE: SUrvey REcipes for building reliable and robust deep networks** 的课程复现。原论文官方仓库为 [Intellindust-AI-Lab/SURE](https://github.com/Intellindust-AI-Lab/SURE)。我在官方代码基础上完成了 CIFAR-10 failure prediction 设置下的 WRN + SURE 复现实验，并整理了训练命令、测试命令、代码改动、曲线图和结果表。

这个仓库的重点不是完整复制官方项目的所有实验，而是展示我本次复现的过程和结果。

## 复现目标

- 论文：SURE: SUrvey REcipes for building reliable and robust deep networks
- 会议：CVPR 2024
- 任务：CIFAR-10 failure prediction
- 模型：WRN
- 方法组合：FMFP + RegMixup + CRL + cosine classifier
- 本地环境：NVIDIA RTX 3090，PyTorch 2.5.1+cu124，torchvision 0.20.1+cu124

我对这篇论文的理解是，SURE 主要从两个角度提升模型可靠性。第一，困难样本不应该被模型过度自信地预测，因此方法中加入 RegMixup、CRL 和 cosine classifier，让困难样本的预测熵更高、置信度排序更合理。第二，模型参数如果落在尖锐极小值附近，置信度会更不稳定，因此训练中使用 SAM 和 SWA 思想，让最终模型更偏向平坦区域。

## 数据准备

本次复现使用 CIFAR-10。代码需要的目录结构是 ImageFolder 格式：

```text
data/CIFAR10/
├── train/
├── val/
└── test/
```

实际划分如下：

| 划分 | 图片数量 |
| --- | ---: |
| train | 45,000 |
| val | 5,000 |
| test | 10,000 |

数据集压缩包、解压后的图片目录和训练 checkpoint 没有上传到 GitHub，避免仓库过大。`.gitignore` 中已经排除了这些本地文件。

## 正式训练命令

我按照论文和官方 README 中 CIFAR-10 SURE 的主要设置进行训练，保留 WRN、200 epoch、FMFP、RegMixup、CRL 和 cosine classifier：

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

对应脚本保存在：

```text
scripts/run_official_sure_wrn_cifar10_1run.sh
```

## 测试命令

训练结束后，我使用验证集上最好的 checkpoint 在 CIFAR-10 测试集上评估：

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

官方 `test.py` 在 CIFAR-10 测试后会继续评估 CIFAR10-C，并触发额外数据读取。课程复现只需要 CIFAR-10 测试结果，所以我增加了 `--skip-cifar10c` 参数。这个改动只影响测试阶段的执行范围，不改变训练方法。

## 代码改动

本次复现保留官方训练主逻辑，只做了和复现整理相关的小改动：

| 文件 | 作用 |
| --- | --- |
| `test.py` | 支持在 CIFAR-10 测试后跳过 CIFAR10-C |
| `utils/test_option.py` | 新增 `--skip-cifar10c` 参数 |
| `scripts/run_official_sure_wrn_cifar10_1run.sh` | 保存正式训练命令 |
| `scripts/plot_training_curves.py` | 从训练日志中导出曲线和 CSV |
| `scripts/visualize_cifar_samples.py` | 可视化预处理后的 CIFAR-10 样本 |
| `results/tables/` | 保存轻量结果表 |
| `report_assets/` | 保存复现实验曲线和样本图 |

## 复现结果

本次复现实验的测试结果与论文中 WRN-SURE 的结果比较接近：

| 来源 | Acc. | AURC | AUROC | FPR95 |
| --- | ---: | ---: | ---: | ---: |
| SURE 论文 WRN | 97.02 | 1.79 | 96.18 | 19.53 |
| 本次复现 | 96.94 | 1.767 | 96.152 | 20.588 |

更完整的验证集和测试集指标如下：

| Split | Acc. | FPR | AUROC | AUPR | AURC | EAURC | AUPR Succ. | ECE | NLL | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Val best | 97.18 | 19.858 | 96.713 | 42.944 | 1.372 | 0.971 | 99.901 | 1.197 | 0.902 | 4.261 |
| Test | 96.94 | 20.588 | 96.152 | 43.447 | 1.767 | 1.294 | 99.867 | 1.134 | 0.975 | 4.558 |

结果文件保存在：

```text
results/tables/official_sure_wrn_cifar10_1run/
├── official_sure_wrn_cifar10_1run_results.md
├── train_metrics.csv
└── val_metrics.csv
```

## 训练曲线和可视化

训练 loss 曲线：

![train loss](report_assets/reproduced_figures/official_sure_wrn_cifar10_1run/train_loss_curve.png)

验证 accuracy 曲线：

![validation accuracy](report_assets/reproduced_figures/official_sure_wrn_cifar10_1run/accuracy_curve.png)

训练 accuracy 曲线：

![train accuracy](report_assets/reproduced_figures/official_sure_wrn_cifar10_1run/train_accuracy_curve.png)

验证 ECE 曲线：

![validation ece](report_assets/reproduced_figures/official_sure_wrn_cifar10_1run/reliability_curve.png)

CIFAR-10 样本检查图：

![cifar10 samples](report_assets/reproduced_figures/cifar10_samples.png)

## 仓库结构

```text
.
├── main.py                         # 官方训练入口
├── train.py                        # 损失函数和训练流程
├── test.py                         # 测试入口，增加了 --skip-cifar10c
├── optim.py                        # 优化器选择
├── utils/                          # 参数、指标、SAM 等实现
├── scripts/                        # 复现实验辅助脚本
├── results/tables/                 # 轻量结果表
├── report_assets/                  # 曲线图和样本图
├── REPRODUCTION.md                 # 简短命令和结果记录
└── README.md                       # 当前复现说明
```

## 未上传的大文件

以下内容保留在本地，没有进入 GitHub：

- CIFAR-10 原始压缩包和解压后的图片
- `results/checkpoints/` 中的模型权重
- TensorBoard event 文件
- 控制台日志和 Python 缓存

这样处理后，仓库可以清楚展示复现过程和结果，同时不会因为数据集和模型权重变得过大。
