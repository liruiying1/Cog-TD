# Cog-TD · 10 + KL

支持 syn1、syn2 和 Tahoe。run.py 是训练和预测的统一入口。初始端元使用 VCA，观测 Y 或 HSI_1 的形状是 [波段, 高, 宽, 时相]。

## 数据下载

数据文件较大，作为 Release 附件提供（v1.0）：

| 数据集 | 文件 | 大小 | 下载 |
| --- | --- | --- | --- |
| syn1 | `synth_dataset_ex1.mat` | 约 96 MiB | [下载](https://github.com/liruiying1/Cog-TD/releases/download/v1.0/synth_dataset_ex1.mat) |
| syn2 | `synth_dataset_ex2.mat` | 约 168 MiB | [下载](https://github.com/liruiying1/Cog-TD/releases/download/v1.0/synth_dataset_ex2.mat) |
| Tahoe | `tahoe_Y_1.mat` | 约 59 MiB | [下载](https://github.com/liruiying1/Cog-TD/releases/download/v1.0/tahoe_Y_1.mat) |

也可在 [Release 页面](https://github.com/liruiying1/Cog-TD/releases/tag/v1.0) 手动下载。建议放到 `dataset/` 目录，路径由 `--data` 指定。

MAT 文件中观测变量名为 `Y`（合成数据）或 `HSI_1`（Tahoe），形状 [波段, 高, 宽, 时相]；合成数据另含真值 `A` 与 `M_nt`，用于计算指标。

## 快速使用

在仓库根目录运行，`--data` 替换为下载后的本机路径。程序按 `--dataset` 自动选择随包先验（`priors/`）和权重（`weights/`）。

    python -m pip install -r requirements.txt
    python run.py predict --dataset syn1 --data /path/to/synth_dataset_ex1.mat --out results/syn1

运行 syn2 或 Tahoe 时，将 `--dataset` 改为 syn2 或 tahoe，并分别提供 `synth_dataset_ex2.mat` 或 `tahoe_Y_1.mat`。

从头训练时，将 `predict` 改为 `train`，并使用单独的输出目录。预测时可用 `--weights` 指定刚训练保存的 model.pt。结果目录包含 result.mat（丰度、端元、重建）和 metrics.json。训练还会保存 model.pt。合成数据的可选真值用于计算指标，Tahoe 报告观测重建误差。

## 目录结构

    run.py            训练/预测入口
    model.py          编码器、解码器与训练循环
    mthu_core.py      数据规格、指标与保存工具
    config.json       训练与采样超参
    priors/           各数据集的先验与 VCA 初始端元
    weights/          各数据集的预训练权重
