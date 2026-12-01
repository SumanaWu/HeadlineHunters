# HeadlineHunters 训练、导出与评估 Pipeline

## 源码位置

| 路线 | 对应文件 |
| --- | --- |
| v4 / v5 数据采集与准备 | [collect_v5.py](collect_v5.py)、[prepare_v5.py](prepare_v5.py)、[run_v4.py](run_v4.py) |
| v5 训练、融合与验证 | [run_v5.py](run_v5.py)、[train_neural_fusion.py](train_neural_fusion.py)、[run_v5_ablations.py](run_v5_ablations.py)、[evaluate_v5.py](evaluate_v5.py) |
| v6 分组和训练 | [prepare.py](v6/prepare.py)、[prepare_mix.py](v6/prepare_mix.py)、[train_mix.py](v6/train_mix.py) |
| v6 导出与评估 | [package_trial.py](v6/package_trial.py)、[compare_indexed.py](v6/compare_indexed.py)、[verify_release.py](verify_release.py) |
| v6 实验复现 | [reproduce_v6.py](reproduce_v6.py)、[report_mix.py](v6/report_mix.py) |

本目录根下的原版 pipeline 文件来自 v5 提交
`adfdf4068c346d933ed7fdc032d27f02406258f0`，保留原有相对路径和内容。
它们的原始训练环境锁在 [v5_environment/](v5_environment/)。
如需从头复现 v4/v5，使用该历史提交的工作树和它对应的数据、权重及环境。
v6 主线从已验证的 v5 紧凑索引版权重开始，固定索引、SVM 和融合参数。

## 1. 准备复现输入

从 GitHub 克隆后，在仓库根目录拉取两组归档末层，通过 Git 历史取回 v5 参考包，
并下载固定版的四个公开数据文件。已有对应文件时可以直接运行下一节的校验命令。

```sh
git lfs pull --include="submission/v6_release/model.pt,data/v6_reproduction/selected_run/control_tail.pt,data/v6_reproduction/selected_run/treatment_tail.pt" --exclude=""

GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../HeadlineHunters-v5 adfdf4068c346d933ed7fdc032d27f02406258f0
git -C ../HeadlineHunters-v5 lfs pull --include="submission/v5_release/model.pt" --exclude=""
mkdir -p data/v5_release_reference data/v5
cp ../HeadlineHunters-v5/submission/v5_release/{model.py,preprocess.py,model.pt,provenance.json} data/v5_release_reference/

revision="d909f72f7e88fc10b9518d24953684f85a4b5838"
dataset="https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026"
for split in train calibration dev audit; do
  curl -fL "$dataset/resolve/$revision/$split.csv" -o "data/v5/$split.csv" || break
done
```

这些命令使用 macOS 终端或 Git Bash；历史 worktree 命令要求完整克隆。

## 2. 本地 v6 复现

从仓库根目录运行。现有 `news312` 环境包含训练所需的 Python 3.12、PyTorch、NumPy、SciPy 和 scikit-learn。训练和分组复现入口沿用原 macOS/Linux 实验路径；课程提交模型通过单独的 CPU Evaluator 验证。重生成配对报告还需要 Matplotlib。

```sh
python -B pipeline/reproduce_v6.py check
python -B pipeline/reproduce_v6.py prepare --output experiments/v6_prepared
python -B pipeline/reproduce_v6.py export --output experiments/v6_rebuilt
python -B pipeline/verify_release.py --dataset-dir data/v5
```

- `check` 核对冻结数据、v5 与 v6 三文件、配对预测记录、分组和两组 BERT 末层权重的 SHA-256。
- `prepare` 用原版分组和抽样代码重新生成两组 16,384 条的训练选择及评估分组。
- `export` 用已复核的原始 control 末层和冻结 v5 索引组装三文件。导出到新目录，发布版保留在 `submission/v6_release/`。
- `verify_release.py` 调用课程本地 Evaluator。10,000 条 Dev 与 Audit 的预期准确率分别为 **72.33%** 和 **72.02%**。

如需重跑训练或重生成原配对图表，可以运行以下命令。输出路径须为新目录。

```sh
python -B pipeline/reproduce_v6.py train --output experiments/v6_retrain --minutes 30
python -B pipeline/reproduce_v6.py export --training-run experiments/v6_retrain --output experiments/v6_retrain_package
python -B pipeline/reproduce_v6.py report --output experiments/v6_paired_report
```

训练与导出使用原实验源码。复现入口将当前目录里的数据和权重映射到临时实验布局。
重新训练的权重可能因数值后端有差异。用归档末层导出可以对照发布版的 SHA-256 和张量。
完整数据和归档输入位置见 [data/README.md](../data/README.md)，相关指标见
[v6 本地对照](../results/v6_indexed_local.json)和[本次复现验收记录](../results/v6_pipeline_check.json)。
