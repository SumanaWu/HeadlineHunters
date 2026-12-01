# HeadlineHunters · CIS 5190 Project B · v6

HeadlineHunters（Group ID **151595**）根据新闻 URL 清洗后的标题，判断来源是 **Fox News** 还是 **NBC News**。当前发布的是**带索引的 v6 最佳版**，官方准确率为 **98.5250%**，使用 CPU 离线推理。

## 当前成果

| 版本 | 官方准确率 | 答对数（共 8,000 条） | CPU 总推理时间 |
| --- | ---: | ---: | ---: |
| **v6 带索引发布版** | **98.5250%** | **7,882** | **9.145 秒** |
| v6 BERT 上下文修正版 | 98.5000% | 7,880 | 9.144 秒 |
| 原版 v5 紧凑索引版 | 98.4875% | 7,879 | 9.041 秒 |
| v6 校准字符 CNN 版 | 98.4750% | 7,878 | 9.626 秒 |

以官方准确率为准，v6 带索引版比 v5 紧凑索引版多答对 **3 条**，提高 **0.0375 个百分点**。官方推理用时增加 **0.104 秒**，仍低于课程的 **420 秒**限制。官方结果提供汇总指标，隐藏集的索引命中率及逐条预测差异未知。 [官方成绩与记录来源](results/v6_official.json)

## v6 做了哪些改进

- **改进索引未命中时的分类。** 从冻结的 v5 A 快照中选取 **16,384 条**来源均衡的标题，续训 BERT 最后一层、池化层和分类头。保留前 11 层 BERT、词级 TF-IDF SVM 和原有融合参数。
- **沿用紧凑索引和预处理。** 保留 **1,241,173 条**索引和相同的标题清洗逻辑。更新的 20 个权重张量均来自 BERT 最后一层、池化层和分类头。模型仍只接收清洗后的标题，索引未命中时计算 BERT 和 SVM 分数，再用原有融合方法分类。
- **比较训练数据组成。** 在样本量和训练步数相同的条件下，对比两种普通文章与视频标题的配比。后续的字符 CNN 和 BERT 上下文修正保留为对照实验。 [改进说明、消融与局限](output/report/V6_CHANGES.md)

## 本地评估

| 历史评估集 | 样本数 | 原版 v5 | v6 发布版 | 变化 |
| --- | ---: | ---: | ---: | ---: |
| v5 Dev | 10,000 | 68.84% | **72.33%** | +3.49 个百分点 |
| v5 Audit | 10,000 | 70.98% | **72.02%** | +1.04 个百分点 |

两套历史评估集的**索引命中数均为 0**，因此表中的结果衡量索引未命中时的分类能力。另有一套混合验证数据，特意包含 **2,000 条**已在索引中的标题，v5 和 v6 对这 2,000 条标题的预测逐条一致。 [原始配对评估](results/v6_indexed_local.json) · [发布目录复测记录](results/v6_eval_reproduction.json)

## 项目文件

| 用途 | 文件 |
| --- | --- |
| 发布包 | [模型、预处理和权重三个文件](submission/v6_release/) |
| 完整性校验 | [发布清单](results/release_manifest.json)，包含文件大小、SHA-256、索引校验值和修改的 20 个张量 |
| 评估数据 | [数据说明](data/README.md)和[固定快照清单](output/dataset_v5/manifest.json) |
| 课程材料 | [项目要求](CIS_5190_Final%20Project.pdf)和[本地 Evaluator](Final%20Proj%20B/eval_project_b.py) |
| 研究进展 | [v6 完成情况与后续计划](Plan.md)、[原版原始路线](output/report/V6_TEAM_PLAN.md)、[英文实验总结](output/report/V6_CHANGES.md) |
| 训练与导出源码 | [Pipeline 指南](pipeline/README.md) · [v6 训练](pipeline/v6/train_mix.py) · [v6 抽样](pipeline/v6/prepare_mix.py) · [v6 导出](pipeline/v6/compare_indexed.py) |
| 复现与测试 | [本地复现入口](pipeline/reproduce_v6.py)和[发布包测试](tests/test_release.py) |
| 课程报告 | [五页 PDF 草稿](output/report/Project_B_Report_DRAFT.pdf)和[LaTeX 源文件](output/report/Project_B_Report_DRAFT.tex) |

## 1. 获取 v6 模型

有团队私有仓库访问权限的组员，可以从 `main` 获取 v6。安装 Git LFS 后，在 macOS 终端或 Git Bash 运行。

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch main \
  https://github.com/SumanaWu/HeadlineHunters.git HeadlineHunters-v6
cd HeadlineHunters-v6
git lfs install --local
git lfs pull --include="submission/v6_release/model.pt" --exclude=""
```

## 2. 在本地评估 v6

使用 Python 3.12。现有复测在 macOS ARM64 上使用团队的 `news312` 环境完成。 [直接依赖](requirements.txt) · [macOS 依赖锁](requirements.lock.txt)

```sh
python -m pip install -r requirements.lock.txt
python -B -m unittest discover -s tests -v
```

完整复测使用公开的 v5 A 固定版 Dev 和 Audit。已有数据放在
`data/v5/` 时，可直接运行以下命令。

```sh
python -B pipeline/verify_release.py --dataset-dir data/v5
```

如果手边只有 GitHub 发布包，在仓库根目录用下列命令获取固定的 Dev 和 Audit。

```sh
revision="d909f72f7e88fc10b9518d24953684f85a4b5838"
dataset="https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026"
mkdir -p data/v5
curl -fL "$dataset/resolve/$revision/dev.csv" -o data/v5/dev.csv
curl -fL "$dataset/resolve/$revision/audit.csv" -o data/v5/audit.csv
python -B pipeline/verify_release.py --dataset-dir data/v5
```

若本地已有这两个固定版本的 CSV，可用 `--dataset-dir /path/to/pinned-v5-csvs` 指向所在目录。预期复现 **Dev 72.33%** 和 **Audit 72.02%**。单元测试核对文件哈希、权重的 CPU 严格加载、批推理接口、预处理与结果记录。完整复测还会核对两个 CSV 的哈希并调用课程 Evaluator。模型推理使用包内状态，可离线运行。公开 CSV 用于评估。

Windows x64 使用 CPU 版 PyTorch 和[Windows 依赖锁](requirements.windows.lock.txt)。依赖版本沿用团队 Windows 配置中推理所需的部分，v6 的 Windows 完整复测待完成。

```powershell
python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.windows.lock.txt
python -B -m unittest discover -s tests -v
```

## 3. 复现 v6 训练和导出

仓库包含 v4/v5 的 pipeline 源码，以及实际生成 v6 的抽样、训练和导出脚本。
完整复现还需要固定版 v5 A 的四个 CSV、历史 v5 的参考发布包和 v6 的两个归档末层。
[数据目录说明](data/README.md) · [从 GitHub 克隆后的输入准备与完整 Pipeline 指南](pipeline/README.md)

```sh
python -B pipeline/reproduce_v6.py check
python -B pipeline/reproduce_v6.py prepare --output experiments/v6_prepared
python -B pipeline/reproduce_v6.py export --output experiments/v6_rebuilt
```

`prepare` 复算选样和分组，`export` 从已保存的 control 末层重建带索引的三文件。
完整重训命令、可选对照报告及各脚本用途见 Pipeline 指南。

## 4. 课程提交

获准正式提交时，从 `submission/v6_release/` 选择同一版的三个文件。标题精确匹配用于正式推理前，须经课程方确认。发布清单保存了与已报告官方成绩对应的三文件校验值。

## 获取历史 v5 发布版

更新 v6 前的 `main` 快照为提交 `adfdf4068c346d933ed7fdc032d27f02406258f0`，发布文件位于 `submission/v5_release/`。在团队仓库的完整克隆中创建单独的 worktree，再通过 Git LFS 下载 v5 权重。

```sh
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../HeadlineHunters-v5 adfdf4068c346d933ed7fdc032d27f02406258f0
git -C ../HeadlineHunters-v5 lfs pull --include="submission/v5_release/model.pt" --exclude=""
```

v5 权重的 SHA-256 可在该快照的发布记录中核对。
