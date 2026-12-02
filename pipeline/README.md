# v6 training and release reproduction

Use Python 3.12. The release verifier runs on Windows and macOS. Use Linux, WSL or macOS for grouping and training, which use the original Unix experiment layout. Use the dependency instructions in the [main README](../README.md) and install Matplotlib for the optional paired-analysis export.

| Entry point | Purpose |
| --- | --- |
| [`verify_release.py`](verify_release.py) | Check the published package and replay the course CPU evaluator on the pinned Dev and Audit CSVs. |
| [`reproduce_v6.py`](reproduce_v6.py) | Verify frozen inputs, regenerate selection, repeat the matched training run, rebuild the indexed checkpoint, or regenerate paired analysis. |
| [`v6/`](v6/) | Sampling, training, export and analysis used by the reproduction entry point. |

## Retrieve the inputs

From the repository root in a macOS shell, WSL or Git Bash, fetch the v6 checkpoints and copy the historical v5 reference files from a separate worktree. Use a full clone for the historical commit.

```sh
git lfs pull --include="submission/v6_release/model.pt,data/v6_reproduction/selected_run/control_tail.pt,data/v6_reproduction/selected_run/treatment_tail.pt" --exclude=""
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../HeadlineHunters-v5 adfdf4068c346d933ed7fdc032d27f02406258f0
git -C ../HeadlineHunters-v5 lfs pull --include="submission/v5_release/model.pt" --exclude=""
mkdir -p data/v5_release_reference data/frozen_corpus
cp ../HeadlineHunters-v5/submission/v5_release/{model.py,preprocess.py,model.pt,provenance.json} data/v5_release_reference/

dataset="https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026"
revision="aab5016ad494f1bd1830d866eb92417bebf9b217"
for split in train calibration dev audit; do
  curl -fL "$dataset/resolve/$revision/$split.csv" -o "data/frozen_corpus/$split.csv" || break
done
```

The v5 reference package supplies the starting checkpoint. The four pinned corpus CSVs and the archived v6 records supply the experiment inputs. [Data layout](../data/README.md) · [Historical data collection code](https://github.com/SumanaWu/HeadlineHunters/blob/adfdf4068c346d933ed7fdc032d27f02406258f0/pipeline/collect_v5.py)

## Check and reproduce v6

```sh
python -B pipeline/reproduce_v6.py check
python -B pipeline/reproduce_v6.py prepare --output experiments/v6_prepared
python -B pipeline/reproduce_v6.py export --output experiments/v6_rebuilt
python -B pipeline/verify_release.py --dataset-dir data/frozen_corpus
```

`check` validates the inputs against their receipts. `prepare` regenerates the two 16,384-headline selections and evaluation groups. `export` reconstructs the three-file package from the archived control tail and title index, checking the exported index and tensors against the release.

For a fresh matched training run or the archived paired analysis, choose new output directories.

```sh
python -B pipeline/reproduce_v6.py train --output experiments/v6_retrain --minutes 30
python -B pipeline/reproduce_v6.py export --training-run experiments/v6_retrain --output experiments/v6_retrain_package
python -B pipeline/reproduce_v6.py report --output experiments/v6_paired_report
```

Retrained weights can vary by numerical backend. [Recorded release reproduction](../results/v6_pipeline_check.json) · [Paired evaluation](../results/v6_indexed_local.json)

## Verify the final v7 package

Download the final checkpoint with Git LFS, then run `python -B pipeline/verify_v7_release.py`. Pass `--audit-csv data/frozen_corpus/audit.csv` for the full Audit replay. The research workflow below generates local inputs and outputs under `experiments/`. [Final v7 package](../submission/v7/) · [Release manifest](../results/v7_release_manifest.json)

## v7 训练与评估

两组从同一个经过校验的 v6 权重开始。对照组使用 8,192 条 Fox 文章、2,048 条 NBC 文章和 6,144 条 NBC 视频。文章组共用前两类样本，用 6,144 条标题长度最接近的 NBC 文章替换视频，两个候选的采样和训练顺序由随机种子固定。训练更新 BERT 的最后一个编码层、池化层和分类头。课程推理沿用 v6 的预处理、精确索引、线性模型和融合参数。

在仓库根目录用 Python 3.12 运行。已安装依赖或已有通过校验的 CSV 时，可跳过对应的安装或下载步骤。

```sh
python3.12 -m venv .venv-v7
.venv-v7/bin/python -m pip install -r requirements.lock.txt
mkdir -p data/v5
revision=d909f72f7e88fc10b9518d24953684f85a4b5838
dataset=https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026
for split in train dev audit; do
  curl -fL --retry 2 "$dataset/resolve/$revision/$split.csv?download=true" -o "data/v5/$split.csv.tmp" &&
    mv "data/v5/$split.csv.tmp" "data/v5/$split.csv" || break
done
.venv-v7/bin/python -B pipeline/train_v7.py train --device cpu
.venv-v7/bin/python -B pipeline/train_v7.py evaluate
```

训练默认用 CUDA、MPS 或 CPU。显式指定 `--device cpu` 可复用同样配置下已完成的训练组。换设备或改参数时，给 `train` 和 `evaluate` 都传入相同的新 `--run-dir`，评估输出用不同的 `--output`。Windows 先按根目录 README 安装 CPU 版依赖，Python 路径用 `.venv-v7\Scripts\python.exe`。

默认使用固定历史 Dev 选出 A/B 中表现更好的候选，然后在历史 Audit 上和 v6 比较。历史数据中 NBC 视频居多，这两项结果用于回归检查。`experiments/v7/historical/report.json` 记录正确条数、纠正条数、新增错题、分媒体召回率、CPU 推理时间和包的 SHA-256。`candidate/` 含三个经过严格 CPU 加载验证的课程文件。

独立文章评估使用两份带表头 `url,event_id` 的 CSV。来自同一事件的链接填写同一个 `event_id`，整个事件只放进一份 CSV。两份都需要 Fox 和 NBC 数量相同的普通文章。评估会检查标题索引、固定训练快照和两个评估集之间的标题重叠。建议开发集 2,000 条，封存集 4,000 条。

```sh
.venv-v7/bin/python -B pipeline/train_v7.py evaluate \
  --article-dev data/v7/article_dev.csv \
  --article-audit data/v7/article_audit.csv \
  --output experiments/v7/articles
```

独立评估报告的 `independent_gate_passed` 要求至少 2,000 条开发样本和 4,000 条封存样本。候选在开发集须有净收益，封存集准确率提高至少 0.5 个百分点，任一媒体召回率下降不超过 0.5 个百分点，且封存集 CPU 推理耗时不超过 420 秒。确认课程方允许使用现有标题索引后，把通过验证的候选目录中的 `model.py`、`preprocess.py` 和 `model.pt` 交到[官方 Project B 榜单](https://huggingface.co/spaces/cis5190-fall26/NewsHeadlineClassifier)。使用 Group ID `151595` 和 Alias `HeadlineHunters`，在 Submission Status 查看这次提交，在 Leaderboard 查看历史最佳。

## v8 训练与评估

固定训练快照里没有按当前规则识别出的 Fox 视频。DeBERTa 分支使用各 8,192 条 Fox 和 NBC 普通文章，按标题长度分层，每个近重复组取一条。短标题约占四分之一。推理时标题索引命中由 v7 返回，未命中时比较 v7、DeBERTa、缩放后等权融合和使用标题长度的逻辑回归融合。

从仓库根目录运行。使用 v7 环境和数据，在那里安装 v8 的额外依赖。

```sh
.venv-v7/bin/python -m pip install 'transformers==4.57.6' 'sentencepiece==0.2.1'
.venv-v7/bin/python - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download

revision = 'a36c739020e01763fe789b4b85e2df55d6180012'
folder = Path('data/v8/deberta-v3-small')
snapshot_download('microsoft/deberta-v3-small', revision=revision, local_dir=folder,
                  allow_patterns=['config.json', 'tokenizer_config.json', 'spm.model', 'pytorch_model.bin'])
(folder / 'revision.txt').write_text(revision + '\n', encoding='utf-8')
PY
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-v7/bin/python -B pipeline/train_v8.py \
  --device mps --train-embeddings --run-dir experiments/v8-reproduction
.venv-v7/bin/python -B pipeline/evaluate_v8.py \
  --run-dir experiments/v8-reproduction --output experiments/v8-reproduction/evaluation
```

在支持 CUDA 的主机上选 `--device cuda`。训练可在 CPU 上运行。省略 `--train-embeddings` 会冻结大词表嵌入层，以降低训练内存消耗，此时记录的是另一组训练配置。

历史 Dev 按组分成校准和选型两部分。历史 Audit 用于报告选中的方案和固定对照；最近 158 条公开文章只作为诊断。命令默认使用已经验证过的 v7 原配比候选包。模型权重保存在运行目录的 `deberta/`，`evaluation/fusion.json` 保存系数和选中的策略，`evaluation/report.json` 包含逐组准确率、召回率和配对纠错。此版本的本地推理依赖 Transformers 和 SentencePiece，提交课程评测前仍需验证课程环境的依赖或导出兼容包。

## v9 训练与评估

从 v8 权重继续全量微调，使用 24,576 条新训练样本。Fox 和 NBC 各 12,288 条，NBC 样本中四分之一为视频。按标题长度分层，并排除 v7 两组和 v8 训练样本所属的近重复组。评估脚本还训练同批数据上的字符 TF-IDF SVM，为融合提供一组额外分数。

固定 `calibration.csv` 按标题组拆为两半，一半拟合融合，另一半选择两种改判方向的阈值。只有在校准选型集上同时保住两家召回率且净增加正确条数的策略才会启用。历史 Dev、Audit 和近期文章用于复核，推理耗时不参与选择。

```sh
revision=d909f72f7e88fc10b9518d24953684f85a4b5838
dataset=https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026
curl -fL --retry 2 "$dataset/resolve/$revision/calibration.csv?download=true" -o data/v5/calibration.csv
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-v7/bin/python -B pipeline/train_v8.py \
  --model-dir experiments/v8/deberta --run-dir experiments/v9-reproduction \
  --device mps --train-embeddings --per-publisher 12288 --nbc-video-percent 25 \
  --learning-rate 1.5e-5 --seed 49 \
  --exclude-samples experiments/v8/train_samples.csv \
  --exclude-samples experiments/v7/control_samples.csv \
  --exclude-samples experiments/v7/articles_samples.csv
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-v7/bin/python -B pipeline/evaluate_v9.py \
  --device mps --run-dir experiments/v9-reproduction --output experiments/v9-reproduction/evaluation
```

结果目录包含逐条预测、`report.json`、`fusion.json` 和训练后的 `character.joblib`。`deberta/` 包含神经模型及分词器。本地实验复用 v7 的标题索引和预测路径，用已有 `--probe` 格式可跑文章诊断。

### 打包 v9 准确率优先方案

导出时读取已校验的 v7、v9 权重与融合系数，验证便携分词与训练分词一致，并将 DeBERTa 导出为 CPU TorchScript。运行三个提交文件只用课程环境中的 PyTorch、NumPy 和 scikit-learn。Transformers、SentencePiece 和 protobuf 用于导出。

```sh
.venv-v7/bin/python -m pip install 'protobuf>=5,<7'
.venv-v7/bin/python -B pipeline/package_v9.py build
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-v7/bin/python -B pipeline/package_v9.py verify
```

默认输出 `submission/v9_accuracy/` 中的 `model.py`、`preprocess.py`、`model.pt`。验证会用课程评估器加载三个文件，并把逐条预测与 v9 的准确率优先方案比较。校验值与验证结果保存在 `experiments/v9/submission_verification.json`。

## v7 难例微调

从 v7 提交权重开始。用 BERT 和 SVM 给公开训练池中的标题打分，分别采样 Fox 普通文章、NBC 普通文章和 NBC 视频。每类从误判、靠近分类边界的样本和随机样本中取训练数据，排除 v7 原配比组任务微调用过的标题组。微调一次 BERT 尾部，然后分别保留 25%、50% 和 100% 的权重变化。

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-v7/bin/python -B pipeline/finetune_v7_hard.py --device mps
```

评估默认使用 CPU，共享四个方案的冻结 BERT 前缀。校准集按准确率选择 Fox 召回至少持平的方案，同分优先较小改动。历史 Audit 和近期普通文章用于比较锁定后的结果。`experiments/v7_hard/` 保存样本、三个尾部权重、逐条预测和 `report.json`。

### v7 标题格式门控对照

用固定训练集中的 NBC 普通文章和视频标题训练格式分类器。标题格式留出集确定候选置信阈值，课程校准集按标题组划分，一半在 Fox 召回持平的条件下选择 SVM 权重，另一半用于复核。历史 Audit 与 158 条近期文章分别报告总体和分来源、格式的结果。

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-v7/bin/python -B pipeline/probe_v7_format_fusion.py --device mps
```

结果保存在 `experiments/v7_format_gate/`。用 `--output` 给复跑指定一个新目录。

### 打包 v7 格式门控候选

```sh
.venv-v7/bin/python -B pipeline/package_v7_format.py build
.venv-v7/bin/python -B pipeline/package_v7_format.py verify
```

三个文件生成在 `submission/v7_format_gate/`。导出脚本把格式分类器的词表、系数和阈值写入权重包，课程评测运行时使用 PyTorch、NumPy 和 scikit-learn。验证会比较近期文章和历史 Audit 的逐条预测，并把结果与文件校验值写入 `experiments/v7_format_gate/submission_verification.json`。

### v7 格式门控分级降权

复用原格式模型与 BERT／SVM 分数。对更高格式分数的标题测试进一步降权，并在校准集拟合部分要求 Fox 和 NBC 的正确条数分别至少持平。剩余校准数据、历史 Audit 和近期文章用于复核。

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-v7/bin/python -B pipeline/refine_v7_format.py --device mps
```

结果保存在 `experiments/v7_format_tiered/`。用以下命令单独导出并验证分级候选。

```sh
.venv-v7/bin/python -B pipeline/package_v7_format.py build \
  --run experiments/v7_format_tiered --output submission/v7_format_tiered
.venv-v7/bin/python -B pipeline/package_v7_format.py verify \
  --run experiments/v7_format_tiered --output submission/v7_format_tiered
```

### 双向门槛和普通文章 SVM 对照

双向门槛从分级门控开始，分别在校准集拟合部分选两种改判方向的条件。普通文章对照从训练快照为两家媒体配对，同一对使用相同粗题材、标题长度区间与站点地图的年份字段，有年份和缺失年份分别配对。配对数据按组分出训练、调参和匹配留出；在调参与匹配留出上绕过既有标题索引。两种实验都用历史 Audit 和近期文章复核。

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-v7/bin/python -B pipeline/refine_v7_format.py --device mps --directional
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-v7/bin/python -B pipeline/probe_v7_article_svm.py --device mps
```

结果分别保存在 `experiments/v7_format_directional/` 和 `experiments/v7_article_svm/`。

### 同事件标题对训练

从 NBC 公开月度站点地图为训练快照里的既有链接补 `lastmod`，再用日期相邻与加权标题关键词相似度筛选跨媒体文章。日期为站点修改时间。通过匹配边和原始近重复标题组建立连通组，同组只落在一个划分内。候选是自动匹配结果，抽查之外的配对存在噪声。

```sh
.venv-v7/bin/python -B pipeline/fetch_event_sitemap_dates.py
.venv-v7/bin/python -B pipeline/pair_headline_events.py
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-v7/bin/python -B pipeline/train_v7_event_pairs.py --device mps
```

两组从分级门控版使用的 v7 BERT 权重起步，使用相同训练对与批顺序。一组用分类损失，另一组加上 NBC 标题分数应高于同对 Fox 标题的排序损失。比较每组 50% 和 100% 权重更新。事件校准与留出绕过标题索引，避免存储标签替代分类器测试；历史 Audit 和近期文章使用分级版正常索引和融合逻辑。结果及两组尾部权重保存在 `experiments/v7_event_pairs/`。

### Fox 视频补齐实验

从两家公开的视频站点地图提取标题、发布时间和时长。用相同规则清洗标题，排除明显的媒体名称、直播和非短片，并按网站发布时间的日历周和标题长度为两家配对。数据按时间切分，重复或近重复的标题签名跨划分去除。Fox 视频链接主要是数字 ID，所以视频实验使用公开标题元数据；历史 Audit 与近期文章沿用课程 URL 标题处理。

```sh
.venv-v7/bin/python -B pipeline/fetch_public_video_titles.py
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-v7/bin/python -B pipeline/train_v7_fox_video.py --device mps
```

两组训练各有相同数量的 Fox 和 NBC 样本，复用同一批 NBC 文章和视频。实验组用 Fox 视频替换部分 Fox 普通文章。比较 25%、50% 和 100% 的 BERT 尾部权重更新。视频评估绕过标题索引；历史 Audit 使用正常推理流程。权重、样本、逐条预测和报告保存在 `experiments/v7_fox_video/`。

### 高置信度视频路由

对冻结的视频实验预测比较两种标题格式分数，一种来自原门控，另一种用 Fox 和 NBC 的普通文章及视频培训。两种门槛都从匹配文章留出集控制误触发。在有配对分组的视频校准集中选择策略，要求 Fox 视频召回提升且 NBC 视频召回至少持平。命中标题索引的样本跳过切换。视频留出、历史 Audit 和近期文章用于复核。

```sh
.venv-v7/bin/python -B pipeline/probe_fox_video_routing.py
```

逐条结果和报告位于 `experiments/v7_fox_video_routing/`。

### 分级版离线蒸馏

从固定公开训练快照取标题，排除已记录的各候选微调样本组。对原分级版误判的样本，只接纳同事件、视频和 v9 教师中与已知标签一致的分数。分级版原本答对的样本保留其 BERT 分数作为约束。两组共用标题、初始权重、分批顺序和步数，部署评估使用分级版的原索引与融合规则。

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-v7/bin/python -B pipeline/distill_v7_tiered.py --device mps
```

输出目录是 `experiments/v7_tiered_distilled/`。选型使用 v9 融合权重拟合时留出的校准样本，同时约束两家召回不降。历史 Audit 和近期普通文章用于复核，逐条结果保存在同一目录。
