# HeadlineHunters · CIS 5190 Project B

HeadlineHunters（Group ID **151595**）从新闻 URL 的标题判断来源是 **Fox News** 还是 **NBC News**。当前最佳版本是 **v5 紧凑索引**。模型使用 CPU 版 PyTorch 2.9.1 离线推理。

## 当前成果

在课程平台的 **8,000 条隐藏样本**上，v5 最佳版达到 **98.4875%**，CPU 推理用时 **9.04 秒**（**1.13 ms/条**）。课程基线为 **75.50%**，准确率提高 **22.99 个百分点**。当前距离 **99.88%** 目标还差 **112 条正确预测**。 [官方成绩](results/v5_official.json)

| v5 官方候选 | 准确率 | CPU 总推理时间 |
| --- | ---: | ---: |
| **紧凑索引** | **98.4875%** | **9.04 秒** |
| A 批覆盖版 | 98.4875% | 9.83 秒 |
| B 批覆盖版 | 98.4875% | 10.23 秒 |
| A 批综合版 | 98.3250% | 9.90 秒 |

## 数据与方法

- **采集。** 从课程提供的 4,800 条链接出发，遍历 Fox News 和 NBC News 的公开 sitemap，按站点间隔至少 1.1 秒请求，并记录来源和采集时间。A 批新增 **378,586** 条合格标题（Fox **249,062**，NBC **129,524**），形成 **1,174,976** 条训练池和 **1,241,173** 条标题索引。B 批另补采 **197,534** 条 Fox 标题，清理冲突后索引达 **1,438,545** 条。
- **规范化。** 网站域名用于生成标签。输入取 URL 最后一个路径段，完成解码、去文件后缀和小写化，并按连字符或下划线切词，删除任何含数字的完整词。例如 `new-york-district-3-results` 变为 `new york district results`。
- **分组与评估。** 合并规范化后相同的标题，隔离跨来源标签冲突，以相同词袋或共享连续五词的关系划分近重复组。开发集、校准集、独立审计集各 **10,000** 条，每家媒体各占一半。留出组与对应的训练数据和标题索引隔离。 [v5 数据快照](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/d909f72f7e88fc10b9518d24953684f85a4b5838)

## 模型选择

- **两阶段推理。** 对清洗后的标题先做公开语料精确匹配，未命中时由蒸馏 BERT 和词级 TF-IDF 线性 SVM 预测，并用校准集拟合的逻辑回归融合分数。
- **本地对比。** v5 对比了 DeBERTa 教师、BERT 和 DistilBERT 学生、词级和字符级 TF-IDF SVM。扩大训练后，DeBERTa 开发集准确率为 **82.27%**。两组种子的 BERT 蒸馏均优于对应的监督训练。在以 Fox 文章和 NBC 视频为主的 10,000 条未命中审计集上，A 批综合版达 **82.15%**，沿用原回退模型的 A 批覆盖版为 **70.98%**。
- **正式选型。** 表现接近且通过本地验收的候选提交课程平台对测，按官方准确率排序，同分选推理更快的版本。紧凑索引与 A、B 批覆盖版官方同分，耗时最短，因此作为当前发布版。 [实验明细与消融](output/report/Project_B_Report_DRAFT.pdf)

## 1. 获取 v5 模型

在 Windows PowerShell 中运行。安装 Git LFS 后，用以下命令首次克隆并下载 v5 权重。 [Git LFS 安装说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/installing-git-large-file-storage)

```powershell
git lfs install
$env:GIT_LFS_SKIP_SMUDGE = '1'
try {
    git clone --depth 1 https://github.com/SumanaWu/HeadlineHunters.git
    if ($LASTEXITCODE -ne 0) { throw '克隆仓库失败' }
} finally {
    Remove-Item Env:GIT_LFS_SKIP_SMUDGE
}
Set-Location HeadlineHunters
git lfs pull --include="submission/v5_release/model.pt"
Get-FileHash submission/v5_release/model.pt -Algorithm SHA256
```

已有仓库时，在仓库根目录运行 `git pull --ff-only`，再执行上面的 `git lfs pull` 和校验命令。约 **472 MB** 的权重文件应得到 SHA-256 `b1ce83b3aa24c778406939f5a4f9ec13656eed08858445523b8ede0e915a56b3`。模型代码、预处理和权重都在 `submission/v5_release/`，标题索引已包含在权重里。 [三文件校验记录](submission/v5_release/provenance.json)

## 2. 在本地评测 v5

从仓库根目录执行以下命令。示例使用固定发布版本的 **10,000 条 v5 开发集**。CSV 包含 `url` 列，课程评测器从原始 URL 提取标签，并向模型提供清洗后的标题。 [Hugging Face v5 固定快照](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/d909f72f7e88fc10b9518d24953684f85a4b5838)

```powershell
$env:PYTHONUTF8 = '1'
python -m venv .venv-eval
$python = '.\.venv-eval\Scripts\python.exe'
& $python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install numpy scikit-learn

$revision = 'd909f72f7e88fc10b9518d24953684f85a4b5838'
$csv = 'data/v5_release/dev.csv'
New-Item -ItemType Directory -Force 'data/v5_release' | Out-Null
Invoke-WebRequest "https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/resolve/$revision/dev.csv" -OutFile $csv
if ((Get-FileHash $csv -Algorithm SHA256).Hash -ne '25ceaf139e573d699f3f0ff66cd078984cb679a6bb61789804fd563923ef535b') {
    throw 'v5 开发集 SHA-256 校验失败'
}

& $python 'Final Proj B/eval_project_b.py' `
  --model submission/v5_release/model.py `
  --preprocess submission/v5_release/preprocess.py `
  --weights submission/v5_release/model.pt `
  --csv $csv
```

命令会输出本地开发集准确率、平均推理耗时和总推理耗时。上面的 **98.4875%／9.04 秒**来自课程隐藏评测。

## 3. 课程提交

1. 打开课程平台的 **Student Submissions**，将 Group ID 填为 **151595**、Alias 填为 **HeadlineHunters**。 [课程 Leaderboard](https://huggingface.co/spaces/cis5190-fall26/NewsHeadlineClassifier)
2. 从 `submission/v5_release/` 分别选择 `model.pt`、`model.py` 和 `preprocess.py`，点击 **Upload and Queue Evaluation**。
3. 在 **Submission Status** 按 Group ID 查询。已入队时按时间戳跟进结果。

课程评测使用 CPU，限时 **7 分钟**。当前发布版的官方记录为 `20261127T035814Z`。

## 项目文件与核心代码

| 用途 | 路径 |
| --- | --- |
| 发布权重 | [`submission/v5_release/model.pt`](submission/v5_release/model.pt)（Git LFS） |
| 推理与预处理 | [`model.py`](submission/v5_release/model.py)、[`preprocess.py`](submission/v5_release/preprocess.py)、[发布校验记录](submission/v5_release/provenance.json) |
| 数据采集与分组 | [`pipeline/collect_v5.py`](pipeline/collect_v5.py)、[`pipeline/prepare_v5.py`](pipeline/prepare_v5.py) |
| 训练与融合 | [`pipeline/run_v5.py`](pipeline/run_v5.py)、[`pipeline/train_distilbert.py`](pipeline/train_distilbert.py)、[`pipeline/fit_v4_fusion.py`](pipeline/fit_v4_fusion.py)（v5 复用） |
| 索引导出与 CPU 验收 | [`pipeline/export_lookup.py`](pipeline/export_lookup.py)、[`pipeline/profile_v5_compact.py`](pipeline/profile_v5_compact.py)、[`pipeline/cpu_acceptance_v5.py`](pipeline/cpu_acceptance_v5.py) |
| 课程评测与实验记录 | [课程评测器](Final%20Proj%20B/eval_project_b.py)、[官方结果](results/v5_official.json)、[实验进度](results/v5_progress.json) |
| 英文报告与图表 | [五页 PDF](output/report/Project_B_Report_DRAFT.pdf)、[LaTeX 源文件](output/report/Project_B_Report_DRAFT.tex)、[成绩图](output/report/v5_official_accuracy.png) |

当前分支通过 Git LFS 分发 v5 发布权重。较早候选保留实验配置、指标和官方记录；如需重跑对照，使用对应训练脚本重新生成权重。

## 最终交付

- **Leaderboard 模型包。** 上传 `submission/v5_release/` 的权重、模型代码和预处理脚本。
- **英文报告。** 提交 `output/report/` 下的五页 PDF，保留 LaTeX 和图表用于编辑。报告覆盖数据采集、模型对照、独立评估、官方成绩和成员分工，并列出数据集链接。
- **代码与视频。** 按课程要求在 Gradescope 提交报告、代码和不超过 10 分钟的演示视频。仓库中提供[视频计划与讲稿](output/video/Video_Plan_and_Script_DRAFT.txt)。

## 下一阶段优化方向

详见 [v6 优化计划](Plan.md)。
