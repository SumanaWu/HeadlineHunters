# HeadlineHunters · CIS 5190 Project B

HeadlineHunters（Group ID **151595**）根据新闻 URL 的标题判断来源是 **Fox News** 还是 **NBC News**。项目使用公开新闻链接训练模型，最终在教授提供的 CPU 环境中离线推理。

## 当前成果

v5 紧凑索引候选在课程固定的 **8,000 条**隐藏评测上取得 **98.4875% accuracy／9.04 秒**。课程基线为 **75.50%**。距离 99.88% 仍差 112 条正确预测。已提交的 v5 模型均通过 CPU 验收，满足 PyTorch 2.9.1 和七分钟时限。

同一冻结验证集准确率相差不超过 **0.20 个百分点**的已验收候选，分别进行官方对测。最终按**官方准确率优先、同分选官方实测推理更快的版本**。

| 课程榜单版本 | Accuracy | 推理总耗时 |
| --- | ---: | ---: |
| v5 紧凑索引候选 | 98.4875% | 9.04 秒 |
| v5 A 批覆盖候选 | 98.4875% | 9.83 秒 |
| v5 B 批覆盖候选 | 98.4875% | 10.23 秒 |
| v5 综合候选 | 98.3250% | 9.90 秒 |
| v4 已归档版本 | 97.35% | 13.98 秒 |

这轮将公开标题索引从 **897,822** 扩至 **1,241,173** 条，B 批再扩至 **1,438,545** 条。v5 综合候选在 10,000 条独立审计上从 v4 的 **70.98%** 提升到 **82.15%**。该审计以 Fox 文章和 NBC 视频为主。课程正式成绩及本地验收见 [官方结果](results/v5_official.json) 和 [执行状态](results/v5_progress.json)。

本机测试采用 **28 线程**。相对 4 线程，8,000 条全未命中和 90% 命中分别快 **46.5%** 和 **23.6%**，逐行预测一致。

### v4 历史评估

| 评估 | 数据量 | Accuracy | 说明 |
| --- | ---: | ---: | --- |
| 教授官方榜单 | 8,000 | **97.35%** | 隐藏评测，推理 13.98 秒 |
| 新增独立审计集 | 10,000 | **89.83%** | 与训练和标题索引隔离，分布不同于官方评测 |
| 新增开发集 | 10,000 | **89.34%** | 用于比较及选择候选模型 |

v4 归档记录见 [提交校验清单](results/best_submission.json) 和 [v4 审计及部署结果](results/v4_completion.json)。

## 数据与方法

课程提供 4,800 条链接。我们进一步从 Fox News 和 NBC News 的公开 sitemap 采集链接，清洗、去重并隔离来源标签冲突的标题。v4 共 **927,822 条**无冲突标题：训练集 **831,621**，新增开发集、校准集和审计集各 **10,000**，历史开发集 **33,008**，历史测试集 **33,193**。数据包包括 URL、清洗后的标题、标签、划分、冲突清单及校验信息；文章正文不作为模型输入。

模型仅使用 URL 最后一段标题：去掉域名、栏目路径和文件后缀，解码后按连字符或下划线分词，并删除所有含数字的词。例如 `/politics/2024-elections/new-york-district-3-results` 变为 `/new-york-district-results`。域名仅用于生成训练标签，推理输入不包含域名或栏目。

当前最佳模型首先在已采集的公开标题中进行离线精确匹配；未命中时使用 **BERT 学生模型与词级 TF-IDF 线性 SVM 的融合预测**。BERT 学生在 RTX 4090 上通过教师模型蒸馏训练。新开发、校准及审计标题未纳入匹配索引；独立审计结果与官方榜单分数反映不同数据分布。

最终模型、词表、线性参数、融合参数和标题索引存于一个 `model.pt`；提交推理不需要联网下载模型或安装 Transformers。数据集链接：[HeadlineHunters 数据集](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026)。

## 复现当前官方最佳版本

先安装 Git LFS，再在已克隆的仓库中运行以下命令。 [Git LFS 安装说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/installing-git-large-file-storage)

```powershell
git lfs install
git pull --ff-only
git lfs pull --include="submission/v5_release/model.pt"
Get-FileHash submission/v5_release/model.pt -Algorithm SHA256
```

首次克隆并只获取 v5 权重：

```powershell
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone --depth 1 https://github.com/SumanaWu/HeadlineHunters.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location HeadlineHunters
git lfs pull --include="submission/v5_release/model.pt"
```

权重约 **472 MB**，SHA-256 应为 `b1ce83b3aa24c778406939f5a4f9ec13656eed08858445523b8ede0e915a56b3`。

使用 `submission/v5_release/` 中同一版本的 `model.pt`、`model.py` 和 `preprocess.py`，在 CPU 版 PyTorch 2.9.1 环境中运行课程的 `eval_project_b.py`。三份文件的校验值和官方成绩见 [模型来源记录](submission/v5_release/provenance.json)。

v5 CSV 通过本地 `output/dataset_v5/` 数据包单独分发，仓库保留数据说明和校验清单。v4 数据按下文从固定的 Hugging Face 版本下载。

### 训练产物与最佳模型的关系

v4 归档权重 `submission/final/model.pt` 已包含标题索引、BERT 学生和线性融合参数。以下训练产物用于复验或继续训练。

- `results/v4_bert_student/best.pt`：BERT 学生训练权重，可用于继续微调或重新导出。
- `results/v4_fusion/fusion.joblib`：线性模型和融合校准参数，可用于继续研究或重新导出；它不是可单独运行的完整提交模型。

在同一份 **10,000 条 v4 开发集**上，BERT 学生单独预测的 accuracy 为 **88.83%**，线性模型单独预测为 **83.15%**，两者融合为 **89.34%**。v4 将这一融合模型与离线标题精确匹配结合，在教授的隐藏评测集上达到 **97.35%**。

这两份 v4 训练产物通过 Git LFS 提供。当前 v5 最佳推理包使用 `submission/v5_release/` 中同一版本的三个文件。

```powershell
# 需要复验或续训 v4 时按需下载
git lfs pull --include="submission/final/model.pt,results/v4_bert_student/best.pt,results/v4_fusion/fusion.joblib,results/distilbert_v2/best.pt"
```

仓库保留训练代码、评估与消融指标。已完成训练的优化器恢复点、试跑分词器副本和测速中间包不参与分发。

在 Windows PowerShell 中，从仓库根目录创建独立 CPU 环境并安装依赖：

```powershell
$env:PYTHONUTF8 = "1"
python -m venv .venv-eval
.\.venv-eval\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv-eval\Scripts\python.exe -m pip install numpy scikit-learn
```

从 Hugging Face 下载并校验 v4 数据，再运行教授提供的本地评测器：

```powershell
.\.venv-eval\Scripts\python.exe -m pip install requests
.\.venv-eval\Scripts\python.exe pipeline/download_v4.py
```


```powershell
.\.venv-eval\Scripts\python.exe "Final Proj B/eval_project_b.py" `
  --model submission/final/model.py `
  --preprocess submission/final/preprocess.py `
  --weights submission/final/model.pt `
  --csv data/v4/dev.csv
```

固定 v4 开发集上的参考 accuracy 为 **89.34%**；官方 97.35% 来自教授的隐藏评测集，本地无法直接复现该分数。官方评测器按批处理，输入行数和顺序保持不变。

## 课程提交

1. 打开教授的 [NewsHeadlineClassifier Space](https://huggingface.co/spaces/cis5190-fall26/NewsHeadlineClassifier)，进入 **Student Submissions**。
2. Group ID 填 **151595**，Alias 填 **HeadlineHunters**。
3. 分别上传 `submission/v5_release/model.py`、`submission/v5_release/preprocess.py` 和 `submission/v5_release/model.pt`，点击 **Upload and Queue Evaluation**。
4. 在 **Submission Status** 使用 Group ID 查询结果，避免因页面断开而重复提交。

当前 v5 版已获官方 **98.4875%／9.04 秒**，详见 [官方成绩](results/v5_official.json)。再次上传会创建新的评测。

## 项目文件

| 路径 | 内容 |
| --- | --- |
| `submission/v5_release/` | 当前官方最佳模型及校验记录，权重通过 Git LFS 分发 |
| `submission/final/` | 归档的 v4 模型 |
| `output/Leaderboard_Submission.zip` | 本机生成的榜单提交压缩包，不通过 Git 分发 |
| `data/v4/` | 本地 v4 数据；使用下载脚本从 Hugging Face 获取 |
| `output/report/Project_B_Report_DRAFT.pdf` | 五页英文课程报告 |
| `output/report/Project_B_Report_DRAFT.tex` | 报告 LaTeX 源码。将同目录的 `v5_official_accuracy.png` 一起保留即可编译 |
| `output/video/` | 视频计划与讲稿 |
| `pipeline/`、`tests/`、`results/` | 数据及模型脚本、测试和实验记录 |

## 下一阶段优化方向

- **加强评估与错误分析**：在新开发数据上记录两类召回率、混淆矩阵和准确率置信区间，按视频、slideshow、购物、选举和普通新闻等类型分析错误及来源、时间分布；补充标题匹配命中率、命中与未命中的准确率，以及有无匹配索引的消融。此前报告中的视频准确率属于旧模型，不能当作当前模型结果。现有审计集已经用于最终评估；下一轮如需独立结论，应新建未用于训练、校准、索引及模型选择的审计集，保持标题及近重复组隔离。
- **提高数据覆盖和采集可靠性**：针对薄弱标题类型，按来源、时间和类别统计新增数据收益，再决定是否补采；扩展采集器对嵌套 sitemap、请求失败重试和中断恢复的支持。保留采集来源和可核实时间，避免把 sitemap 的 `lastmod` 当作发表时间。比较原始课程开发数据与新增开发数据的表现，检验计划中的 70%／30% 加权选型方案；只使用对各候选模型有效的未见数据进行比较。
- **继续压缩 CPU 耗时**：当前 FP32 在 10,000 条新增开发数据上为 89.34%，动态 INT8 为 88.91%；下降 **0.43 个百分点**，超过原定 0.1 个百分点门槛，因此未选用。后续可比较更精细的量化、序列长度、置信度提前退出和重复标题缓存，并分别测量命中及未命中场景；仅在准确率损失不超过 0.1 个百分点且实际更快时采用。
- **完善交付和实验记录**：补齐当前最佳模型的消融、数据覆盖与速度图表，并在英文报告中区分官方成绩与独立评估。将当前最佳三文件及所需数据版本提供给组员并校验哈希，确保在新机器上可复现；历史权重不能代替当前最佳版本。

## 最终交付

- 英文报告使用课程模板的版式和标题，覆盖采集与分组、模型对照、索引和回退消融、独立评估、官方成绩及组员分工。
- 录制不超过 10 分钟、所有组员参与的视频，展示模型预测。
- 按课程要求完成 Gradescope 报告、视频与代码提交，并在报告中填写数据集链接。
