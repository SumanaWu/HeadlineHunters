# HeadlineHunters · CIS 5190 Project B

HeadlineHunters（Group ID **151595**）根据新闻 URL 的标题判断来源是 **Fox News** 还是 **NBC News**。项目使用公开新闻链接训练模型，最终在教授提供的 CPU 环境中离线推理。

## 当前成果

截至 **2026-11-23（美国东部时间）**，当前最佳版本在课程榜单上达到 **97.35% accuracy**，超过课程基线 **75.5%**。官方评测了 8,000 条输入，推理总耗时 **13.98 秒**；教授的限制为 CPU、PyTorch 2.9.1、7 分钟内完成。

| 评估 | 数据量 | Accuracy | 说明 |
| --- | ---: | ---: | --- |
| 教授官方榜单 | 8,000 | **97.35%** | 隐藏评测，推理 13.98 秒 |
| 新增独立审计集 | 10,000 | **89.83%** | 与训练和标题索引隔离，分布不同于官方评测 |
| 新增开发集 | 10,000 | **89.34%** | 用于比较及选择候选模型 |

官方成绩以 [`results/best_submission.json`](results/best_submission.json) 和 [`submission/final/provenance.json`](submission/final/provenance.json) 为准；审计及部署验证结果见 [`results/v4_completion.json`](results/v4_completion.json)。

## 数据与方法

课程提供 4,800 条链接。我们进一步从 Fox News 和 NBC News 的公开 sitemap 采集链接，清洗、去重并隔离来源标签冲突的标题。v4 共 **927,822 条**无冲突标题：训练集 **831,621**，新增开发集、校准集和审计集各 **10,000**，历史开发集 **33,008**，历史测试集 **33,193**。数据包包括 URL、清洗后的标题、标签、划分、冲突清单及校验信息；文章正文不作为模型输入。

模型仅使用 URL 最后一段标题：去掉域名、栏目路径和文件后缀，解码后按连字符或下划线分词，并删除所有含数字的词。例如 `/politics/2024-elections/new-york-district-3-results` 变为 `/new-york-district-results`。域名仅用于生成训练标签，推理输入不包含域名或栏目。

当前最佳模型首先在已采集的公开标题中进行离线精确匹配；未命中时使用 **BERT 学生模型与词级 TF-IDF 线性 SVM 的融合预测**。BERT 学生在 RTX 4090 上通过教师模型蒸馏训练。新开发、校准及审计标题未纳入匹配索引；独立审计结果与官方榜单分数反映不同数据分布。

最终模型、词表、线性参数、融合参数和标题索引存于一个 `model.pt`；提交推理不需要联网下载模型或安装 Transformers。数据集链接：[HeadlineHunters 数据集](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026)。

## 复现当前最佳版本

当前最佳三份文件位于 `submission/final/`。安装 Git LFS 后，克隆仓库并获取权重：

```powershell
git lfs install
git clone https://github.com/SumanaWu/HeadlineHunters.git
cd HeadlineHunters
git lfs pull
Get-FileHash submission/final/model.pt -Algorithm SHA256
```

最佳权重 SHA-256 应为 `c6f1c6aced45d38c8dd4208b3acb0ced68d6c5001174ff4d3d2a1255e857a753`。仓库同时提供 `results/v4_bert_student/best.pt` 和 `results/v4_fusion/fusion.joblib`，供继续实验；教师权重及优化器恢复点未包含，完整教师训练需要重新训练或另行获取。Git LFS 使用仓库所有者的存储和下载额度。

### 训练产物与最佳模型的关系

当前最佳模型由标题精确匹配、BERT 学生模型和线性模型融合组成。`submission/final/model.pt` 已包含运行这三部分所需的参数和标题索引；组员只需运行或提交最佳模型时，不需要另外加载以下训练产物。

- `results/v4_bert_student/best.pt`：BERT 学生训练权重，可用于继续微调或重新导出。
- `results/v4_fusion/fusion.joblib`：线性模型和融合校准参数，可用于继续研究或重新导出；它不是可单独运行的完整提交模型。

在同一份 **10,000 条新增开发集**上，BERT 学生单独预测的 accuracy 为 **88.83%**，线性模型单独预测为 **83.15%**，两者融合为 **89.34%**，融合比学生单独预测高 **0.51 个百分点**。当前最佳模型将这一融合结果与离线标题精确匹配结合，在教授的隐藏评测集上达到 **97.35%**；官方成绩与开发集成绩来自不同数据，不能直接相减比较。

这两份训练产物通过 Git LFS 提供，适合希望继续优化模型的组员。最终推理和课程提交仍使用 `submission/final/` 中同一版本的三个文件。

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
3. 分别上传 `submission/final/model.py`、`submission/final/preprocess.py` 和 `submission/final/model.pt`，点击 **Upload and Queue Evaluation**。
4. 在 **Submission Status** 使用 Group ID 查询结果，避免因页面断开而重复提交。

97.35% 版本已完成官方提交，详见 `results/best_submission.json`；再次上传会创建新的真实评测。

## 项目文件

| 路径 | 内容 |
| --- | --- |
| `submission/final/` | 官方最佳模型、权重和来源记录 |
| `output/Leaderboard_Submission.zip` | 本机生成的榜单提交压缩包，不通过 Git 分发 |
| `data/v4/` | 本地 v4 数据；使用下载脚本从 Hugging Face 获取 |
| `output/report/Project_B_Report_DRAFT.pdf` | 五页英文报告草稿 |
| `output/video/` | 视频计划与讲稿 |
| `pipeline/`、`tests/`、`results/` | 数据及模型脚本、测试和实验记录 |

## 下一阶段优化方向

- **加强评估与错误分析**：在新开发数据上记录两类召回率、混淆矩阵和准确率置信区间，按视频、slideshow、购物、选举和普通新闻等类型分析错误及来源、时间分布；补充标题匹配命中率、命中与未命中的准确率，以及有无匹配索引的消融。此前报告中的视频准确率属于旧模型，不能当作当前模型结果。现有审计集已经用于最终评估；下一轮如需独立结论，应新建未用于训练、校准、索引及模型选择的审计集，保持标题及近重复组隔离。
- **提高数据覆盖和采集可靠性**：针对薄弱标题类型，按来源、时间和类别统计新增数据收益，再决定是否补采；扩展采集器对嵌套 sitemap、请求失败重试和中断恢复的支持。保留采集来源和可核实时间，避免把 sitemap 的 `lastmod` 当作发表时间。比较原始课程开发数据与新增开发数据的表现，检验计划中的 70%／30% 加权选型方案；只使用对各候选模型有效的未见数据进行比较。
- **继续压缩 CPU 耗时**：当前 FP32 在 10,000 条新增开发数据上为 89.34%，动态 INT8 为 88.91%；下降 **0.43 个百分点**，超过原定 0.1 个百分点门槛，因此未选用。后续可比较更精细的量化、序列长度、置信度提前退出和重复标题缓存，并分别测量命中及未命中场景；仅在准确率损失不超过 0.1 个百分点且实际更快时采用。
- **完善交付和实验记录**：补齐当前最佳模型的消融、数据覆盖与速度图表，并在英文报告中区分官方成绩与独立评估。将当前最佳三文件及所需数据版本提供给组员并校验哈希，确保在新机器上可复现；历史权重不能代替当前最佳版本。

## 最终交付

- 在英文报告中补充真实组员姓名、Penn ID 和实际分工，并核对教授的正式报告模板。
- 录制不超过 10 分钟、所有组员参与的视频，展示模型预测。
- 按课程要求完成 Gradescope 报告、视频与代码提交，并在报告中填写数据集链接。
