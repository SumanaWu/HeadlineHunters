# HeadlineHunters · CIS 5190 Project B

小组 **HeadlineHunters**，Group ID **151595**。代码仓库：[SumanaWu/HeadlineHunters](https://github.com/SumanaWu/HeadlineHunters)。本项目根据新闻 URL 的标题部分，判断来源是 **FoxNews** 还是 **NBC**。完整优化计划见 [Plan.md](Plan.md)；教授的原始代码、接口说明和本地评测器位于 `Final Proj B/`。

## 项目要求与输入

模型只接收 URL 最后一段标题：去掉域名、栏目路径和文件后缀，解码后按连字符或下划线分词，删除所有含数字的词。例如 `/politics/2024-elections/new-york-district-3-results` 变为 `/new-york-district-results`。训练和推理使用相同规则，不能把域名或栏目作为输入特征。

教授最初提供 4,800 条链接，**额外采集 Fox 与 NBC 链接是项目要求的一部分**。训练可以使用 GPU；最终提交在教授的 **CPU** 环境运行，使用 PyTorch **2.9.1**，限时 **7 分钟**。因此，可以在 Windows RTX 4090 上训练、调参，然后导出在 CPU 上运行的模型。提交时必须保持 CSV 行数与预测顺序一致。

## 当前成果

截至 2026-11-23，目前已确认的最佳课程榜单准确率为 **89.5%**，高于课程基线 **75.5%**。该次 8,000 条输入的官方推理总耗时约 **53.86 秒**。最新可信结果以 [`results/best_submission.json`](results/best_submission.json) 和 `submission/final/provenance.json` 为准，后续训练可能更新它们。

| 阶段 | 课程榜单准确率 | 说明 |
| --- | ---: | --- |
| 课程基线 | 75.5% | 初始提交 |
| 加权词级 TF-IDF + 线性 SVM | 84.0625% | 提高原始训练数据的样本权重 |
| DistilBERT 与线性模型融合 | 85.0125% | 两个分支的分数经逻辑回归融合 |
| 全量数据重训线性分支后融合 | 85.525% | 神经网络保持原权重 |
| 全量数据继续训练神经网络与重训线性分支后融合 | **89.5%** | 当前已确认最佳版本 |

锁定的、全量重训前的融合模型，在独立内部测试集 **33,202 条**上达到 **88.29%**。它和课程隐藏评测集不同，不能直接比较两个百分比。记录独立测试后，我们开始用全部公开数据重训；当前最佳版本已使用内部划分中的数据，因此 **88.29% 不能作为当前全量版本的独立测试成绩**。

已经完成全量 221,667 条数据的预处理一致性检查、输入行数与顺序检查、权重恢复及预测一致性检查，以及 CPU 运行验证。全量神经网络训练及课程榜单评测已完成；状态见 `results/full_refit_pipeline_status.json`，日志见 `results/distilbert_full.log`。启动新任务前先检查状态，避免重复运行。

## 数据集：上传了什么，为什么上传

公开数据集：[SumanaWu/headlinehunters-cis5190-news-source-fall2026](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026)。冻结版本为 `7ee0fe847f6dd983d550b51ea9a5fe02d4970939`。

数据合并了教授提供的链接与我们从两家新闻网站 sitemap 等公开入口采集的链接。去重并隔离 **37 个来源标签冲突的标题**后，共 **221,667 条**：FoxNews 114,708 条，NBC 106,959 条。模型输入仅使用清洗后的标题，来源域名只用于生成标签；没有把新闻正文作为模型输入。

上传内容包括 `train.csv`、`dev.csv`、`test.csv`、记录行数和 SHA-256 的 `manifest.json`、冲突标题清单 `quarantined_headlines.json`，以及说明采集和使用方法的数据集卡片。CSV 保留 URL、标题、标签及可获得的采集来源和时间元数据。sitemap 的 `lastmod` 表示修改时间，不能当作已核实的发表时间。

相同清洗标题始终分到同一组，使用固定 SHA-256 规则划分：训练 **155,453**、开发 **33,012**、内部测试 **33,202**。上传是为了满足数据采集交付要求、固定实验数据版本并方便组员复现。**这个数据集是我们收集的数据，不是教授的隐藏测试集；它也不包含训练后的最佳模型权重。**

## 所用方法与经验

首先复现基线，再比较字符与词级 TF-IDF、线性 SVM、NB-SVM 和 DistilBERT。数据扩充初期，内部开发集的高分没有转化为原始开发集的提升，说明采集数据与评测分布存在差异。因此，后续保留固定开发划分，并提高原始训练样本的权重，而不是只追求数据量。

当前模型结合加权词级 TF-IDF + SVM 与 DistilBERT 的预测分数。神经网络最初使用 50,000 条固定抽样训练数据，序列长度 64、batch size 16、学习率 2e-5；根据开发集选择第 2 个 epoch。融合层使用未进入该神经网络训练子集的 10,000 条训练样本，以及线性模型的三折折外预测进行拟合。独立测试完成后，再开展全量重训。

提交版本将词表、IDF、线性参数、融合参数和神经网络权重一起存入 `model.pt`，推理只依赖评测环境中的 PyTorch、NumPy 和 scikit-learn，无需联网下载模型或安装 Transformers。

## 文件与复现

| 路径 | 内容 |
| --- | --- |
| `pipeline/` | 采集、数据打包、训练、导出、验证、提交与报告脚本 |
| `tests/` | 清洗、分组、冲突隔离与推理接口测试 |
| `results/` | 实验指标、数据校验记录、提交记录与当前最佳结果 |
| `submission/final/` | 当前最佳提交的三份文件及来源记录 |
| `output/` | 本机交付压缩包、图表、五页英文报告草稿和视频脚本 |
| `requirements.txt` | 跨平台直接依赖；先按硬件安装 PyTorch |
| `requirements.lock.txt` | 本次 Mac 实验环境完整依赖快照 |

Git 仓库保存代码、说明和小型实验记录；公开数据通过 Hugging Face 下载。三个指定的 `.pt` 权重通过 Git LFS 与源码一起管理；其他大型权重、原始采集缓存、虚拟环境和 ZIP 不进入普通 Git 提交。本机已有的最佳权重在 `submission/final/model.pt`，也包含在 `output/Leaderboard_Submission.zip`；组员安装 Git LFS 后克隆即可获取权重，也可从 GitHub Release 单独下载。部分历史实验脚本依赖本机的冻结原始快照或已有中间产物；公开数据下载流程支持开始新的 v3 实验，不会自动恢复这些历史产物。

### 下载训练权重与最佳模型

三个权重位于仓库内：`results/distilbert_v2/best.pt`、`results/distilbert_full/best.pt`、`submission/final/model.pt`。它们使用 Git LFS 存储；安装 Git LFS 后执行 `git lfs install`，再克隆仓库（已克隆则执行 `git lfs pull`）。首次下载约 0.76 GiB。Git LFS 存储和下载使用仓库所有者的额度，更新大文件会产生新的存储用量。

组员也可在 [GitHub Release：weights-20261123](https://github.com/SumanaWu/HeadlineHunters/releases/tag/weights-20261123) 下载：

- `distilbert_v2.zip`：第 2 个 epoch 的神经网络训练权重、配置和 tokenizer，适合继续微调并保留原内部测试集的独立性。
- `distilbert_full.zip`：最新全量训练后的神经网络权重、配置和 tokenizer，已使用全部公开数据，内部开发集和测试集不再独立。
- `Leaderboard_Submission.zip`：当前 89.5% 榜单模型的 `model.py`、`preprocess.py`、`model.pt`，用于 CPU 推理与提交。
- `SHA256SUMS.txt`：上述文件的 SHA-256 校验值。下载 Release 后在仓库根目录解压训练权重包即可恢复对应目录。

最新版本以 [Releases 页面](https://github.com/SumanaWu/HeadlineHunters/releases) 中的最新发布及其说明为准。训练权重包仅包含模型参数，不包含优化器状态；从中继续训练会重新初始化优化器。

### Windows RTX 4090：开始新的实验

安装 Git、Git LFS、Python 3.13 和适配的 NVIDIA 驱动，在仓库根目录使用 PowerShell。先安装 CUDA 版 PyTorch，再安装其余依赖；[PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/)列出了 2.9.1 的 CUDA 12.8 版本。

```powershell
git lfs install
git clone https://github.com/SumanaWu/HeadlineHunters.git
cd HeadlineHunters
$env:PYTHONUTF8 = "1"
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
.\.venv\Scripts\python.exe pipeline/download_dataset.py
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -u pipeline/train_distilbert.py --device cuda --name distilbert_4090_v3 --max-train 999999999 --epochs 3 data/published/train.csv data/published/dev.csv data/published/test.csv
```

这条训练命令合并公开文件后按相同规则恢复划分，只用训练分组训练，并在固定抽取的 3,000 条开发样本上选择 epoch；内部测试分组不参与训练。每 500 步保存恢复点，使用同一实验名会检查数据指纹并续训。更换数据或实验设置时使用新名字。当前 CUDA 路径已加入脚本，但尚未在你的 4090 实机验证。

也可以**从现有微调权重继续训练**，不必从预训练模型重新开始。使用 Git LFS 获取仓库内的 `results/distilbert_v2/best.pt`、`config.json` 和 `tokenizer/`；也可从上方 Release 下载并解压 `distilbert_v2.zip`。然后使用新的实验名和 `--initialize`：

```powershell
.\.venv\Scripts\python.exe -u pipeline/train_distilbert.py --device cuda --name distilbert_4090_continue --initialize results/distilbert_v2/best.pt --max-train 999999999 --epochs 3 data/published/train.csv data/published/dev.csv data/published/test.csv
```

这会以现有第 2 个 epoch 的神经网络权重为起点，重新开始优化器和学习率计划，属于继续微调；使用新实验名可避免误读旧恢复点。`results/distilbert_full/best.pt` 是全量训练后的神经网络权重，也可按同样方式连同其配置和 tokenizer 复制后初始化，但它已经看过整个公开数据集（包括内部开发和测试集），因此不能再用这些划分声称独立验证。`submission/final/model.pt` 是融合模型的推理权重，不能直接作为上述训练脚本的初始化文件；继续训练神经网络后还须重新构建或校准融合模型、检查 CPU 性能并与现有最佳版本比较。Windows CUDA 训练尚未在 4090 实机验证。

导出新的神经网络候选模型并使用教授的 **CPU** 评测器验证：

```powershell
.\.venv\Scripts\python.exe pipeline/export_distilbert.py results/distilbert_4090_v3 submission/distilbert_4090_v3
.\.venv\Scripts\python.exe "Final Proj B/eval_project_b.py" --model submission/distilbert_4090_v3/model.py --preprocess submission/distilbert_4090_v3/preprocess.py --weights submission/distilbert_4090_v3/model.pt --csv data/published/dev.csv
```

上述导出的是新的神经网络候选，不会自动替换当前最佳融合模型。优化时先比较相同划分的成绩，再检查 CPU 耗时，最后选择有依据的版本提交。导出脚本将权重映射到 CPU，所以 GPU 训练不会要求最终评测使用 GPU。

### macOS：已有环境

```sh
.venv/bin/python -m unittest discover -s tests
.venv/bin/python pipeline/download_dataset.py
.venv/bin/python pipeline/demo.py --submission submission/final
```

新建 Mac 环境可用 `python3.13 -m venv .venv`，再用 `.venv/bin/python -m pip install -r requirements.txt`。训练默认优先 CUDA，其次 Apple MPS，最后 CPU；也可用 `--device` 明确选择。

## 如何提交当前最佳模型参加比拼

1. 打开教授的 [NewsHeadlineClassifier Space](https://huggingface.co/spaces/cis5190-fall26/NewsHeadlineClassifier)，进入 **Student Submissions**。
2. Group ID 填 **151595**，Alias 填 **HeadlineHunters**。沿用同一 Group ID，便于追踪本组历史成绩。
3. 分别上传 `submission/final/model.py`、`submission/final/preprocess.py`、`submission/final/model.pt`。三份文件必须来自同一版本。若使用 `output/Leaderboard_Submission.zip`，先解压再分别上传。
4. 点击 **Upload and Queue Evaluation**，记下队列或提交时间。无需上传训练数据、README 或整个代码仓库。
5. 在 **Submission Status** 输入 **151595** 并检查状态，再在 **Leaderboard** 对比成绩。界面断开不一定代表评测失败，先查状态，避免重复提交。

也可以用 `python pipeline/submit.py submission/final` 进行实际提交，再用 `python pipeline/check_status.py` 查询。此命令会产生真实榜单提交，适合完成本地验证后的选定版本。全量继续训练的自动流程也会验证后提交，并保留历史上已确认的最高分版本。

## 下一步优化与最终交付

优先利用 4090 完成更充分的神经网络训练，对比学习率、训练轮数与数据采样比例；保留固定验证协议，避免频繁用榜单挑参数。继续检查错误集，重点改善视频、专题等表现较弱的类型，并补采与评测分布更接近的公开标题。数据更多不保证效果更好，应记录每次采集对来源、主题与时间分布的影响。

在验证有收益后，再尝试重新校准融合层、知识蒸馏或量化，始终用 CPU 实测速度与准确率。全量重训已使用原内部测试数据，后续若需要新的独立结论，应另行收集并锁定未见数据。

已有五页英文报告草稿、结果图与视频脚本。最终仍需补充真实组员姓名、Penn ID、实际分工，核对课程正式模板，录制所有组员参与的视频，并完成 Gradescope 提交。排期仅供参考，可在这一两天内集中完成。组员协作建议使用各自分支和 Pull Request，合并时同时提交方法、固定划分指标与 CPU 验证结果。
