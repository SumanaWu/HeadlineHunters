# v6 本地数据与复现输入

v6 使用冻结的 **v5 A** 数据，版本
`d909f72f7e88fc10b9518d24953684f85a4b5838`。
[Hugging Face Dataset](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/d909f72f7e88fc10b9518d24953684f85a4b5838) · [文件清单与 SHA-256](../output/dataset_v5/manifest.json)

| 本地路径 | 内容与用途 |
| --- | --- |
| `data/v5/train.csv` | 1,174,976 条冻结训练池标题，供 v6 重新分组和抽样 |
| `data/v5/calibration.csv`、`dev.csv`、`audit.csv` | 各 10,000 条，保留原标注和近重复分组划分 |
| `data/v5_release_reference/` | v5 的三个发布文件及来源清单，供 v6 续训和组装索引 |
| `data/v6_reproduction/earlier_split/` | 早期 v6 分组及校验文件，原实验用来隔离重叠组 |
| `data/v6_reproduction/baseline_replay/` | 冻结 v5 Dev/Audit 的有序预测和校验记录，用于配对对照 |
| `data/v6_reproduction/selected_run/` | v6 抽样记录、评估分组、两组 BERT 末层权重、训练配置和配对结果。control 用于发布，treatment 用于对照 |

课程提交模型在 `submission/v6_release/`，完整推理权重和索引已包含在
`model.pt`。GitHub 保留 `data/v6_reproduction/` 冻结归档，两份末层权重通过 Git LFS 下载。
完整 CSV 由固定版 Hugging Face Dataset 提供，参考 v5 发布包由 Git 历史提供。
`data/v5/` 和 `data/v5_release_reference/` 是本地输入目录。
按 [训练与导出指南](../pipeline/README.md) 下载后，用
`python -B pipeline/reproduce_v6.py check` 核对所有冻结输入。
