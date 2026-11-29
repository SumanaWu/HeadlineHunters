# Evaluation data for indexed v6

V6 uses the frozen team **v5 A** public dataset. Its revision is
`d909f72f7e88fc10b9518d24953684f85a4b5838`. The data release keeps its original name
because this model release reuses the same snapshot. The canonical hashes,
split counts and grouping rule live in the [dataset manifest](../output/dataset_v5/manifest.json).

For a full local CPU reproduction, put the pinned `dev.csv` and `audit.csv` in a
single directory and run the following from the release root.

```sh
python -B pipeline/verify_release.py --dataset-dir /path/to/pinned-v5-csvs
```

Alternatively, store the CSVs under `data/v5/` and pass `--dataset-dir data/v5`.
Bulk CSVs in this folder are ignored. The Evaluator extracts the labels and
masks the source and other URL components before calling the model. The two
10,000-title splits serve historical comparison. [Pinned public dataset](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/d909f72f7e88fc10b9518d24953684f85a4b5838)
