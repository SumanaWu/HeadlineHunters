# HeadlineHunters · CIS 5190 Project B

HeadlineHunters (Group **151595**) identifies **Fox News** or **NBC News** from the cleaned headline portion of a URL. **v7**, the final repository release, scored **98.56%** on 8,000 examples in **7.95 seconds** of total inference time. The previous **indexed v6** scored **98.5250%** (7,882 of 8,000) in **9.145 seconds** of CPU inference on the course evaluation.

[Official course leaderboard](https://huggingface.co/spaces/cis5190-fall26/NewsHeadlineClassifier) · [Published course dataset](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/main) · [Five-page report](output/report/Project_B_Report_DRAFT.pdf)

## Final v7 release

The official leaderboard lists v7 on `url_val16k` under **HeadlineHunters**, with **0.99 ms** average inference time and a timestamp of **2026-12-02 12:31:12 UTC**. Using the displayed timings, v7 reduced official total inference time by about **13.1%** compared with v6. [Official course leaderboard](https://huggingface.co/spaces/cis5190-fall26/NewsHeadlineClassifier)

v7 uses the single-direction Fox-to-NBC classifier with fused Q/K/V projections, a CLS-only final encoder output, and linear layers that skip padding. In a local four-thread CPU benchmark with batches of 32, median inference dropped from **4.94 to 3.26 ms per headline** across the same 1,024 headlines, a **34.15%** reduction. All **15,972 prediction checks** matched the original single-direction model, including the historical Audit set (**74.83% accuracy**). The benchmark and Audit figures are local.

```sh
git lfs pull --include="submission/v7/model.pt" --exclude=""
python -B pipeline/verify_v7_release.py
```

The verifier checks all three release files and loads the CPU checkpoint using the course evaluator. To replay the historical Audit, pass `--audit-csv data/frozen_corpus/audit.csv` after retrieving the pinned dataset. [v7 files](submission/v7/) · [v7 verification and benchmark](results/v7_release_manifest.json)

## How the model improved

| Stage | Main change | Official accuracy |
| --- | --- | ---: |
| Course baseline | Small neural classifier | 75.50% |
| Sparse classifier | Starter-weighted TF-IDF SVM | 84.0625% |
| Neural–sparse fusion | DistilBERT and word SVM | 89.50% |
| Indexed v4 | Exact headline lookup with a distilled BERT/SVM fallback | 97.3500% |
| Compact v5 | Broader index coverage and a faster representation | 98.4875% |
| **Indexed v6** | **Fine-tuned the final BERT block, pooler and classifier** | **98.5250%** |
| **Final v7** | **Further BERT tail fine-tuning, two-tier format gating, one-way Fox → NBC correction, and faster CPU inference** | **98.56%** |

The team collected public Fox and NBC sitemap URLs, normalized their final headline segments using the course preprocessing rule, and grouped near-duplicate headlines before splitting. v6 retains the 1,241,173-title compact index and adapts the classifier used on lookup misses. It got three more official predictions right than compact v5 and took 0.104 seconds longer. The selected v6 package had the highest official accuracy among the tested v6 variants. [Official v6 results](results/v6_official.json) · [Experiment summary and ablations](output/report/V6_CHANGES.md)

**What v7 adds on top of v6**

- **BERT tail fine-tuning.** v7 starts from the v6 weights and further trains the final encoder block, pooler, and classifier on a balanced sample of Fox and NBC headlines. It reuses the v6 title index, URL preprocessing, and word-level SVM.
- **Two-tier format gating and one-way correction.** For video-like headlines, the format gate reduces the SVM contribution to half or, under stricter conditions, to a quarter of its original value. When BERT and the SVM disagree, a calibrated rule can switch an initial Fox prediction to NBC.
- **Faster CPU inference.** The final package fuses the query, key, and value projections, computes only the `[CLS]` output in the last layer, and skips padded positions in the linear layers. The local verification compared its predictions with the original single-direction classifier. [v7 verification and benchmark](results/v7_release_manifest.json)

## Verify the release

From the repository root with Python 3.12 and Git LFS, fetch the checkpoint and install CPU dependencies. On Windows PowerShell:

```powershell
git lfs pull --include="submission/v6_release/model.pt" --exclude=""
python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.windows.lock.txt
python -B -m unittest discover -s tests -v
```

On macOS ARM64, install `requirements.lock.txt` in place of the two Windows dependency commands. For a full CPU replay, download the pinned `dev.csv` and `audit.csv` into `data/frozen_corpus/`, then run `python -B pipeline/verify_release.py --dataset-dir data/frozen_corpus`. Expected historical results are **72.33% Dev** and **72.02% Audit** on 10,000 lookup misses per split. [Pinned dataset files](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/aab5016ad494f1bd1830d866eb92417bebf9b217) · [Local replay receipt](results/v6_eval_reproduction.json)

## Course deliverables

- **Model.** Fetch and verify the three v7 release files. For formal submission, confirm the course team's guidance on the inherited exact-match index, then upload the files together under Group ID **151595**, alias **HeadlineHunters**. [Final v7 package](submission/v7/) · [v7 release hashes](results/v7_release_manifest.json) · [Historical v6 package](submission/v6_release/) · [Course leaderboard and submission portal](https://huggingface.co/spaces/cis5190-fall26/NewsHeadlineClassifier)
- **Public dataset.** The course-required dataset is published on Hugging Face Datasets. It includes the frozen corpus, the v6 training selections and evaluation groups, and the earlier split used for overlap exclusion. [Dataset repository and files](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/main) · [Data guide](data/README.md)
- **Report, code, and demo.** Submit the five-page report, code link or archive, and team demo video through Gradescope. [Report PDF](output/report/Project_B_Report_DRAFT.pdf) · [LaTeX source](output/report/Project_B_Report_DRAFT.tex) · [Pipeline and full reproduction](pipeline/README.md) · [Course evaluator](eval/eval_project_b.py)

The research pipeline includes the v7 article-mix comparison, the v8 DeBERTa fusion, and the v9 recall-constrained fusion. Running the research scripts recreates local outputs under the Git-ignored `experiments/` directory. [Research commands](pipeline/README.md#v7-训练与评估)
