# HeadlineHunters · CIS 5190 Project B

HeadlineHunters (Group **151595**) identifies **Fox News** or **NBC News** from the cleaned headline portion of a URL. **v7**, the final repository release, scored **98.56%** on 8,000 examples in **7.95 seconds** of total inference time. 

[Official course leaderboard](https://huggingface.co/spaces/cis5190-fall26/NewsHeadlineClassifier) · [Published course dataset](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/main) · [Five-page report](output/report/Project_B_Report_DRAFT.pdf) · [Presentation Slides](https://docs.google.com/presentation/d/1ze7G7xJ67eU1OL6UmMT6mfUdmwMw0Ab6bKYTWKcL6Hc/edit?usp=sharing)


## How the model improved

| Stage | Main change | Official accuracy |
| --- | --- | ---: |
| Course baseline | Small neural classifier | 75.50% |
| Sparse classifier | Starter-weighted TF-IDF SVM | 84.0625% |
| Neural–sparse fusion | DistilBERT and word SVM | 89.50% |
| Indexed v4 | Exact headline lookup with a distilled BERT/SVM fallback | 97.3500% |
| Compact v5 | Broader index coverage and a faster representation | 98.4875% |
| Indexed v6 | Fine-tuned the final BERT block, pooler and classifier | 98.5250% |
| **Final v7** | **Further BERT tail fine-tuning, two-tier format gating, one-way Fox → NBC correction, and faster CPU inference** | **98.56%** |

The team collected public Fox and NBC sitemap URLs, normalized their final headline segments using the course preprocessing rule, and grouped near-duplicate headlines before splitting. v6 retained the compact index of 1,241,173 titles and adapted the classifier used on lookup misses. It had the highest official accuracy among the tested v6 variants, getting three more predictions right than compact v5 while taking 0.104 seconds longer. Building on v6, v7 reused the title index, URL preprocessing, and word-level SVM, and further fine-tuned BERT’s final encoder block, pooler, and classifier on a balanced sample of Fox and NBC headlines. Its two-tier format gate reduced the SVM contribution for video-like headlines to half its original value, or to a quarter under stricter conditions. When BERT and the SVM disagreed, a calibrated rule could switch an initial Fox prediction to NBC. The final CPU implementation fused the query, key, and value projections, computed only the `[CLS]` output in the last layer, and skipped padded positions in the linear layers. Local verification confirmed that its predictions matched those of the original single-direction classifier on the tested samples. [Official v6 results](results/v6_official.json) · [V6 and v7 changes and ablations](output/report/V7_CHANGES.md) · [v7 verification and benchmark](results/v7_release_manifest.json)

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
