# HeadlineHunters · CIS 5190 Project B

HeadlineHunters (Group **151595**) identifies **Fox News** or **NBC News** from the cleaned headline portion of a URL. The final **v7** release recorded **98.56%** official accuracy on 8,000 titles in **7.95 seconds** of CPU inference.

[Official leaderboard](https://huggingface.co/spaces/cis5190-fall26/NewsHeadlineClassifier) · [Published course dataset](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/main) · [Five-page report](output/report/Project_B_Report_DRAFT.pdf) · [Presentation slides](https://docs.google.com/presentation/d/1ze7G7xJ67eU1OL6UmMT6mfUdmwMw0Ab6bKYTWKcL6Hc/edit?usp=sharing)

## How the model improved

| Stage | Main change | Official accuracy |
| --- | --- | ---: |
| Course baseline | Small neural classifier | 75.50% |
| Sparse classifier | Starter-weighted TF-IDF SVM | 84.0625% |
| Neural–sparse fusion | DistilBERT with a word SVM | 89.50% |
| Indexed v4 | Exact title lookup with a distilled BERT/SVM fallback | 97.3500% |
| Compact v5 | Broader title coverage and a faster index representation | 98.4875% |
| Indexed v6 | Fine-tuned the final BERT block, pooler, and classifier | 98.5250% |
| **Final v7** | **Further BERT adaptation, format-aware fusion, and faster CPU inference** | **98.56%** |

The team collected public Fox and NBC sitemap URLs, applied the course title-cleaning rules, and grouped near-duplicates before splitting. v7 kept the **1,241,173-title** index and selected a new 16,384-title sample from the frozen training corpus. On lookup misses, it reduces the SVM weight for video-like titles and can switch a disagreed Fox prediction to NBC. Fused Q/K/V projections, a final-layer CLS-only calculation, and packing of real tokens reduce CPU work. [v7 experiment summary](output/report/V7_CHANGES.md) · [Verification and benchmarks](results/v7_release_manifest.json)

## Verify the release

From the repository root with Python 3.12 and Git LFS, run the following on Windows PowerShell.

```powershell
git lfs pull --include="submission/v7_release/model.pt" --exclude=""
python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.windows.lock.txt
python -X utf8 -B -m unittest discover -s tests -v
python -X utf8 -B pipeline/verify_v7_release.py
```

On macOS ARM64, install `requirements.lock.txt` in place of the two Windows dependency commands. For a full CPU replay, download `audit.csv` from the pinned dataset into `data/frozen_corpus/` and run `python -X utf8 -B pipeline/verify_v7_release.py --audit-csv data/frozen_corpus/audit.csv`. UTF-8 mode lets the course evaluator handle Unicode headlines consistently on Windows. Expected local accuracy on 10,000 historical Audit titles is **74.83%**. [Pinned dataset](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/aab5016ad494f1bd1830d866eb92417bebf9b217)

## Course deliverables

- **Model.** The three v7 submission files go together under Group ID **151595**, alias **HeadlineHunters**. Follow the course guidance on the inherited lookup index. [Release package](submission/v7_release/) · [Release manifest](results/v7_release_manifest.json) · [Course submission portal](https://huggingface.co/spaces/cis5190-fall26/NewsHeadlineClassifier)
- **Data.** The published corpus already contains the four CSVs used by v7. The BERT and format-gate training selections can be regenerated from those files. [Published dataset](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/main) · [Data guide](data/README.md)
- **Report, code, and demo.** Use the report, repository link or code archive, and team video for Gradescope. [PDF](output/report/Project_B_Report_DRAFT.pdf) · [LaTeX](output/report/Project_B_Report_DRAFT.tex) · [v7 pipeline](pipeline/README.md) · [Course evaluator](eval/eval_project_b.py)
