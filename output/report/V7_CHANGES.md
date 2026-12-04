# V7 release notes and experiment summary

## What v7 adds to v6

- **BERT-tail fine-tuning.** Starting from the indexed v6 checkpoint, v7 continued training the final BERT encoder block, pooler, and source classifier on 16,384 titles. The selected mix used 8,192 Fox articles, 2,048 NBC articles, and 6,144 NBC videos. The compact 1,241,173-title index, URL preprocessing, and word-level TF-IDF SVM carried over from v6.
- **Two-tier format gating.** A classifier scores how much a title resembles a video headline. On title-index misses, the first gate halves the original SVM contribution when the format score crosses its threshold. The second gate reduces the contribution to one quarter of the original for titles with stronger video-like signals and a first-stage score near the decision boundary.
- **One-way correction.** When BERT and the SVM disagree and the format-gated model predicts Fox, a calibrated logistic rule can switch the prediction to NBC. The released rule uses a threshold of 0.65 for that switch.
- **CPU implementation.** The final package fuses the query, key, and value projections, computes only the `[CLS]` output in the last BERT layer, and skips padded positions in the linear layers. The attention calculation still considers all real tokens. [Training and experiment guide](../../pipeline/README.md) · [Final v7 package](../../submission/v7_release/)

## How the changes affected local results

| Stage | Historical Audit accuracy |
| --- | ---: |
| Indexed v6 | 72.02% |
| v7 BERT-tail fine-tuning | 72.67% |
| v7 first format gate | 73.89% |
| v7 two-tier format gate | 74.48% |
| v7 one-way Fox-to-NBC correction | 74.83% |
| Final v7 CPU implementation | **74.83%** |

The final package matched the original v7 single-direction model in all **15,972 prediction checks**, including the 10,000-title Audit, 4,930-title calibration holdout, three recent cohorts, and index-hit checks. In a separate local CPU benchmark on 1,024 Audit titles, the median of three runs with batches of 32 and four threads fell from **4.94 to 3.26 ms per title**, a **34.15%** reduction relative to the original v7 single-direction model. The official **13.1%** reduction uses indexed v6 as its baseline. [v7 checksums, prediction verification, and timing](../../results/v7_release_manifest.json)

Run `python -B pipeline/verify_v7_release.py` after downloading the model weights through Git LFS. The verifier checks the package and can replay the pinned historical Audit. [Verification instructions](../../README.md#verify-the-release)

## Reference release

The indexed v6 baseline scored 98.5250% on the course evaluation in 9.145 seconds of CPU inference. Its checkpoint initializes v7 training. The v6 records and leaderboard screenshot are available in Git history. [Historical v6 release](https://github.com/SumanaWu/HeadlineHunters/tree/d2114013b79178801308c86a7d274e23c1deb15d) · [v6 official results](https://github.com/SumanaWu/HeadlineHunters/blob/d2114013b79178801308c86a7d274e23c1deb15d/results/v6_official.json)
