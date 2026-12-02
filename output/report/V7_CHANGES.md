# V7 release notes and experiment summary

## What v7 adds to v6

- **BERT-tail fine-tuning.** Starting from the indexed v6 checkpoint, v7 continued training the final BERT encoder block, pooler, and source classifier on 16,384 titles. The selected mix used 8,192 Fox articles, 2,048 NBC articles, and 6,144 NBC videos. The compact 1,241,173-title index, URL preprocessing, and word-level TF-IDF SVM carried over from v6.
- **Two-tier format gating.** A classifier scores how much a title resembles a video headline. On title-index misses, the first gate halves the original SVM contribution when the format score crosses its threshold. The second gate reduces the contribution to one quarter of the original for titles with stronger video-like signals and a first-stage score near the decision boundary.
- **One-way correction.** When BERT and the SVM disagree and the format-gated model predicts Fox, a calibrated logistic rule can switch the prediction to NBC. The released rule uses a threshold of 0.65 for that switch.
- **CPU implementation.** The final package fuses the query, key, and value projections, computes only the `[CLS]` output in the last BERT layer, and skips padded positions in the linear layers. The attention calculation still considers all real tokens. [Training and experiment guide](../../pipeline/README.md) · [Final v7 package](../../submission/v7/)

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

Run `python -B pipeline/verify_v7_release.py` after downloading the model weights through Git LFS. The verifier checks the package and can replay the pinned historical Audit. [Verification instructions](../../README.md#final-v7-release)

## V6 history

### Release decision

The selected v6 three-file package was the indexed model with **98.5250%** course accuracy and **9.1450 s** official CPU inference. On 8,000 titles it scored 7,882 correct. The v5 compact release scored 7,879 correct at 98.4875% and 9.0406 s. The official gain is 3 net correct predictions and 0.0375 percentage points. This is an aggregate score comparison. The official per-title pairings and index hit counts are unknown.

The course screenshot and machine-readable scores are retained in [results](../../results/v6_official.json). The delivered copy matches the saved indexed v6 package byte for byte. The SHA-256 receipt identifies that local package. The course screenshot contains aggregate metrics.

### Training and model changes

The experiment starts with the team’s v5 compact release and frozen public A Train snapshot. Both arms use 16,384 groups and retain publisher balance. The released training mixture uses 8,192 Fox ordinary articles and 8,192 NBC titles, of which 2,048 are ordinary articles and 6,144 are videos. A matched alternate arm replaces 4,096 NBC video slots with length-matched NBC articles. One title per connected group is used, with exclusions for v5 Calibration, Dev, Audit and the designated v6 split groups.

The first 11 BERT blocks are frozen. Both arms use the same encoded prefix, seed 42, 512 updates, batch size 32, AdamW at `2e-5`, weight decay 0.01 and gradient clipping at 1.0. The final transformer block, pooler and two-class head account for all 20 changed checkpoint tensors. The exported inference code and preprocessing match v5 byte for byte. The compact 1,241,173-key A index, TF-IDF SVM and linear fusion parameters stay the same.

The v6 pipeline guide identifies the sampling, training and packaging code. The repository contains the final model, the course evaluator, and the release verification workflow. [Pipeline guide](../../pipeline/README.md)

### Paired public readout

| Cohort | v5 compact | Released v6 | Net correct | Fixed / harmed | Paired 95% CI (pp) | Exact McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical v5 Dev | 68.84% | 72.33% | +349 | 830 / 481 | [+2.77, +4.22] | 4.10e-22 |
| Historical v5 Audit | 70.98% | 72.02% | +104 | 617 / 513 | [+0.38, +1.71] | 0.00217 |

All 20,000 titles miss the stored index. A separate 4,000-row mixed diagnostic includes 2,000 known index hits. v5 and v6 give the same prediction on every known hit. V6 with index enabled and disabled gives the same prediction on every known miss. The indexed v6 release correctly labels 2,000 of the known hits and 1,436 of the misses on this deliberately constructed workload. The alternate article-heavy training arm improves the A-internal article probe over the selected arm by 3.70 points, and trails the selected arm by 3.32 points on v5 Dev and 1.64 on v5 Audit. The probe bypasses the lookup and measures an A-internal trade-off. [Paired evaluation details](../../results/v6_indexed_local.json)

### Experimental branches

| Experiment | Historical local evidence | Course result | Release decision |
| --- | --- | ---: | --- |
| Indexed v6 with calibrated character CNN | 72.25% Dev, 72.17% Audit. Fox and NBC slice gains traded off. | 98.4750% | Preserve the comparison record. |
| Indexed v6 with a BERT context correction | 74.18% Dev, 74.66% Audit. Relative gains of +1.85 and +2.64 pp versus indexed v6. | 98.5000% | Preserve the strongest local comparison. |
| Direct word and character sparse residual | Up to +3.06 pp on Calibration, with a 3.22 pp loss in Fox recall in that arm. | — | Stopped before historical evaluation. |

The contextual model's local gains did not transfer into a higher official score. These experiments reinforce the need for a new, independently isolated ordinary-article audit and joint evaluation of both publishers. Historical evaluation splits remain useful as regression checks. Any proposed change to formal exact matching requires confirmation from the course team.

### Contributions and reproducibility

The team v5 work supplies the compact reference index, model runtime, public dataset snapshot and course evaluation procedure. The v6 work adds controlled BERT-tail adaptation, paired format-aware evaluation, release comparison, and the recorded experiments on residual classifiers. AI assistance was used for implementation, statistical readouts and local release packaging. The archived original runs preserve detailed configurations, row-level predictions and intermediate weights for team review. The repository preserves the selected v6 checkpoint alongside the final v7 package.

The [validation receipt](../../results/v6_eval_reproduction.json) records the strict load, edge cases, full local CPU runs, and package hashes for this release copy.

### Individual contributions

- **Geyang Wu** led data collection and cleaning, lexical and neural model comparisons, teacher–student distillation, BERT/SVM fusion, compact indexing, and CPU acceptance. His iterations raised official accuracy from the 75.50% course baseline to 98.4875% in v5. He contributed to the video presentation.
- **Yongyan Zhou** analyzed short and media-format headline errors, compared matched article/video training mixtures, and fine-tuned the last BERT block and classifier. The selected v6 update reached 98.5250% officially, three additional correct predictions over v5. He contributed to the video presentation.
- **Jiayi Pan** created the Google Slides presentation and contributed to the video presentation.
