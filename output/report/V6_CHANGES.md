# V6 release notes and experiment summary

## Release decision

The selected three-file package is the indexed v6 model with **98.5250%** course accuracy and **9.1450 s** official CPU inference. On 8,000 titles it scored 7,882 correct. The v5 compact release scored 7,879 correct at 98.4875% and 9.0406 s. The official gain is 3 net correct predictions and 0.0375 percentage points. This is an aggregate score comparison. The official per-title pairings and index hit counts are unknown.

The course screenshot and machine-readable scores are retained in [results](../../results/v6_official.json). The delivered copy matches the saved indexed v6 package byte for byte. The SHA-256 receipt identifies that local package. The course screenshot contains aggregate metrics.

## Training and model changes

The experiment starts with the team’s v5 compact release and frozen public A Train snapshot. Both arms use 16,384 groups and retain publisher balance. The released training mixture uses 8,192 Fox ordinary articles and 8,192 NBC titles, of which 2,048 are ordinary articles and 6,144 are videos. A matched alternate arm replaces 4,096 NBC video slots with length-matched NBC articles. One title per connected group is used, with exclusions for v5 Calibration, Dev, Audit and the designated v6 split groups.

The first 11 BERT blocks are frozen. Both arms use the same encoded prefix, seed 42, 512 updates, batch size 32, AdamW at `2e-5`, weight decay 0.01 and gradient clipping at 1.0. The final transformer block, pooler and two-class head account for all 20 changed checkpoint tensors. The exported inference code and preprocessing match v5 byte for byte. The compact 1,241,173-key A index, TF-IDF SVM and linear fusion parameters stay the same.

The experiment logic and original configuration are archived in `experiments/v6_a_mix/` in the sibling v5 checkout. Its `train_mix.py` and `prepare_mix.py` reproduce the controlled training from that checkout with its pinned snapshots. `package_trial.py` and `compare_indexed.py` describe how the trained tail was exported and combined with the frozen index. This review folder contains the final model, the evaluator and the package verification workflow.

## Paired public readout

| Cohort | v5 compact | Released v6 | Net correct | Fixed / harmed | Paired 95% CI (pp) | Exact McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical v5 Dev | 68.84% | 72.33% | +349 | 830 / 481 | [+2.77, +4.22] | 4.10e-22 |
| Historical v5 Audit | 70.98% | 72.02% | +104 | 617 / 513 | [+0.38, +1.71] | 0.00217 |

All 20,000 titles miss the stored index. A separate 4,000-row mixed diagnostic includes 2,000 known index hits. v5 and v6 give the same prediction on every known hit. V6 with index enabled and disabled gives the same prediction on every known miss. The indexed v6 release correctly labels 2,000 of the known hits and 1,436 of the misses on this deliberately constructed workload. The alternate article-heavy training arm improves the A-internal article probe over the selected arm by 3.70 points, and trails the selected arm by 3.32 points on v5 Dev and 1.64 on v5 Audit. The probe bypasses the lookup and measures an A-internal trade-off. [Paired evaluation details](../../results/v6_indexed_local.json)

## Experimental branches

| Experiment | Historical local evidence | Course result | Release decision |
| --- | --- | ---: | --- |
| Indexed v6 with calibrated character CNN | 72.25% Dev, 72.17% Audit. Fox and NBC slice gains traded off. | 98.4750% | Preserve the comparison record. |
| Indexed v6 with a BERT context correction | 74.18% Dev, 74.66% Audit. Relative gains of +1.85 and +2.64 pp versus indexed v6. | 98.5000% | Preserve the strongest local comparison. |
| Direct word and character sparse residual | Up to +3.06 pp on Calibration, with a 3.22 pp loss in Fox recall in that arm. | — | Stopped before historical evaluation. |

The contextual model's local gains did not transfer into a higher official score. These experiments reinforce the need for a new, independently isolated ordinary-article audit and joint evaluation of both publishers. Historical evaluation splits remain useful as regression checks. Any proposed change to formal exact matching requires confirmation from the course team.

## Contributions and reproducibility

The team v5 work supplies the compact reference index, model runtime, public dataset snapshot and course evaluation procedure. The v6 work adds controlled BERT-tail adaptation, paired format-aware evaluation, release comparison, and the recorded experiments on residual classifiers. AI assistance was used for implementation, statistical readouts and local release packaging. The archived original runs preserve detailed configurations, row-level predictions and intermediate weights for team review. This local review folder preserves only the selected checkpoint.

The [validation receipt](../../results/v6_eval_reproduction.json) records the strict load, edge cases, full local CPU runs, and package hashes for this release copy.

## Individual Contribution — Yongyan Zhou

Yongyan Zhou focused on improving classification for headlines that fell outside the exact-match index. He analyzed errors on short and media-format headlines and evaluated character features, pooled BERT representations, and a gated media specialist. For v6, he designed a controlled comparison of article and video training mixtures. Both groups used 16,384 publisher-balanced headlines and the same training budget. One group replaced 4,096 NBC video headlines with length-matched NBC article headlines. The released model used the mixture with more video headlines and fine-tuned BERT’s final block, pooler, and classification head while retaining the team’s v5 title index, word-level TF-IDF SVM, and fusion parameters.

He compared corrected predictions and new errors on the same historical Dev and Audit samples. The selected v6 model improved accuracy from **68.84% to 72.33%** on Dev and from **70.98% to 72.02%** on Audit. On the course leaderboard, it improved from **98.4875% to 98.5250%**, a net gain of **three correct predictions out of 8,000**, with **9.145 seconds** of CPU inference. He also evaluated character CNN and BERT context corrections, documented the differences between local and official results, and verified the three-file release using checkpoint checksums and the course Evaluator.
