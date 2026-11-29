# HeadlineHunters v6 status and next steps

This is the local handoff for the indexed v6 release. The [original team plan](output/report/V6_TEAM_PLAN.md) remains available with its original contents. The team target is 99.88% on 8,000 official titles. That requires 7,991 correct predictions, 109 beyond the current leader.

## Current release

**Indexed v6 reached 98.5250% and 9.145 seconds** on the course leaderboard. It combines the team’s frozen v5 A compact index, Word TF-IDF SVM and score fusion with a BERT tail adapted on 16,384 grouped public headlines. It gains three net correct predictions over the team v5 compact score of 98.4875%. The three-file copy passed SHA-256, strict loading, and full CPU replay. [Official results](results/v6_official.json) · [CPU replay](results/v6_eval_reproduction.json)

| Original v6 direction | Current state | Evidence and next gate |
| --- | --- | --- |
| Evaluation and data coverage | Historical Dev and Audit regression and a mixed workload are complete. | The historical v5 held-out sets both have zero index hits. The A Train article diagnostics are index-exposed. Establish a new group-isolated, publication-verified article audit before claiming independent generalization. Calculate a 70/30 comparison when both datasets are comparably unseen. |
| Exact and near-title matching | The released package uses the unchanged team A index. | The mixed fixture confirms prediction parity on 2,000 exact hits. New near matching requires authentic variants and course approval. Formal exact-index use remains subject to course confirmation. |
| Neural fallback | The selected release adapts the final BERT block, pooler and classifier, with the other 11 blocks frozen. | The contextual residual improved both historical cohorts but scored 98.5000% officially. Retain its results as evidence for future validation. |
| Sparse branch, fusion and routing | The release retains the team Word SVM and fusion. | The direct word and character residual improved Calibration but exceeded the Fox recall drop guard. The calibrated CNN scored 98.4750% officially. Use a fresh article cohort before considering a new candidate. |
| CPU and packaging | The indexed release package passed local CPU verification. | Official inference was 9.145 seconds. The release verification receipt covers macOS ARM64. The Windows CPU environment has a separate lock, with runtime validation pending. |

For model selection, use matched title groups and report publisher recall, paired corrections and errors, and CPU timing. Freeze the candidate before inspecting a new independent audit. The course leaderboard scores are historical evidence and were excluded from training and calibration choices. [Detailed changes and experiments](output/report/V6_CHANGES.md)
