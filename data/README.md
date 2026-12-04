# HeadlineHunters v7 data

The final v7 training path reused the **frozen v5 A corpus**. The four CSVs used by v7 match the public Hugging Face snapshot by SHA-256. The v7 code changes the selection of training rows and uses the frozen calibration split for routing. [Published course dataset](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/main) · [Pinned snapshot](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/aab5016ad494f1bd1830d866eb92417bebf9b217)

| Location | Purpose |
| --- | --- |
| [`frozen_corpus/`](frozen_corpus/) | The four public CSVs, tracked with Git LFS. Train has 1,174,976 titles. Dev, Calibration, and Audit each have 10,000. |
| [`v7_training_manifest.json`](v7_training_manifest.json) | Frozen corpus and v6 starting-checkpoint checksums in one manifest. |
| [`v6_release_reference/`](v6_release_reference/) | The v6 runtime and starting checkpoint for v7 training. The checkpoint uses Git LFS. |
| `data/v7_hf_upload/v7/` | Optional publication bundle regenerated from the frozen train split. |

The two BERT arms each contain 16,384 titles. The released control arm uses 8,192 Fox articles, 2,048 NBC articles, and 6,144 NBC videos. The comparison arm swaps those videos for length-matched NBC articles. The format classifier uses a separate deterministic selection of NBC titles from the same corpus. The recent public cohorts in the release receipt are diagnostics. The shipped checkpoint includes all state needed for inference.

To publish the training selections, add the five files from the optional bundle under `v7/` in the existing Hugging Face repository. `control_samples.csv` is the released BERT training arm, `articles_samples.csv` is the matched comparison, and `format_gate_samples.csv` records the gate's fitting and validation rows. `selection_manifest.json` contains their hashes, and `README.md` documents the selections. [Reproduction commands](../pipeline/README.md)
