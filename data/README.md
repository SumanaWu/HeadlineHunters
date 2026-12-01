# HeadlineHunters v6 data

The course-required dataset is published on Hugging Face. The release contains the four frozen v5 A corpus CSVs, the v6 adaptation and diagnostic selections, and the earlier v6 splits used to exclude overlapping groups. [Published dataset](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/main) · [Verified revision aab5016](https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/tree/aab5016ad494f1bd1830d866eb92417bebf9b217)

| Location | Contents |
| --- | --- |
| `data/frozen_corpus/` | Local copies of the four frozen CSVs. Train contains 1,174,976 headlines. Dev, Calibration and Audit contain 10,000 each. |
| [`v6_reproduction/`](v6_reproduction/) | The frozen corpus manifest, earlier split, ordered baseline predictions, final v6 selection, both archived BERT tails and their receipts. |
| `data/v5_release_reference/` | Local v5 reference package from Git history, used to reproduce the v6 adaptation and export. |

The model receives cleaned headline text. Publisher domains supply the labels, and format and grouping metadata support sampling and evaluation. The [final release package](../submission/v6_release/) embeds its weights and index for offline inference. [Frozen corpus checksums](v6_reproduction/frozen_corpus_manifest.json) · [How to retrieve and verify local inputs](../pipeline/README.md)
