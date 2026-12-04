# v7 training, packaging, and verification

Use Python 3.12. Install the CPU dependencies from the [main README](../README.md). The released checkpoint requires only its three submission files and the course runtime.

## Verify or reconstruct the dataset selections

```sh
python -X utf8 -B pipeline/verify_v7_release.py --audit-csv data/frozen_corpus/audit.csv
python -B -m pipeline.v7.export_data --output data/v7_hf_upload/v7
```

The verifier checks the three release files, the course evaluator, strict CPU loading, batch prediction, and the optional 10,000-row Audit. The data exporter uses the pinned `train.csv` to regenerate the control, articles, and format-gate selections. [Data locations and hashes](../data/README.md)

## Reproduce the v7 BERT candidates

Download the four frozen CSVs into `data/frozen_corpus/` and obtain the v6 starting package. The separate worktree requires a full clone. The commands below use a Unix shell or Git Bash.

```sh
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../HeadlineHunters-v6 d2114013b79178801308c86a7d274e23c1deb15d
git -C ../HeadlineHunters-v6 lfs pull --include="submission/v6_release/model.pt" --exclude=""
mkdir -p data/v6_release_reference data/frozen_corpus
cp ../HeadlineHunters-v6/submission/v6_release/{model.py,preprocess.py,model.pt} data/v6_release_reference/

dataset="https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026"
revision="aab5016ad494f1bd1830d866eb92417bebf9b217"
for split in train dev calibration audit; do
  curl -fL "$dataset/resolve/$revision/$split.csv" -o "data/frozen_corpus/$split.csv" || break
done

python -B -m pipeline.v7.train_v7 train --device cpu
python -B -m pipeline.v7.train_v7 evaluate
```

Training updates only the final BERT block, pooler, and classifier. Dev selects between the matched arms, then the historical Audit compares the winner with v6. For repeat runs, choose a new `--run-dir` for both commands and a new `--output` for evaluation.

## Rebuild the format gate and CPU export

The [v7 source directory](v7/) retains the selected format fusion, tiered refinement, disagreement correction, and both CPU packaging stages. The commands below use the original staged paths. The historical recent headline probe and reference prediction files used for the original packaging comparisons are separate experiment inputs. Obtain those original files and receipts from the run author to reproduce the end-to-end export and its exact verification. The included v7 package and the public Audit verifier can run immediately after Git LFS download.

```sh
python -B -m pipeline.v7.probe_v7_format_fusion --device cpu
python -B -m pipeline.v7.refine_v7_format --device cpu
python -B -m pipeline.v7.probe_v7_disagreement --device cpu
python -B -m pipeline.v7.package_v7_format build --run experiments/v7_format_tiered \
  --disagreement-run experiments/v7_disagreement --fox-to-nbc-only --output submission/v7_fox_to_nbc
python -B -m pipeline.v7.package_v7_format verify --run experiments/v7_format_tiered \
  --disagreement-run experiments/v7_disagreement --fox-to-nbc-only --output submission/v7_fox_to_nbc
python -B -m pipeline.v7.package_v7_fused_cls
python -B -m pipeline.v7.package_v7_packed_tokens
```

The full CPU export expects the original `experiments/v7/recent_probe_predictions.csv` and the prediction ledgers in `experiments/v7_recent_stratified/` and `experiments/v7_recent_stratified_near/`. Verification uses those ledgers to compare predictions on the original cohorts. [v7 release receipt](../results/v7_release_manifest.json) · [Historical source snapshot](https://github.com/SumanaWu/HeadlineHunters/tree/207be2edac99bbe81110f7d2cd4bfaff8a1ec562)
