# v6 training and release reproduction

Use Python 3.12. The release verifier runs on Windows and macOS. Use Linux, WSL or macOS for grouping and training, which use the original Unix experiment layout. Use the dependency instructions in the [main README](../README.md) and install Matplotlib for the optional paired-analysis export.

| Entry point | Purpose |
| --- | --- |
| [`verify_release.py`](verify_release.py) | Check the published package and replay the course CPU evaluator on the pinned Dev and Audit CSVs. |
| [`reproduce_v6.py`](reproduce_v6.py) | Verify frozen inputs, regenerate selection, repeat the matched training run, rebuild the indexed checkpoint, or regenerate paired analysis. |
| [`v6/`](v6/) | Sampling, training, export and analysis used by the reproduction entry point. |

## Retrieve the inputs

From the repository root in a macOS shell, WSL or Git Bash, fetch the v6 checkpoints and copy the historical v5 reference files from a separate worktree. Use a full clone for the historical commit.

```sh
git lfs pull --include="submission/v6_release/model.pt,data/v6_reproduction/selected_run/control_tail.pt,data/v6_reproduction/selected_run/treatment_tail.pt" --exclude=""
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../HeadlineHunters-v5 adfdf4068c346d933ed7fdc032d27f02406258f0
git -C ../HeadlineHunters-v5 lfs pull --include="submission/v5_release/model.pt" --exclude=""
mkdir -p data/v5_release_reference data/frozen_corpus
cp ../HeadlineHunters-v5/submission/v5_release/{model.py,preprocess.py,model.pt,provenance.json} data/v5_release_reference/

dataset="https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026"
revision="aab5016ad494f1bd1830d866eb92417bebf9b217"
for split in train calibration dev audit; do
  curl -fL "$dataset/resolve/$revision/$split.csv" -o "data/frozen_corpus/$split.csv" || break
done
```

The v5 reference package supplies the starting checkpoint. The four pinned corpus CSVs and the archived v6 records supply the experiment inputs. [Data layout](../data/README.md) · [Historical data collection code](https://github.com/SumanaWu/HeadlineHunters/blob/adfdf4068c346d933ed7fdc032d27f02406258f0/pipeline/collect_v5.py)

## Check and reproduce v6

```sh
python -B pipeline/reproduce_v6.py check
python -B pipeline/reproduce_v6.py prepare --output experiments/v6_prepared
python -B pipeline/reproduce_v6.py export --output experiments/v6_rebuilt
python -B pipeline/verify_release.py --dataset-dir data/frozen_corpus
```

`check` validates the inputs against their receipts. `prepare` regenerates the two 16,384-headline selections and evaluation groups. `export` reconstructs the three-file package from the archived control tail and title index, checking the exported index and tensors against the release.

For a fresh matched training run or the archived paired analysis, choose new output directories.

```sh
python -B pipeline/reproduce_v6.py train --output experiments/v6_retrain --minutes 30
python -B pipeline/reproduce_v6.py export --training-run experiments/v6_retrain --output experiments/v6_retrain_package
python -B pipeline/reproduce_v6.py report --output experiments/v6_paired_report
```

Retrained weights can vary by numerical backend. [Recorded release reproduction](../results/v6_pipeline_check.json) · [Paired evaluation](../results/v6_indexed_local.json)
