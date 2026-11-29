# V6 release verification and training provenance

Run `python -B pipeline/verify_release.py` from the v6 root for SHA-256, strict CPU
loading and batch fixtures. Add `--dataset-dir /path/to/pinned-v5-csvs` to
reproduce the 72.33% Dev and 72.02% Audit results with the course Evaluator.
Use `--receipt /path/to/new-result.json` to save a separate machine-readable
receipt.

The model was trained in the local v5 research archive. With that archive at `../v5`,
the command below starts a fresh matched-mixture reproduction using the
original training scripts and the archived v5 A inputs. Set `run` to a path
that does not exist yet.

```sh
repo="$(cd ../v5 && pwd)"
run="$repo/experiments/v6_a_mix_reproduction"
python -B "$repo/experiments/v6_a_mix/train_mix.py" --repo "$repo" --output "$run" --deadline "$(($(date +%s) + 1800))"
```

The original `prepare_mix.py` sets the group and format quotas. Its `control`
arm supplies the released BERT tail. The archived `package_trial.py` and
`compare_indexed.py` document the weight export and index assembly used for
the frozen package. The release manifest identifies the exact reviewed files.
Training can vary with numerical backend. The original archives retain the
intermediate states and comparison scripts.

- [Training and comparison report](../output/report/V6_CHANGES.md)
- [Frozen data manifest](../output/dataset_v5/manifest.json)
- [Release manifest](../results/release_manifest.json)
