# HeadlineHunters · CIS 5190 Project B · v6

This local review folder contains the **98.5250% official indexed v6 release** for news source classification. Group **151595**, alias **HeadlineHunters**. The model classifies course-cleaned URL headline text as Fox News or NBC News.

## Official results

| Version | Accuracy | Correct / 8,000 | Total CPU inference |
| --- | ---: | ---: | ---: |
| **Released indexed v6** | **98.5250%** | **7,882** | **9.145 s** |
| v6 with BERT context correction | 98.5000% | 7,880 | 9.144 s |
| Team v5 compact release | 98.4875% | 7,879 | 9.041 s |
| v6 with calibrated character CNN | 98.4750% | 7,878 | 9.626 s |

Official accuracy selected the release. It makes **3 more correct predictions** than the team v5 compact release, an improvement of **0.0375 percentage points**. Official runtime increased by **0.104 seconds**, within the course limit of **420 seconds**. The leaderboard aggregates leave its exact-match coverage and individual prediction disagreements unknown. [Course results and attribution](results/v6_official.json)

## What changed in v6

- **The classifier on lookup misses.** Fine-tuned the final BERT block, pooler and classifier on 16,384 publisher-balanced examples from the frozen v5 A snapshot. The first 11 BERT blocks, the word TF-IDF SVM and the affine fusion were retained.
- **The index and input contract.** Carried forward the same compact index with **1,241,173** keys and the same preprocessing bytes. All 20 changed tensors belong to the BERT block, pooler and classifier. Input remains the cleaned headline. On a lookup miss, the model computes BERT and word SVM scores and applies the existing fusion.
- **Matched experiments.** Compared two article/video training mixtures with the same number of examples and updates. Later character and contextual additions remained experimental after official comparison. [Changes, ablations and limitations](output/report/V6_CHANGES.md)

## Public local evaluation

| Historical cohort | Rows | Team v5 | Released v6 | Change |
| --- | ---: | ---: | ---: | ---: |
| v5 Dev | 10,000 | 68.84% | **72.33%** | +3.49 pp |
| v5 Audit | 10,000 | 70.98% | **72.02%** | +1.04 pp |

Both cohorts have **zero index hits**. Their results measure the classifier used on lookup misses. They remain historical comparisons. The controlled mixed diagnostic contains 2,000 deliberately index-exposed rows and verified that both indexed releases agree on all 2,000 predictions. [Original paired evaluation](results/v6_indexed_local.json) · [Reproduction from this folder](results/v6_eval_reproduction.json)

## Files and reproduction

- [Three release files](submission/v6_release/) contain the inference code, preprocessing and a single final checkpoint.
- [Release manifest](results/release_manifest.json) gives file sizes, SHA-256 hashes, the inherited index fingerprint and the 20 changed tensors.
- [Data guide](data/README.md) explains the frozen v5 A snapshot and how to place the public evaluation CSVs. [Dataset manifest](output/dataset_v5/manifest.json)
- [Official project requirements](CIS_5190_Final%20Project.pdf) and [local Evaluator](Final%20Proj%20B/eval_project_b.py) are copied from the team checkout.
- [V6 status and next steps](Plan.md) tracks each original direction against the released model. [Original team roadmap](output/report/V6_TEAM_PLAN.md) · [Experiment write-up](output/report/V6_CHANGES.md)
- [Pipeline guide](pipeline/README.md) documents the local validation workflow and training provenance. [Release tests](tests/test_release.py) cover package loading, preprocessing and review receipts.

### Download from the team repository

The team's `main` branch contains the released v6 files. Team members with
access to the private repository can fetch the released checkpoint using Git LFS.
Run these commands in a macOS shell or Git Bash with Git LFS installed.

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch main \
  https://github.com/SumanaWu/HeadlineHunters.git HeadlineHunters-v6
cd HeadlineHunters-v6
git lfs install --local
git lfs pull --include="submission/v6_release/model.pt" --exclude=""
```

### Set up and test the release

Use Python 3.12. The team’s `news312` environment on macOS ARM64 was used for the
full local replay. [Direct dependencies](requirements.txt) · [macOS lock](requirements.lock.txt)

```sh
python -m pip install -r requirements.lock.txt
python -B -m unittest discover -s tests -v
```

For the full local replay, use the pinned public v5 A Dev and Audit CSVs.
From the repository root, download them once and run the verifier.

```sh
revision="d909f72f7e88fc10b9518d24953684f85a4b5838"
dataset="https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026"
mkdir -p data/v5
curl -fL "$dataset/resolve/$revision/dev.csv" -o data/v5/dev.csv
curl -fL "$dataset/resolve/$revision/audit.csv" -o data/v5/audit.csv
python -B pipeline/verify_release.py --dataset-dir data/v5
```

If you already have both pinned files, pass their directory with
`--dataset-dir /path/to/pinned-v5-csvs`. Expected historical accuracy is
**72.33% on Dev** and **72.02% on Audit**.

The tests verify the file hashes, strict CPU load, batch contract, preprocessing and
recorded result provenance. The verification command additionally checks both public
CSV hashes and runs the copied course Evaluator. The model uses its packaged state for
offline inference. The public data is needed only for evaluation.

For Windows x64, use the CPU wheel and the [Windows lock](requirements.windows.lock.txt).
These instructions use the team’s Windows pins for this inference-only dependency subset.
A full v6 Windows replay remains pending.

```powershell
python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.windows.lock.txt
python -B -m unittest discover -s tests -v
```

For an authorized course submission, select the three files together from `submission/v6_release/`. Confirm course approval for formal use of the inherited exact-match index. The release receipt records the three files associated with the reported course score.

## Retrieve the previous v5 release

The previous main snapshot is commit
`adfdf4068c346d933ed7fdc032d27f02406258f0`. Its released files are under
`submission/v5_release/`. From a full checkout of the team repository, use a
separate worktree and fetch only the old model's Git LFS object.

```sh
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../HeadlineHunters-v5 adfdf4068c346d933ed7fdc032d27f02406258f0
git -C ../HeadlineHunters-v5 lfs pull --include="submission/v5_release/model.pt" --exclude=""
```

The v5 model checksum is recorded in that snapshot's release provenance.
