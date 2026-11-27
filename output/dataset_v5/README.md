---
language: en
task_categories:
- text-classification
configs:
- config_name: v5
  data_files:
  - split: train
    path: train.csv
  - split: validation
    path: dev.csv
  - split: test
    path: audit.csv
  - split: calibration
    path: calibration.csv
---
# HeadlineHunters v5

Public Fox News and NBC URL headlines for CIS 5190 Project B. Training uses
normalized URL-tail words. The domain provides the source label. These data
were collected independently of the course's hidden leaderboard evaluation.

The manifest records SHA-256 checksums and the near-duplicate grouping rule.
The three 10,000-row held-out splits were frozen before fitting. The v5
development and calibration samples pair Fox articles with NBC videos, so
scores are specific to that format mixture. Sitemap last-modified dates carry
no guarantee of original publication time. The dataset includes URL-derived
headlines and collection metadata.
