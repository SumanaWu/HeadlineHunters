"""Prepare a versioned public-data upload without publishing or exposing credentials."""
import json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def package():
    source=ROOT/'data/v4';out=ROOT/'output/dataset_v4';out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    for name in manifest['files']:shutil.copy2(source/name,out/name)
    shutil.copy2(source/'manifest.json',out/'manifest.json')
    (out/'quarantined_headlines.json').write_text(json.dumps(manifest['conflicts'],indent=2),encoding='utf-8')
    card='''---
language: en
task_categories:
- text-classification
pretty_name: HeadlineHunters v4 public headline collection
configs:
- config_name: v4
  data_files:
  - split: train
    path: train.csv
  - split: validation
    path: dev.csv
  - split: test
    path: audit.csv
---
# HeadlineHunters v4

Public Fox News and NBC URL headlines collected for CIS 5190 Project B.
This is collected public training/evaluation data, not the course hidden test set.
Only normalized URL-tail words are model features. Domains provide labels;
sections and collection metadata are not input features. Article bodies are absent.

The frozen manifest specifies file hashes, source snapshots, conflicting titles,
counts and the grouping rule. Exact duplicates are merged and cross-source label
conflicts quarantined. New development, calibration and audit components share
neither a consecutive five-word span nor an identical word multiset with the old
published corpus. This conservative rule does not prove full semantic independence.

Calibration and historical development/test CSVs are retained as auxiliary files.
The existing all-public-data checkpoint has seen the old corpus; its old internal
splits are not independent. All new held-out components were excluded from v4
training-title lookup and base fitting. Publication of audit labels occurs only
after the locked final audit is complete.

Publisher origin does not indicate truthfulness or political bias. Sitemap
last-modified metadata is not a verified article publication date. Publisher
content remains subject to the respective rights holders' terms.
'''
    (out/'README.md').write_text(card,encoding='utf-8')
    print('Prepared',out,'; publication requires an authenticated Hugging Face account after the final audit.')
if __name__=='__main__':package()
