"""Build a versioned Hugging Face-ready dataset, preserving experimental splits."""
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter
from common import corpus
ROOT=Path(__file__).resolve().parents[1]
paths=[ROOT/'Final Proj B/url_train.csv',ROOT/'data/v3/FoxNews.csv',ROOT/'data/v3/NBC.csv',ROOT/'data/v3/NBC_targeted.csv']
rows,conflicts=corpus(paths);out=ROOT/'output/dataset';out.mkdir(parents=True,exist_ok=True)
fields=['url','headline','label','split','group_sha256','source_sitemap','lastmod','collected_at']
for split in ('train','dev','test'):
 with (out/(split+'.csv')).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
  for r in rows:
   if r['split']!=split:continue
   writer.writerow({'url':r['url'],'headline':r['text'].replace('-',' '),'label':r['label'],'split':split,
       'group_sha256':hashlib.sha256(('42:'+r['text']).encode()).hexdigest(),
       **{k:r.get(k,'') for k in ('source_sitemap','lastmod','collected_at')}})
summary={'rows':len(rows),'labels':dict(Counter(r['label'] for r in rows)),
 'splits':dict(Counter(r['split'] for r in rows)),'quarantined_conflicting_headlines':len(conflicts),
 'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')}}
(out/'manifest.json').write_text(json.dumps(summary,indent=2))
(out/'quarantined_headlines.json').write_text(json.dumps(conflicts,indent=2))
(out/'README.md').write_text('''---
language:
- en
task_categories:
- text-classification
pretty_name: HeadlineHunters Fox News and NBC URL Headlines
configs:
- config_name: default
  data_files:
  - split: train
    path: train.csv
  - split: validation
    path: dev.csv
  - split: test
    path: test.csv
---

# HeadlineHunters URL Headline Dataset

Collected for the University of Pennsylvania CIS 5190 Fall 2026 Project B, Group 151595.
This repository provides versioned dataset files and a file-hash manifest.

## Sources and collection

The dataset combines the course-provided 4,800 links with additional links collected from public Fox News and NBC News sitemaps. Collection was rate-limited to approximately one new request per second per publisher and cached locally. The source sitemap and collection timestamp are included when available. No article bodies or images were collected for model training.

## Labels and inputs

Labels are inferred from the URL hostname: FoxNews or NBC. Model input is only the final URL headline segment: decode percent escapes, remove HTML/PHP-style extensions, split on hyphens/underscores, remove every token containing a digit, lowercase, and replace separators with spaces. Domain, section and numeric identifiers are excluded from model features.

## Cleaning and splits

Exact normalized headline duplicates are merged. Headlines found with both labels are quarantined, since a headline-only classifier cannot reliably resolve them. The split is a stable SHA-256 hash of `42:` plus the normalized hyphenated headline, using the first 16 hexadecimal digits modulo 100: 0–69 train, 70–84 validation, 85–99 test. Identical headlines cannot cross splits. Near-duplicate events and templates can remain across splits and are a limitation.

Only the training split may be used to fit vocabulary, IDF or model parameters during model comparison. The test split is reserved for final internal evaluation. This is our collected internal dataset, not the hidden course leaderboard dataset.

## Fields and timestamps

`url` preserves the raw public link. `headline` is model input. `label` is publisher. `split` is the immutable allocation. `group_sha256` identifies the canonical headline group. `source_sitemap`, `lastmod` and `collected_at` describe collection provenance. **lastmod is the sitemap last-modified timestamp, not a verified publication date.** Original course rows may have empty provenance fields.

## Limitations and rights

Coverage follows publisher sitemap availability and is not a random sample of all news. Topics, video headlines, shopping pages and historical archives have different proportions across sources. Labels describe publisher origin and do not establish political bias or factual accuracy. Publisher content rights remain with the respective publishers; this dataset redistributes public links and derived URL slugs, not full articles. Please attribute both publishers and the course starter data when using it.

## Counts

See manifest.json for exact counts, split sizes, quarantined conflicts and file hashes. Team member attribution will be added when supplied.
''')
print(json.dumps(summary,indent=2))
