import csv,json
from pathlib import Path
import numpy as np
from common import headline,split
ROOT=Path(__file__).resolve().parents[1]
urls=[r['url'] for r in csv.DictReader(open(ROOT/'Final Proj B/url_train.csv'))]
texts=[headline(u) for u in urls];indices=np.random.default_rng(42).permutation(len(texts))
train={texts[i] for i in indices[:3360]};dev=[texts[i] for i in indices[3360:4080]]
result={'raw_rows':len(texts),'unique_headlines':len(set(texts)),
 'naive_random_row_train_rows':3360,'naive_random_row_dev_rows':len(dev),
 'naive_random_row_dev_exact_overlap_rows':sum(t in train for t in dev),
 'stable_group_dev_exact_overlap_rows':len({t for t in texts if split(t)=='dev'} & {t for t in texts if split(t)=='train'})}
(ROOT/'results/duplicate_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
