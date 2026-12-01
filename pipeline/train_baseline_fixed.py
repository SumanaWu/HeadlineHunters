"""Retrain the supplied baseline on the same immutable split as other models."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'Final Proj B/tested baseline'))
from model import NewsClassifier
from train_baseline import train,set_seed
from common import corpus

torch.set_num_threads(6);set_seed(42)
rows,_=corpus([ROOT/'Final Proj B/url_train.csv'])
groups={s:[r for r in rows if r['split']==s] for s in ('train','dev')}
x={s:[r['text'].replace('-',' ') for r in rs] for s,rs in groups.items()}
y={s:torch.tensor([int(r['label']=='NBC') for r in rs]) for s,rs in groups.items()}
m=NewsClassifier();train(m,x['train'],y['train'],x['dev'],y['dev'],epochs=5)
pred=m.predict(x['dev']);acc=float(np.mean(np.array(pred)==y['dev'].numpy()))
(ROOT/'results/baseline').mkdir(exist_ok=True)
torch.save(m.state_dict(),ROOT/'results/baseline/model.pt')
(ROOT/'results/baseline/metrics.json').write_text(json.dumps({'dev_accuracy':acc,'epochs':5,'seed':42,'train_rows':len(x['train']),'dev_rows':len(x['dev'])},indent=2))
print('BASELINE',acc,flush=True)
