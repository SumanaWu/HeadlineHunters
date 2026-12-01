"""Evaluate a locked linear configuration on explicitly dated recent headlines."""
import csv,json
from pathlib import Path
import joblib,numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score,confusion_matrix
from threadpoolctl import threadpool_limits
from common import corpus,headline,label
ROOT=Path(__file__).resolve().parents[1]
rows,_=corpus([ROOT/'data/v2/FoxNews.csv',ROOT/'data/v2/NBC.csv'])
past=[r for r in rows if r['split']=='train' and len(r.get('lastmod',''))>=10 and r['lastmod'][:10]<'2026-11-01']
known={r['text'] for r in past}
recent={}
for r in csv.DictReader(open(ROOT/'data/recent_published.csv')):
 text=headline(r['url'])
 if text and text not in known and r['published_at'][:10]>='2026-11-01':recent[text]=r
base=joblib.load(ROOT/'results/weighted_v2/best.joblib');vec=clone(base['vectorizer']);model=clone(base['classifier'])
anchor,_=corpus([ROOT/'Final Proj B/url_train.csv']);anchor={r['text'] for r in anchor if r['split']=='train'}
with threadpool_limits(limits=6):
 x=vec.fit_transform([r['text'].replace('-',' ') for r in past]);y=np.array([int(r['label']=='NBC') for r in past])
 model.fit(x,y,sample_weight=np.array([10. if r['text'] in anchor else 1. for r in past]))
 labels=np.array([int(label(r['url'])=='NBC') for r in recent.values()])
 pred=model.predict(vec.transform([t.replace('-',' ') for t in recent]))
result={'training_rows':len(past),'test_rows':len(recent),'accuracy':float(accuracy_score(labels,pred)),
 'confusion_matrix_FoxNews_NBC':confusion_matrix(labels,pred,labels=[0,1]).tolist(),
 'training_timestamp':'sitemap lastmod before 2026-11-01 (not claimed as publication dates)',
 'test_timestamp':'explicit news publication timestamp in November 2026',
 'configuration':base['record']}
(ROOT/'results/temporal_metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
