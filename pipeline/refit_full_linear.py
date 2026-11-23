"""Final all-public-data refit after the independent evaluation is locked and recorded."""
import json
from pathlib import Path
import joblib,numpy as np
from sklearn.base import clone
from threadpoolctl import threadpool_limits
from common import corpus
ROOT=Path(__file__).resolve().parents[1]
assert (ROOT/'results/final_independent_test.json').exists()
a=joblib.load(ROOT/'results/neural_fusion/fusion.joblib')
rows,_=corpus([ROOT/'Final Proj B/url_train.csv',ROOT/'data/v3/FoxNews.csv',ROOT/'data/v3/NBC.csv',ROOT/'data/v3/NBC_targeted.csv'])
anchor,_=corpus([ROOT/'Final Proj B/url_train.csv']);anchor={r['text'] for r in anchor}
vec=clone(a['linear']['vectorizer']);clf=clone(a['linear']['classifier'])
with threadpool_limits(limits=6):
 x=vec.fit_transform([r['text'].replace('-',' ') for r in rows]);y=np.array([int(r['label']=='NBC') for r in rows])
 clf.fit(x,y,sample_weight=np.array([10. if r['text'] in anchor else 1. for r in rows]))
a['linear']=dict(a['linear'],vectorizer=vec,classifier=clf)
a['refit']={'rows':len(rows),'scope':'all collected public rows after independent evaluation; no remaining internal holdout for this refitted version','neural_component':'unchanged epoch-2 model','fusion_calibration':'unchanged OOF/held-out-train calibration','linear_configuration':'locked word SVM C=0.25, original-data weight 10'}
out=ROOT/'results/full_refit';out.mkdir(exist_ok=True)
joblib.dump(a,out/'fusion.joblib');(out/'provenance.json').write_text(json.dumps(a['refit'],indent=2));print(a['refit'],flush=True)
