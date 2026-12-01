import json
from pathlib import Path
import joblib
import numpy as np
from common import corpus
ROOT=Path(__file__).resolve().parents[1]
rows,_=corpus([ROOT/'Final Proj B/url_train.csv'])
rs=[r for r in rows if r['split']=='dev'];x=[r['text'].replace('-',' ') for r in rs];y=np.array([int(r['label']=='NBC') for r in rs])
metrics=[]
for name in ['starter','expanded_v1','expanded_v2','weighted_v2']:
 path=ROOT/'results'/name/'best.joblib'
 if not path.exists():continue
 a=joblib.load(path);xx=a['vectorizer'].transform(x)
 if a['ratio'] is not None:xx=xx.multiply(a['ratio'])
 pred=a['classifier'].predict(xx)
 metrics.append({'experiment':name,'fixed_starter_dev_accuracy':float(np.mean(pred==y)), 'rows':len(y),'model':a['record']})
print(json.dumps(metrics,indent=2))
(ROOT/'results/fixed_dev_comparison.json').write_text(json.dumps(metrics,indent=2))
