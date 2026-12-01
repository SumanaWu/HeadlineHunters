"""Calibrate two-model fusion on train rows unseen by the neural model and linear OOF."""
import hashlib,importlib.util,json
from pathlib import Path
import joblib,numpy as np,torch
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from threadpoolctl import threadpool_limits
from common import corpus
ROOT=Path(__file__).resolve().parents[1];torch.set_num_threads(4)
rows,_=corpus([ROOT/'Final Proj B/url_train.csv',ROOT/'data/v2/FoxNews.csv',ROOT/'data/v2/NBC.csv'])
train=[r for r in rows if r['split']=='train'];dev=[r for r in rows if r['split']=='dev']
order=lambda r:hashlib.sha256(('sample42:'+r['text']).encode()).hexdigest()
neural_train={r['text'] for r in sorted(train,key=order)[:50000]}
calibration=[i for i,r in enumerate(train) if r['text'] not in neural_train]
calibration=sorted(calibration,key=lambda i:order(train[i]))[:10000];calibration_set=set(calibration)
assert all(train[i]['text'] not in neural_train for i in calibration)
folder=ROOT/'submission/distilbert_v2';spec=importlib.util.spec_from_file_location('neural',folder/'model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
neural=module.Model().eval();neural.load_state_dict(torch.load(folder/'model.pt',map_location='cpu'),strict=True)
linear=joblib.load(ROOT/'results/weighted_v2/best.joblib')
anchor,_=corpus([ROOT/'Final Proj B/url_train.csv']);anchor_train={r['text'] for r in anchor if r['split']=='train'}
y=np.array([int(r['label']=='NBC') for r in train]);weights=np.array([10. if r['text'] in anchor_train else 1. for r in train])
texts=[r['text'].replace('-',' ') for r in train];oof=np.zeros(len(train))
with threadpool_limits(limits=6):
 for fold,(tr,va) in enumerate(StratifiedKFold(3,shuffle=True,random_state=42).split(texts,y)):
  selected=[i for i in va if i in calibration_set]
  vec=clone(linear['vectorizer']);model=clone(linear['classifier'])
  x=vec.fit_transform([texts[i] for i in tr]);model.fit(x,y[tr],sample_weight=weights[tr])
  oof[selected]=model.decision_function(vec.transform([texts[i] for i in selected]))
  print('LINEAR OOF',fold+1,flush=True)

def neural_scores(texts):
 outputs=[]
 with torch.inference_mode():
  for i in range(0,len(texts),32):
   ids,mask=neural.tokenize(texts[i:i+32]);logits=neural(ids,mask)
   outputs.extend((logits[:,1]-logits[:,0]).tolist())
 return np.asarray(outputs)

scores=neural_scores([texts[i] for i in calibration]);features=np.column_stack([scores,oof[calibration]])
meta=LogisticRegression(C=1,random_state=42).fit(features,y[calibration])
print('META',meta.coef_,meta.intercept_,flush=True)
results={}
for name,rs in [('anchor',[r for r in anchor if r['split']=='dev']),('expanded',sorted(dev,key=order)[:3000])]:
 x=[r['text'].replace('-',' ') for r in rs];labels=np.array([int(r['label']=='NBC') for r in rs])
 ns=neural_scores(x);ls=linear['classifier'].decision_function(linear['vectorizer'].transform(x))
 pred=meta.predict(np.column_stack([ns,ls]))
 results[name]={'rows':len(x),'neural_accuracy':float(accuracy_score(labels,ns>0)),
                'linear_accuracy':float(accuracy_score(labels,ls>0)),'fusion_accuracy':float(accuracy_score(labels,pred))}
 print(name,results[name],flush=True)
out=ROOT/'results/neural_fusion';out.mkdir(exist_ok=True)
joblib.dump({'linear':linear,'meta':meta,'results':results},out/'fusion.joblib')
(out/'metrics.json').write_text(json.dumps({'calibration_rows':10000,'neural_train_disjoint':True,'linear_folds':3,'results':results,'coef':meta.coef_.tolist(),'intercept':meta.intercept_.tolist()},indent=2))
np.savez_compressed(out/'calibration_scores.npz',scores=features,labels=y[calibration])
