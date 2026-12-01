"""Fit a two-branch linear ensemble using strictly out-of-fold train predictions."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from threadpoolctl import threadpool_limits
from common import corpus

ROOT=Path(__file__).resolve().parents[1]

def run(args):
    directory=ROOT/'results'/args.name
    metrics=json.loads((directory/'metrics.json').read_text())
    configs=[max([m for m in metrics if m['feature']==feature],key=lambda r:r['dev_accuracy']) for feature in ('word','char')]
    rows,_=corpus(args.csv)
    rs={s:[r for r in rows if r['split']==s] for s in ('train','dev')}
    texts={s:[r['text'].replace('-',' ') for r in rset] for s,rset in rs.items()}
    labels={s:np.array([int(r['label']=='NBC') for r in rset]) for s,rset in rs.items()}
    oof=np.zeros((len(texts['train']),2));dev=np.zeros((len(texts['dev']),2));branches=[]
    folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=42).split(texts['train'],labels['train']))
    for j,cfg in enumerate(configs):
        path=directory/f"{cfg['feature']}_{cfg['classifier']}_{cfg['C']}.joblib"
        artifact=joblib.load(path);branches.append(artifact)
        for f,(tr,va) in enumerate(folds):
            vec=clone(artifact['vectorizer']);model=clone(artifact['classifier'])
            x=vec.fit_transform([texts['train'][i] for i in tr]);model.fit(x,labels['train'][tr])
            oof[va,j]=model.decision_function(vec.transform([texts['train'][i] for i in va]))
            print(cfg['feature'],'OOF',f+1,flush=True)
        dev[:,j]=artifact['classifier'].decision_function(artifact['vectorizer'].transform(texts['dev']))
    meta=LogisticRegression(C=1.,random_state=42).fit(oof,labels['train'])
    prediction=meta.predict(dev)
    record={'feature':'word_char_oof','dev_accuracy':float(accuracy_score(labels['dev'],prediction)),
            'coefficients':meta.coef_.tolist(),'intercept':meta.intercept_.tolist(),'branches':configs}
    joblib.dump({'branches':branches,'meta':meta,'record':record},directory/'ensemble.joblib')
    (directory/'ensemble_metrics.json').write_text(json.dumps(record,indent=2))
    np.savez_compressed(directory/'oof.npz',scores=oof,labels=labels['train'])
    print('ENSEMBLE',record,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('csv',nargs='+');args=p.parse_args()
    with threadpool_limits(limits=6):run(args)
