"""Train fixed-split sparse classifiers; reserve test labels for final evaluation."""
import argparse
import csv
import json
import time
from pathlib import Path
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from threadpoolctl import threadpool_limits
from common import corpus

ROOT = Path(__file__).resolve().parents[1]


def run(paths, name, weighting=False):
    rows, conflicts = corpus(paths)
    groups = {s: [r for r in rows if r['split'] == s] for s in ('train','dev','test')}
    result_dir = ROOT / 'results' / name; result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / 'audit.json').write_text(json.dumps({'unique': len(rows), 'conflicts': conflicts,
        'split_counts': {s: len(v) for s,v in groups.items()},
        'labels': {lab: sum(r['label']==lab for r in rows) for lab in ('FoxNews','NBC')}}, indent=2))
    for s, rs in groups.items():
        with (result_dir / f'{s}.csv').open('w', newline='') as f:
            w=csv.writer(f);w.writerow(['url']);w.writerows([[r['url']] for r in rs])
    texts = {s: [r['text'].replace('-', ' ') for r in rs] for s,rs in groups.items()}
    y = {s: np.array([int(r['label']=='NBC') for r in rs]) for s,rs in groups.items()}
    anchor,_=corpus([ROOT/'Final Proj B/url_train.csv'])
    anchor_dev=[r for r in anchor if r['split']=='dev']
    anchor_train={r['text'] for r in anchor if r['split']=='train'}
    anchor_x=[r['text'].replace('-',' ') for r in anchor_dev]
    anchor_y=np.array([int(r['label']=='NBC') for r in anchor_dev])
    weights=np.array([10. if r['text'] in anchor_train else 1. for r in groups['train']]) if weighting else None
    metrics = []
    best = -1
    for feature in ('word','char','nb'):
        if feature == 'char':
            vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=200000,
                               dtype=np.float32,sublinear_tf=True)
        elif feature == 'word':
            vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=200000,
                               dtype=np.float32,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b')
        else:
            vec=CountVectorizer(ngram_range=(1,2),min_df=2,max_features=200000,binary=True,
                                token_pattern=r'(?u)\b\w+\b')
        started=time.monotonic();xtr=vec.fit_transform(texts['train']);xdv=vec.transform(texts['dev'])
        ratio=None
        if feature=='nb':
            p=1+np.asarray(xtr[y['train']==1].sum(axis=0)).ravel()
            q=1+np.asarray(xtr[y['train']==0].sum(axis=0)).ravel()
            ratio=np.log((p/p.sum())/(q/q.sum())).astype(np.float32)
            xtr=xtr.multiply(ratio).tocsr();xdv=xdv.multiply(ratio).tocsr()
        for kind in ('logistic','svm') if feature != 'nb' else ('svm',):
            for c in (.25,1.,4.):
                model=(LogisticRegression(C=c,max_iter=300,solver='liblinear',random_state=42) if kind=='logistic'
                       else LinearSVC(C=c,dual='auto',max_iter=3000,random_state=42))
                model.fit(xtr,y['train'],sample_weight=weights);pred=model.predict(xdv)
                acc=float(accuracy_score(y['dev'],pred))
                ax=vec.transform(anchor_x)
                if ratio is not None:ax=ax.multiply(ratio)
                anchor_accuracy=float(accuracy_score(anchor_y,model.predict(ax)))
                record={'anchor_dev_accuracy':anchor_accuracy,'feature':feature,'classifier':kind,'C':c,'dev_accuracy':acc,
                        'features':len(vec.vocabulary_),'elapsed_s':time.monotonic()-started}
                metrics.append(record);print(name,record,flush=True)
                artifact={'vectorizer':vec,'classifier':model,'ratio':ratio,'record':record}
                joblib.dump(artifact,result_dir/f'{feature}_{kind}_{c}.joblib')
                selection=anchor_accuracy if weighting else acc
                if selection>best:
                    best=selection;joblib.dump(artifact,result_dir/'best.joblib')
                (result_dir/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print('COMPLETE',name,'best_dev',best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--weight-anchor',action='store_true');p.add_argument('csv',nargs='+');a=p.parse_args()
    with threadpool_limits(limits=6):run(a.csv,a.name,a.weight_anchor)
