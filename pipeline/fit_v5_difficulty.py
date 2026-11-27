"""Fit five-fold training-only difficulty weights for the matched v5 BERT pilot."""
import csv
import hashlib
import heapq
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

from prepare_v5 import digest, read
from run_v5 import DATA, RESULTS, write_json


def profile():
    path = RESULTS/'v5_oof_difficulty.csv'
    summary_path = RESULTS/'v5_oof_difficulty.json'
    if path.exists() and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        if summary['profile_sha256'] == digest(path):
            return path
    def order(row):
        return hashlib.sha256(('sample42:'+row['text']).encode()).hexdigest()
    training = [row for label in ('FoxNews','NBC')
                for row in heapq.nsmallest(50000,(r for r in read(DATA/'train.csv') if r['label']==label),key=order)]
    training.sort(key=order)
    texts = np.array([row['text'].replace('-',' ') for row in training],dtype=object)
    y = np.array([row['label']=='NBC' for row in training])
    groups = [row['group'] for row in training]
    weights = np.ones(len(training))
    statistics = []
    folds = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    for fold,(fit,valid) in enumerate(folds.split(texts,y,groups),1):
        vec = TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=150000,
                              dtype=np.float32,sublinear_tf=True)
        train = vec.fit_transform(texts[fit])
        model = LinearSVC(C=1.,dual='auto',random_state=42).fit(train,y[fit])
        margin = model.decision_function(vec.transform(texts[valid]))
        wrong = (margin>0)!=y[valid]
        low = np.abs(margin)<=np.quantile(np.abs(margin),.20)
        weights[valid[wrong | low]]=1.5
        record = {'fold':fold,'rows':len(valid),'wrong':int(wrong.sum()),
                  'low_confidence':int(low.sum()),'upweighted':int((wrong|low).sum())}
        statistics.append(record)
        print(record,flush=True)
    temp = path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['text','weight'])
        writer.writerows((row['text'],weight) for row,weight in zip(training,weights))
    temp.replace(path)
    write_json(summary_path,{'source_sha256':digest(DATA/'train.csv'),'profile_sha256':digest(path),
                            'rows':len(training),'folds':statistics,'upweighted':int((weights>1).sum())})
    return path


if __name__=='__main__':
    print(profile())
