"""Calibrate a sparse confidence gate with grouped folds, then test on frozen v5 dev."""
import csv
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from evaluate_v5 import compare, load_module
from run_v5 import DATA, RESULTS, ROOT, SUBMISSION, write_json
from v5_policy import local_quality_pass


def normalized_rows(split, preprocess):
    with (DATA/f'{split}.csv').open(encoding='utf-8',newline='') as stream:
        rows = list(csv.DictReader(stream))
    evaluator = load_module('official_cascade',ROOT/'Final Proj B/eval_project_b.py')
    with tempfile.TemporaryDirectory() as temp:
        urls = Path(temp)/'urls.csv'
        with urls.open('w',encoding='utf-8',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['url'])
            writer.writerows([row['url']] for row in rows)
        labels,hidden = evaluator._hide_answers(str(urls))
        try:
            texts,_ = preprocess.prepare_data(hidden)
        finally:
            os.unlink(hidden)
    if labels != [row['label'] for row in rows]:
        raise ValueError('Unexpected labels or input order')
    return texts,np.array(labels)=='NBC',np.array([row['group'] for row in rows])


def group_fit(margin, labels, groups, baseline):
    folds = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    probabilities = np.zeros(len(labels))
    for train, valid in folds.split(margin,labels,groups):
        calibration = LogisticRegression().fit(margin[train,None],labels[train])
        probabilities[valid] = calibration.predict_proba(margin[valid,None])[:,1]
    confidence = np.maximum(probabilities,1-probabilities)
    quick = probabilities > .5
    eligible = []
    for threshold in np.arange(.55,1.00,.01):
        chosen = confidence >= threshold
        predictions = np.where(chosen,quick,baseline)
        baseline_correct = baseline == labels
        correct = predictions == labels
        delta = float(correct.mean()-baseline_correct.mean())
        class_deltas = [float(correct[labels==outlet].mean()-baseline_correct[labels==outlet].mean())
                        for outlet in (False,True)]
        if local_quality_pass(delta,class_deltas) and chosen.any():
            eligible.append((int(chosen.sum()),float(threshold),delta,class_deltas))
    if not eligible:
        return None
    routed,threshold,delta,class_deltas = max(eligible)
    final = LogisticRegression().fit(margin[:,None],labels)
    return {'threshold':threshold,'calibration_routed':routed,'calibration_delta':delta,
            'calibration_class_deltas':class_deltas,
            'coefficient':float(final.coef_[0,0]),'intercept':float(final.intercept_[0])}


@torch.inference_mode()
def main():
    folder = SUBMISSION/'v5_fusion'
    model_file = folder/'model.py'
    source = model_file.read_text(encoding='utf-8')
    sparse_at = '    @torch.inference_mode()\n    def predict(self,batch):\n        texts=list(batch)\n        if not texts:return []\n        self.eval()\n        if self._vectorizer is None:'
    sparse_replacement = '    def sparse_margin(self, texts):\n        if self._vectorizer is None:'
    boundary = '        ids,mask=self.neural.tokenize(texts);logits=self.neural(ids,mask)'
    if source.count(sparse_at)!=1 or source.count(boundary)!=1:
        raise ValueError('Unexpected fusion export layout')
    staged = SUBMISSION/'v5_profiles/cascade'
    staged.mkdir(parents=True,exist_ok=True)
    model_code = source.replace(sparse_at,sparse_replacement).replace(boundary,'''
        return ls
    @torch.inference_mode()
    def predict(self,batch):
        texts=list(batch)
        if not texts:return []
        ls=self.sparse_margin(texts)
        ids,mask=self.neural.tokenize(texts);logits=self.neural(ids,mask)''')
    (staged/'model.py').write_text(model_code,encoding='utf-8')
    (staged/'preprocess.py').write_bytes((folder/'preprocess.py').read_bytes())
    if not (staged/'model.pt').exists():
        os.link(folder/'model.pt',staged/'model.pt')
    preprocess = load_module('cascade_preprocess',folder/'preprocess.py')
    model = load_module('cascade_sparse_setup',staged/'model.py').Model().eval()
    model.load_state_dict(torch.load(folder/'model.pt',weights_only=True,map_location='cpu'),strict=True)
    texts,labels,groups = normalized_rows('calibration',preprocess)
    baseline = np.array([p for i in range(0,len(texts),32) for p in model.predict(texts[i:i+32])])=='NBC'
    calibration = group_fit(model.sparse_margin(texts).astype(float),labels,groups,baseline)
    report = RESULTS/'v5_cascade_gate.json'
    if calibration is None:
        write_json(report,{'status':'not_selected','reason':'No routed group-calibrated gate meets accuracy margins'})
        return
    gate = f'''
@torch.inference_mode()
def cascade_predict(self,batch):
    texts=list(batch)
    if not texts:return []
    sparse=self.sparse_margin(texts)
    score=sparse.astype(np.float64)*{calibration['coefficient']!r}+{calibration['intercept']!r}
    confidence=1/(1+np.exp(-np.abs(score)))
    labels=['NBC' if value>0 else 'FoxNews' for value in score]
    pending=np.flatnonzero(confidence<{calibration['threshold']!r})
    if len(pending):
        values=[texts[index] for index in pending]
        ids,mask=self.neural.tokenize(values)
        logits=self.neural(ids,mask)
        dense=(logits[:,1]-logits[:,0]).numpy()
        fused=dense*self.mix_weight[0].item()+sparse[pending]*self.mix_weight[1].item()+self.mix_intercept.item()
        for index,value in zip(pending,fused):
            labels[index]='NBC' if value>0 else 'FoxNews'
    return labels
Model.predict=cascade_predict
'''
    (staged/'model.py').write_text(model_code+gate,encoding='utf-8')
    comparison = compare(DATA/'dev.csv',packages=[('fusion',folder,False),('cascade',staged,False)],
                         destination=RESULTS/'v5_cascade_dev.json')
    original, candidate = (comparison['models'][name] for name in ('fusion','cascade'))
    delta = candidate['accuracy']-original['accuracy']
    speedup = 1-candidate['inference_s']/original['inference_s']
    recall_deltas = [(candidate['confusion'][label][label]-original['confusion'][label][label])/
                     sum(original['confusion'][label].values()) for label in original['confusion']]
    stable = local_quality_pass(delta,recall_deltas)
    write_json(report,{'status':'qualified_for_retest' if stable and speedup>=.1
                       else 'not_selected','calibration':calibration,'dev_accuracy_delta':delta,
                       'dev_speedup':speedup,'class_guard_passed':stable})


if __name__=='__main__':
    main()
