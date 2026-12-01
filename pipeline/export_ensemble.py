"""Export OOF-trained two-branch sparse ensemble as a single tensor checkpoint."""
import argparse
import json
from pathlib import Path
import joblib
import torch
import numpy as np
from export_linear import PREPROCESS

TEMPLATE='''import json
import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer

class Branch(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.register_buffer("coef", torch.zeros(n))
        self.register_buffer("idf", torch.zeros(n))

class Model(nn.Module):
    def __init__(self, weights_path=None):
        super().__init__()
        self.register_buffer("metadata", torch.zeros(META_SIZE, dtype=torch.uint8))
        self.register_buffer("intercept", torch.zeros(1))
        self.branches=nn.ModuleList([Branch(n) for n in FEATURE_COUNTS])
        self._vectorizers=None
    def predict(self, batch):
        texts=list(batch)
        if not texts:return []
        if self._vectorizers is None:
            configs=json.loads(bytes(self.metadata.tolist()).decode("utf-8"))
            self._vectorizers=[]
            for config, branch in zip(configs,self.branches):
                v=TfidfVectorizer(vocabulary=config["vocabulary"], **config["config"])
                v.idf_=branch.idf.numpy()
                self._vectorizers.append(v)
        scores=np.full(len(texts),self.intercept.item())
        for vec,branch in zip(self._vectorizers,self.branches):
            scores+=np.asarray(vec.transform(texts) @ branch.coef.numpy()).ravel()
        return ["NBC" if score>0 else "FoxNews" for score in scores]

def get_model():return Model()
'''

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('artifact');p.add_argument('destination');a=p.parse_args()
    artifact=joblib.load(a.artifact);meta=artifact['meta'];configs=[];state={};counts=[]
    intercept=float(meta.intercept_[0])
    for i,branch in enumerate(artifact['branches']):
        vec=branch['vectorizer'];clf=branch['classifier'];counts.append(len(vec.vocabulary_))
        params=vec.get_params();keys=['analyzer','ngram_range','min_df','max_df','binary','lowercase','token_pattern','strip_accents','norm','use_idf','smooth_idf','sublinear_tf']
        configs.append({'config':{k:params[k] for k in keys},'vocabulary':{k:int(v) for k,v in vec.vocabulary_.items()}})
        scale=meta.coef_[0,i];state[f'branches.{i}.coef']=torch.tensor(clf.coef_.ravel()*scale,dtype=torch.float32)
        state[f'branches.{i}.idf']=torch.tensor(vec.idf_,dtype=torch.float32)
        intercept+=scale*float(clf.intercept_[0])
    encoded=json.dumps(configs,ensure_ascii=False).encode()
    state['metadata']=torch.tensor(list(encoded),dtype=torch.uint8);state['intercept']=torch.tensor([intercept],dtype=torch.float32)
    out=Path(a.destination);out.mkdir(parents=True,exist_ok=True)
    (out/'model.py').write_text(f'META_SIZE={len(encoded)}\nFEATURE_COUNTS={counts!r}\n'+TEMPLATE)
    (out/'preprocess.py').write_text(PREPROCESS);torch.save(state,out/'model.pt')
    (out/'provenance.json').write_text(json.dumps(artifact['record'],indent=2))
    print('EXPORTED',out)
