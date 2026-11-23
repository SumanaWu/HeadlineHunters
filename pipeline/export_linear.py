"""Export a fitted sparse classifier as the evaluator's three-file contract."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import torch

TEMPLATE='''import json
import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

class Model(nn.Module):
    def __init__(self, weights_path=None):
        super().__init__()
        self.register_buffer("metadata", torch.zeros(META_SIZE, dtype=torch.uint8))
        self.register_buffer("coef", torch.zeros(N_FEATURES, dtype=torch.float32))
        self.register_buffer("intercept", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("idf", torch.zeros(N_FEATURES, dtype=torch.float32))
        self.register_buffer("ratio", torch.ones(N_FEATURES, dtype=torch.float32))
        self._vectorizer = None

    def predict(self, batch):
        texts = list(batch)
        if not texts:
            return []
        if self._vectorizer is None:
            metadata = json.loads(bytes(self.metadata.tolist()).decode("utf-8"))
            cls = TfidfVectorizer if metadata["tfidf"] else CountVectorizer
            self._vectorizer = cls(vocabulary=metadata["vocabulary"], **metadata["config"])
            if metadata["tfidf"]:
                self._vectorizer.idf_ = self.idf.numpy()
        x = self._vectorizer.transform(texts)
        scores = np.asarray(x @ (self.coef.numpy() * self.ratio.numpy())).ravel() + self.intercept.item()
        return ["NBC" if score > 0 else "FoxNews" for score in scores]

def get_model():
    return Model()
'''
PREPROCESS='''import csv
import re
from urllib.parse import unquote, urlparse

def prepare_data(csv_path):
    texts = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if i == 0 and row and row[0].strip().lower() == "url":
                continue
            url = row[0].strip() if row else ""
            segments = [s for s in urlparse(url).path.split("/") if s]
            tail = unquote(segments[-1]) if segments else ""
            tail = re.sub(r"\\.(html?|shtml|php)$", "", tail, flags=re.I)
            words = [w for w in re.split(r"[-_]+", tail) if w and not re.search(r"\\d", w)]
            texts.append(" ".join(words).lower())
    return texts, []
'''

def export(path, destination):
    a=joblib.load(path);vec=a['vectorizer'];m=a['classifier']
    tfidf=hasattr(vec,'idf_')
    names=['analyzer','ngram_range','min_df','max_df','binary','lowercase','token_pattern','strip_accents']
    if tfidf:names+=['norm','use_idf','smooth_idf','sublinear_tf']
    params=vec.get_params()
    config={k:params[k] for k in names}
    metadata=json.dumps({'tfidf':tfidf,'config':config,
        'vocabulary':{k:int(v) for k,v in vec.vocabulary_.items()}},ensure_ascii=False).encode()
    n=len(vec.vocabulary_)
    state={'metadata':torch.tensor(list(metadata),dtype=torch.uint8),
        'coef':torch.tensor(m.coef_.ravel(),dtype=torch.float32),
        'intercept':torch.tensor(m.intercept_,dtype=torch.float32),
        'idf':torch.tensor(vec.idf_ if tfidf else np.ones(n),dtype=torch.float32),
        'ratio':torch.tensor(a['ratio'] if a['ratio'] is not None else np.ones(n),dtype=torch.float32)}
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    (destination/'model.py').write_text(f'META_SIZE = {len(metadata)}\nN_FEATURES = {n}\n'+TEMPLATE)
    (destination/'preprocess.py').write_text(PREPROCESS)
    torch.save(state,destination/'model.pt')
    (destination/'provenance.json').write_text(json.dumps({'artifact':str(path),'model':a['record']},indent=2))
    print('EXPORTED',destination,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('artifact');p.add_argument('destination');a=p.parse_args()
    export(a.artifact,a.destination)
