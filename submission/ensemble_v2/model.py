META_SIZE=5523675
FEATURE_COUNTS=[176981, 99072]
import json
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
