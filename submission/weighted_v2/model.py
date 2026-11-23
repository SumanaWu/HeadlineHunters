META_SIZE = 3996113
N_FEATURES = 176981
import json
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
