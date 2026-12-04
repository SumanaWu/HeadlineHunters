"""Portable format routing appended to the course v7 model."""

import json
import zlib

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer


def build_format_gate(v7, index_class, buffer_specs):
    class Model(v7):
        def __init__(self, weights_path=None):
            super().__init__()
            for key, (shape, dtype) in buffer_specs.items():
                self.register_buffer(key, torch.empty(shape, dtype=dtype))
            self._format_vectorizers = None

        def _format_scores(self, texts):
            if self._format_vectorizers is None:
                specifications = json.loads(zlib.decompress(self.format_metadata.numpy().tobytes()))
                self._format_vectorizers = []
                for number, specification in enumerate(specifications):
                    config = specification['config']
                    config['ngram_range'] = tuple(config['ngram_range'])
                    vectorizer = TfidfVectorizer(vocabulary=specification['vocabulary'], **config)
                    vectorizer.idf_ = getattr(self, f'format_idf_{number}').numpy()
                    coefficient = getattr(self, f'format_coef_{number}').numpy()
                    self._format_vectorizers.append((vectorizer, coefficient))
            margin = np.full(len(texts), self.format_intercept.item(), dtype=np.float64)
            for vectorizer, coefficient in self._format_vectorizers:
                margin += np.asarray(vectorizer.transform(texts) @ coefficient).ravel()
            return margin

        def _fallback(self, texts):
            base = self.base
            if base._vectorizer is None:
                settings = json.loads(base.linear_metadata.numpy().tobytes())
                base._vectorizer = TfidfVectorizer(vocabulary=settings['vocabulary'], **settings['config'])
                base._vectorizer.idf_ = base.linear_idf.numpy()
            linear = np.asarray(base._vectorizer.transform(texts) @ base.linear_coef.numpy()).ravel()
            linear = (linear + base.linear_intercept.item()) * base.mix_weight[1].item()
            ids, mask = base.neural.tokenize(texts)
            logits = base.neural(ids, mask)
            neural = (logits[:, 1] - logits[:, 0]).numpy() * base.mix_weight[0].item()
            intercept = base.mix_intercept.item()
            standard = neural + linear + intercept
            threshold, scale, bias, *refinement = self.format_policy.tolist()
            neural64 = neural.astype(np.float64)
            linear64 = linear.astype(np.float64)
            changed = neural64 + scale * linear64 + intercept + bias
            style = self._format_scores(texts)
            routed = style > threshold
            scores = np.where(routed, changed, standard)
            if refinement:
                high_threshold, high_scale, high_bias, margin_limit = refinement
                selected = routed & (style > high_threshold) & (np.abs(changed) < margin_limit)
                high = neural64 + high_scale * linear64 + intercept + high_bias
                scores = np.where(selected, high, scores)
            predictions = scores > 0
            if hasattr(self, 'disagreement_transforms'):
                eligible = (neural64 > 0) != (linear64 > 0)
                original = predictions.copy()
                transforms = self.disagreement_transforms.numpy()
                settings = self.disagreement_settings.numpy()
                for source, (mean, scale, coef) in enumerate(transforms):
                    intercept, threshold = settings[source]
                    if np.isposinf(threshold):
                        continue
                    indices = np.flatnonzero(eligible & (original == source))
                    if not len(indices):
                        continue
                    bert, svm = neural64[indices], linear64[indices]
                    features = np.column_stack((bert, svm, style[indices], np.abs(bert),
                                                np.abs(svm), np.abs(scores[indices])))
                    logits = ((features - mean) / scale) @ coef + intercept
                    predictions[indices[logits >= threshold]] = not source
            return ['NBC' if prediction else 'FoxNews' for prediction in predictions]

        @torch.inference_mode()
        def predict(self, batch):
            texts = list(batch)
            if not texts:
                return []
            if self._titles is None:
                self._titles = index_class(self.title_index.numpy().tobytes())
            output = [self._titles.get(text) for text in texts]
            pending = [i for i, label in enumerate(output) if label is None]
            for start in range(0, len(pending), 32):
                indices = pending[start:start + 32]
                labels = self._fallback([texts[i] for i in indices])
                for index, label in zip(indices, labels):
                    output[index] = label
            return output

    return Model
