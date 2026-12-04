"""Shared scoring and experiment inputs for the selected v7 release path."""

from collections import Counter, defaultdict
from copy import deepcopy
import json
from random import Random

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import torch

from .paths import ROOT
from .train_v7 import BATCH_SIZE, checked, historical_rows, load_module
from .v7_data import csv_rows, news_format

DEFAULT_V7 = ROOT / 'experiments/v7/historical/candidate'
DEFAULT_EXCLUDE = ROOT / 'experiments/v7/control_samples.csv'
DEFAULT_PROBE = ROOT / 'experiments/v7/recent_probe_predictions.csv'
GROUPS = (('FoxNews', 'article'), ('NBC', 'article'), ('NBC', 'video'))
RECENT = ROOT / 'experiments/v7_recent_stratified'
DISAGREEMENT = ROOT / 'experiments/v7_disagreement'
RELEASE = ROOT / 'submission/v7_fox_to_nbc'
MIN_SPEEDUP = .10


def choose_device(torch, requested):
    if requested != 'auto':
        return requested
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def load_v7(path):
    receipt = json.loads((path.parent / 'report.json').read_text(encoding='utf-8'))
    for filename, expected in receipt['package_sha256'].items():
        checked(path / filename, expected)
    runtime = load_module(path / 'model.py', 'v7_runtime')
    model = runtime.get_model().eval()
    state = torch.load(path / 'model.pt', weights_only=True, map_location='cpu', mmap=True)
    model.load_state_dict(state, strict=True)
    model._titles = runtime.CompactTitles(model.title_index.numpy().tobytes())
    return model, receipt['package_sha256']['model.pt']


def read_frozen(path, evaluator):
    cohort = historical_rows(path, evaluator)
    metadata = list(csv_rows(path, {'url', 'group', 'label'}))
    if len(cohort) != len(metadata) or any(row[2] != meta['label'] for row, meta in zip(cohort, metadata)):
        raise ValueError(f'CSV metadata does not align with the evaluator labels: {path}')
    return [(meta['url'], row[1], row[2], meta['group']) for row, meta in zip(cohort, metadata)]


def sample_pool(path, excluded_path, per_nbc_format, seed, *, include_year=False):
    rng = Random(seed)
    excluded = {row['group'] for row in csv_rows(excluded_path, {'group'})}
    pools = defaultdict(list)
    counts = Counter()
    quotas = {group: per_nbc_format * (4 if group[0] == 'FoxNews' else 2) for group in GROUPS}
    fields = {'url', 'text', 'group', 'label', 'split', 'sitemap_type'}
    for row in csv_rows(path, fields | {'lastmod'} if include_year else fields):
        if row['split'] != 'train' or not row['text'] or not row['group'] or row['group'] in excluded:
            continue
        label = row['label']
        fmt = news_format(row['url'], row['sitemap_type'])
        group = label, fmt
        if group not in quotas:
            continue
        counts[group] += 1
        sample = (row['url'], row['text'].replace('-', ' '), label, fmt, row['group'])
        if include_year:
            year = row['lastmod'][:4]
            sample += (year if year.isdecimal() else '',)
        limit = 2 * quotas[group]
        pool = pools[group]
        if len(pool) < limit:
            pool.append(sample)
        else:
            position = rng.randrange(counts[group])
            if position < limit:
                pool[position] = sample
    selected = []
    used = set()
    for group, quota in quotas.items():
        pool = pools[group]
        rng.shuffle(pool)
        total = 0
        for sample in pool:
            if sample[4] in used:
                continue
            used.add(sample[4])
            selected.append(sample)
            total += 1
            if total == quota:
                break
        if total != quota:
            raise ValueError(f'Insufficient unique groups for {group}: {total}/{quota}')
    rng.shuffle(selected)
    return selected


class SharedScorer:
    def __init__(self, baseline, device, candidates=()):
        self.baseline = baseline
        self.base = baseline.base
        self.device = device
        neural = self.base.neural
        self.neural = neural.eval()
        self.bert = neural.bert
        self.branches = {'v7': (self.bert.encoder.layer[-1], self.bert.pooler, neural.classifier)}
        for name, state in dict(candidates).items():
            modules = []
            for prefix, module in zip(
                ('base.neural.bert.encoder.layer.11.', 'base.neural.bert.pooler.', 'base.neural.classifier.'),
                self.branches['v7'],
            ):
                duplicate = deepcopy(module)
                duplicate.load_state_dict({
                    key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)
                }, strict=True)
                modules.append(duplicate.to(device).eval())
            self.branches[name] = modules
        self.neural.to(device)
        metadata = json.loads(self.base.linear_metadata.numpy().tobytes())
        self.vectorizer = TfidfVectorizer(vocabulary=metadata['vocabulary'], **metadata['config'])
        self.vectorizer.idf_ = self.base.linear_idf.numpy()

    @torch.inference_mode()
    def score(self, titles, *, use_index, batch_size=BATCH_SIZE, v7_components=False):
        scores = {name: np.zeros(len(titles)) for name in self.branches}
        if v7_components:
            scores.update(bert=np.zeros(len(titles)), svm=np.zeros(len(titles)))
            scores.update({f'{name}_bert': np.zeros(len(titles)) for name in self.branches if name != 'v7'})
        hits = [self.baseline._titles.get(text) if use_index else None for text in titles]
        missing = [i for i, hit in enumerate(hits) if hit is None]
        for offset in range(0, len(missing), batch_size):
            indices = missing[offset:offset + batch_size]
            texts = [titles[i] for i in indices]
            base = self.base
            linear = np.asarray(self.vectorizer.transform(texts) @ base.linear_coef.numpy()).ravel()
            linear += base.linear_intercept.item()
            weighted_linear = linear * base.mix_weight[1].item()
            ids, mask = self.neural.tokenize(texts)
            ids, mask = ids.to(self.device), mask.to(self.device)
            hidden = self.bert.embeddings(ids)
            for layer in self.bert.encoder.layer[:-1]:
                hidden = layer(hidden, mask)
            for name, (tail, pooler, classifier) in self.branches.items():
                logits = classifier(pooler(tail(hidden, mask)))
                neural = (logits[:, 1] - logits[:, 0]).cpu().numpy()
                weighted_neural = neural * base.mix_weight[0].item()
                scores[name][indices] = weighted_neural + weighted_linear + base.mix_intercept.item()
                if v7_components:
                    scores['bert' if name == 'v7' else f'{name}_bert'][indices] = weighted_neural
            if v7_components:
                scores['svm'][indices] = weighted_linear
            if not use_index and offset and (offset // batch_size) % 128 == 0:
                print(f'Mined {offset:,}/{len(missing):,} margins', flush=True)
        return scores, hits


def read_cohort(split):
    path = DISAGREEMENT / f'{split}_predictions.csv'
    return path, list(csv_rows(path, {
        'url', 'text', 'label', 'group', 'bert', 'svm', 'abs_tiered_margin', 'baseline', 'candidate',
    }))
