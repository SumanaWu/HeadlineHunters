"""Compare frozen BERT classifiers reading one or three encoder layers."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from evaluate_v7_recent_stratified import OUTPUT as RECENT
from finetune_v7_hard import SharedScorer
from probe_v7_function_words import DISAGREEMENT, RELEASE, SPLITS, read_cohort
from probe_v7_tail_ensemble import OUTPUT as ENSEMBLE, predict
from train_v7 import ROOT, checked, compare, load_module, save_json
from train_v8 import choose_device
from v7_data import PUBLISHERS, csv_rows
from verify_release import digest, read_json


OUTPUT = ROOT / 'experiments/v7_multilayer_head'
LAYERS = (4, 8, 12)
HEADS = ('last_layer', 'three_layers')
WEIGHTS = (0., .25, .50, .75, 1.)
REGULARIZATION = .01
BASELINE = 'single_direction'


class FrozenFeatures(SharedScorer):
    @torch.inference_mode()
    def encode(self, titles, *, use_index):
        self.neural.requires_grad_(False)
        base = self.base
        hidden_size = self.neural.classifier.in_features
        hits = [self.baseline._titles.get(t) if use_index else None for t in titles]
        missing = np.array([i for i, hit in enumerate(hits) if hit is None], dtype=int)
        vectors = np.empty((len(missing), hidden_size * len(LAYERS)), dtype=np.float32)
        bert, svm, original = (np.zeros(len(titles)) for _ in range(3))
        intercept = base.mix_intercept.item()
        for start in range(0, len(missing), 64):
            ix = missing[start:start + 64]
            texts = [titles[i] for i in ix]
            ids, mask = self.neural.tokenize(texts)
            mask = mask.to(self.device)
            hidden = self.bert.embeddings(ids.to(self.device))
            layers = []
            for number, layer in enumerate(self.bert.encoder.layer, 1):
                hidden = layer(hidden, mask)
                if number in LAYERS:
                    layers.append(hidden[:, 0])
            vectors[start:start + len(ix)] = torch.cat(layers, dim=1).cpu().numpy()
            logits = self.neural.classifier(self.bert.pooler(hidden))
            neural_margin = ((logits[:, 1] - logits[:, 0]).cpu().numpy()
                             * base.mix_weight[0].item())
            linear = np.asarray(self.vectorizer.transform(texts) @ base.linear_coef.numpy()).ravel()
            linear_margin = (linear + base.linear_intercept.item()) * base.mix_weight[1].item()
            bert[ix] = neural_margin
            svm[ix] = linear_margin
            original[ix] = neural_margin + linear_margin + intercept
        return vectors, missing, bert, svm, original, hits


def head_vectors(vectors, name):
    return vectors if name == 'three_layers' else vectors[:, -(vectors.shape[1] // len(LAYERS)):]


def train_heads(scorer, samples, output):
    all_vectors, _, bert, *_ = scorer.encode([r['text'] for r in samples], use_index=False)
    target = [r['label'] == 'NBC' for r in samples]
    heads = {}
    with threadpool_limits(limits=4):
        for name in HEADS:
            vectors = head_vectors(all_vectors, name)
            classifier = make_pipeline(StandardScaler(), LogisticRegression(
                C=REGULARIZATION, max_iter=500, random_state=42,
            ))
            classifier.fit(vectors, target)
            if classifier[-1].n_iter_[0] >= classifier[-1].max_iter:
                raise ValueError(f'{name} logistic regression did not converge')
            # Match the spread of the original BERT score before mixing the scores.
            margin_scale = float(np.std(bert) / np.std(classifier.decision_function(vectors)))
            heads[name] = (classifier, margin_scale)
            joblib.dump(heads[name], output / f'{name}.joblib')
            print(f'Trained {name} ({vectors.shape[1]} features)', flush=True)
    return heads


def prepare(split, records, scorer, heads, model, policy):
    rows = [tuple(r[k] for k in ('url', 'text', 'label', 'group')) for r in records]
    titles = [r[1] for r in rows]
    vectors, missing, bert, svm, original, hits = scorer.encode(titles, use_index=True)
    style = model._format_scores(titles)
    intercept = model.base.mix_intercept.item()
    transform = model.disagreement_transforms[0].numpy()
    settings = model.disagreement_settings[0].numpy()
    base = predict(bert, svm, style, hits, intercept, policy, transform, settings, standard=original)
    old = [PUBLISHERS[int(value)] for value in base]
    expected = [r['candidate'] if r['baseline'] == 'FoxNews' else 'NBC' for r in records]
    if old != expected:
        raise ValueError(f'{split}: baseline predictions differ from the verified single-direction model')
    scores = {}
    with threadpool_limits(limits=4):
        for name, (classifier, scale) in heads.items():
            margin = np.zeros(len(rows))
            if len(missing):
                margin[missing] = classifier.decision_function(head_vectors(vectors, name)) * scale
            scores[name] = margin
    return rows, old, hits, bert, svm, style, intercept, transform, settings, scores


def fused(cohort, policy, name, weight):
    _, old, hits, bert, svm, style, intercept, transform, settings, scores = cohort
    if not weight:
        return old
    margin = (1 - weight) * bert + weight * scores[name]
    result = predict(margin, svm, style, hits, intercept, policy, transform, settings)
    return [PUBLISHERS[int(value)] for value in result]


def select_weights(cohort, policy):
    rows, old, *_ = cohort
    weights, details = {}, {}
    for name in HEADS:
        candidates = {weight: compare(rows, fused(cohort, policy, name, weight), old, None)
                      for weight in WEIGHTS}
        valid = [weight for weight, result in candidates.items() if min(result['recall_delta'].values()) >= 0]
        weights[name] = max(valid, key=lambda w: (candidates[w]['net_correct'], -w))
        details[name] = candidates
    return weights, details


def evaluate(split, cohort, policy, weights, output):
    rows, old, hits, _, _, _, _, _, _, scores = cohort
    predictions = {BASELINE: old}
    for name in HEADS:
        predictions[f'{name}_head_only'] = [
            hit if hit is not None else PUBLISHERS[int(score > 0)]
            for hit, score in zip(hits, scores[name], strict=True)
        ]
        predictions[f'{name}_replace'] = fused(cohort, policy, name, 1.)
        predictions[f'{name}_selected'] = fused(cohort, policy, name, weights[name])
    with (output / f'{split}_predictions.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'group', 'index_hit', *predictions))
        writer.writerows((*row, hit or '', *results) for row, hit, results in
                         zip(rows, hits, zip(*predictions.values(), strict=True), strict=True))
    metrics = {name: compare(rows, values, old, None) for name, values in predictions.items()}
    print(split, {name: f'{result["accuracy"]:.2%}' for name, result in metrics.items()}, flush=True)
    return metrics


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    for name, info in receipt['files'].items():
        checked(RELEASE / name, info['sha256'])
    cohorts = {name: read_cohort(name) for name in SPLITS}
    reference = read_json(DISAGREEMENT / 'directions_report.json')['cohorts']
    cohort_hashes = {name: checked(path, reference[name]['input_sha256'])
                     for name, (path, _) in cohorts.items()}
    recent = RECENT.with_name(RECENT.name + '_near') / 'predictions.csv'
    recent_rows = list(csv_rows(recent, {'url', 'text', 'label', 'format', 'pair_id', BASELINE}))
    for kind in ('article', 'video'):
        cohorts[f'recent_{kind}'] = (recent, [
            {**r, 'group': r['pair_id'], 'baseline': r[BASELINE], 'candidate': r[BASELINE]}
            for r in recent_rows if r['format'] == kind
        ])
        cohort_hashes[f'recent_{kind}'] = digest(recent)
    paths = [ENSEMBLE / f'tail_{name}_samples.csv' for name in ('a', 'b')]
    samples = [r for path in paths for r in csv_rows(path, {'text', 'label', 'group', 'format'})]
    blocked = {r['text'] for _, records in cohorts.values() for r in records}
    groups = {r['group'] for _, records in cohorts.values() for r in records}
    if any(r['text'] in blocked or r['group'] in groups for r in samples):
        raise ValueError('Head training samples overlap evaluation')

    runtime = load_module(RELEASE / 'model.py', 'multilayer_head_model')
    state = torch.load(RELEASE / 'model.pt', weights_only=True, mmap=True, map_location='cpu')
    model = runtime.Model().eval()
    model.load_state_dict(state, strict=True)
    model._titles = runtime.CompactTitles(model.title_index.numpy().tobytes())
    del state
    device = choose_device(torch, args.device)
    scorer = FrozenFeatures(model, device)
    print(f'Extracting frozen layers from {len(samples):,} training titles on {device}', flush=True)
    heads = train_heads(scorer, samples, args.output)
    policy = receipt['policy']
    tuning = prepare('threshold_tuning', cohorts['threshold_tuning'][1], scorer, heads, model, policy)
    weights, tuning_details = select_weights(tuning, policy)
    print(f'Frozen fusion weights: {weights}', flush=True)
    results = {}
    for name, (_, rows) in cohorts.items():
        cohort = tuning if name == 'threshold_tuning' else prepare(name, rows, scorer, heads, model, policy)
        results[name] = evaluate(name, cohort, policy, weights, args.output)
    save_json(args.output / 'report.json', {
        'baseline_sha256': receipt['files']['model.pt']['sha256'], 'training_sha256': {
            path.name: digest(path) for path in paths
        }, 'cohort_sha256': cohort_hashes, 'training_counts': dict(Counter(
            f'{r["label"]}:{r["format"]}' for r in samples
        )), 'layers': {'last_layer': [LAYERS[-1]], 'three_layers': LAYERS},
        'regularization_c': REGULARIZATION, 'features': 'CLS per encoder layer', 'device': device,
        'selected_weights': weights, 'tuning_candidates': tuning_details,
        'head_margin_scales': {name: scale for name, (_, scale) in heads.items()}, 'results': results,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    run(parser.parse_args())
