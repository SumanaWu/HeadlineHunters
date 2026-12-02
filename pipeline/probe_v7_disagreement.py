"""Learn when to flip the frozen tiered gate on BERT/SVM disagreements."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from evaluate_v8 import DEFAULT_V7, load_v7
from finetune_v7_hard import SharedScorer
from probe_v7_format_fusion import first_half
from refine_v7_format import decision
from train_v7 import ROOT, checked, compare, save_json
from train_v8 import choose_device
from v7_data import PUBLISHERS, csv_rows
from verify_release import digest, read_json


TIERED = ROOT / 'experiments/v7_format_tiered'
OUTPUT = ROOT / 'experiments/v7_disagreement'
FEATURES = ('bert', 'svm', 'format', 'abs_bert', 'abs_svm', 'abs_tiered_margin')
THRESHOLDS = (None, .50, .55, .60, .65, .70, .75, .80, .85, .90)


def features(bert, svm, style, intercept, policy):
    first_margin = bert + policy['svm_scale'] * svm + intercept + policy['bias_delta']
    refinement = policy['refinement']
    refined = (style > policy['threshold']) & (style > refinement['threshold'])
    refined &= np.abs(first_margin) < refinement['max_margin']
    final_margin = np.where(
        refined, bert + refinement['svm_scale'] * svm + intercept + refinement['bias_delta'],
        np.where(style > policy['threshold'], first_margin, bert + svm + intercept),
    )
    return np.column_stack((bert, svm, style, np.abs(bert), np.abs(svm), np.abs(final_margin)))


def apply_thresholds(probability, eligible, baseline, thresholds):
    flip = np.zeros(len(baseline), dtype=bool)
    for source, threshold in enumerate(thresholds):
        if threshold is not None:
            flip |= eligible & (baseline == source) & (probability >= threshold)
    return baseline ^ flip


def select_thresholds(probability, eligible, baseline, truth):
    best = (0, 0)
    selected = (None, None)
    # Optimize paired gains jointly because either direction can help one publisher and hurt the other.
    for thresholds in product(THRESHOLDS, repeat=2):
        candidate = apply_thresholds(probability, eligible, baseline, thresholds)
        gain = (candidate == truth).astype(int) - (baseline == truth)
        gains = np.bincount(truth, weights=gain, minlength=2)
        rank = (int(gains.sum()), -int(np.count_nonzero(candidate != baseline)))
        if min(gains) >= 0 and rank > best:
            best, selected = rank, thresholds
    return selected


def score(split, scorer, intercept, policy):
    path = TIERED / f'{split}_predictions.csv'
    source = list(csv_rows(
        path, {'url', 'text', 'label', 'group', 'format_score', 'candidate'},
    ))
    rows = [tuple(row[key] for key in ('url', 'text', 'label', 'group')) for row in source]
    margins, hits = scorer.score([r[1] for r in rows], use_index=True,
                                 batch_size=64, v7_components=True)
    style = np.array([float(row['format_score']) for row in source])
    baseline, _ = decision(margins, hits, style, intercept, policy)
    stored = np.array([row['candidate'] == 'NBC' for row in source])
    if not np.array_equal(baseline, stored):
        raise ValueError(f'{split}: {np.count_nonzero(baseline != stored)} baseline predictions differ')
    bert, svm = margins['bert'], margins['svm']
    eligible = np.array([hit is None for hit in hits]) & ((bert > 0) != (svm > 0))
    truth = np.array([PUBLISHERS.index(row[2]) for row in rows])
    print(f'{split}: verified {len(rows):,} baseline predictions, {eligible.sum():,} disagreements',
          flush=True)
    return rows, features(bert, svm, style, intercept, policy), eligible, baseline, truth, digest(path)


def fit(values, eligible, baseline, truth, fitting):
    estimators = []
    for source in range(2):
        mask = fitting & eligible & (baseline == source)
        estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=500))
        estimator.fit(values[mask], (baseline != truth)[mask])
        estimators.append(estimator)
    return estimators


def predict_probabilities(estimators, values, eligible, baseline):
    probability = np.zeros(len(baseline))
    for source, estimator in enumerate(estimators):
        mask = eligible & (baseline == source)
        if mask.any():
            probability[mask] = estimator.predict_proba(values[mask])[:, 1]
    return probability


def evaluate(path, rows, values, eligible, baseline, truth, probability, thresholds):
    candidate = apply_thresholds(probability, eligible, baseline, thresholds)
    old = [PUBLISHERS[int(value)] for value in baseline]
    new = [PUBLISHERS[int(value)] for value in candidate]
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'group', *FEATURES,
                         'disagreement', 'flip_probability', 'baseline', 'candidate'))
        for row, feature_row, enabled, prob, before, after in zip(
            rows, values, eligible, probability, old, new, strict=True,
        ):
            writer.writerow((*row, *feature_row, int(enabled), prob if enabled else '', before, after))
    result = compare(rows, new, old, None)
    print(f'{path.stem}: {result["accuracy"]:.2%}, net {result["net_correct"]:+d}', flush=True)
    return {
        'eligible': int(eligible.sum()),
        'errors_in_eligible': int(np.count_nonzero(eligible & (baseline != truth))),
        'baseline': compare(rows, old, old, None),
        'candidate': result,
    }


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    reference = read_json(TIERED / 'report.json')
    model, model_hash = load_v7(DEFAULT_V7)
    if model_hash != reference['v7_sha256']:
        raise ValueError('v7 checkpoint differs from the tiered reference')
    device = choose_device(torch, args.device)
    scorer = SharedScorer(model, device)
    intercept = model.base.mix_intercept.item()
    policy = reference['policy']
    rows, values, eligible, baseline, truth, sha = score('calibration_fit', scorer, intercept, policy)
    fitting = np.array([first_half(row[3], 'v7-disagreement-fit') for row in rows])
    tuning = ~fitting
    estimators = fit(values, eligible, baseline, truth, fitting)
    probabilities = predict_probabilities(estimators, values, eligible, baseline)
    thresholds = select_thresholds(probabilities[tuning], eligible[tuning], baseline[tuning], truth[tuning])
    print(f'Frozen thresholds (Fox to NBC and NBC to Fox): {thresholds}', flush=True)
    report = {
        'model_sha256': model_hash, 'device': device, 'features': FEATURES,
        'input_sha256': {'calibration_fit': sha},
        'thresholds': dict(zip(PUBLISHERS, thresholds)),
        'models': {
            name: {'mean': model[0].mean_.tolist(), 'scale': model[0].scale_.tolist(),
                   'coef': model[1].coef_[0].tolist(), 'intercept': model[1].intercept_.item()}
            for name, model in zip(PUBLISHERS, estimators)
        },
        'results': {},
    }
    for split, subset in [('fit', fitting), ('threshold_tuning', tuning)]:
        report['results'][split] = evaluate(
            args.output / f'{split}_predictions.csv', [r for r, use in zip(rows, subset) if use],
            values[subset], eligible[subset], baseline[subset], truth[subset], probabilities[subset], thresholds,
        )
    for split in ('calibration_holdout', 'audit', 'recent'):
        rows, values, eligible, baseline, truth, sha = score(split, scorer, intercept, policy)
        report['input_sha256'][split] = sha
        probability = predict_probabilities(estimators, values, eligible, baseline)
        report['results'][split] = evaluate(
            args.output / f'{split}_predictions.csv', rows, values, eligible, baseline,
            truth, probability, thresholds,
        )
    save_json(args.output / 'report.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
