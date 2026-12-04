"""Test title-only video-style routing for the frozen v7 fusion."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC
import torch

from .research_inputs import DEFAULT_EXCLUDE, DEFAULT_PROBE, DEFAULT_V7, SharedScorer, choose_device, load_v7, read_frozen, sample_pool
from .train_v7 import ROOT, compare, inputs, load_module, save_json
from .paths import DEFAULT_DATA, verified_evaluator
from .v7_data import PUBLISHERS, csv_rows, news_format
from .paths import digest

DEFAULT_RUN = ROOT / 'experiments/v7_format_gate'


def first_half(group, salt):
    return sha256(f'{salt}:{group}'.encode()).digest()[0] < 128


def format_samples(csv_path, excluded_path, seed):
    pool = sample_pool(csv_path, excluded_path, 8192, seed)
    training, validation = [], []
    for row in pool:
        if row[2] != 'NBC':
            continue
        selector = sha256(f'v7-format:{row[4]}'.encode()).digest()[0]
        (validation if selector < 52 else training).append(row)
    return training, validation


def fit_format(csv_path, excluded_path, seed):
    training, validation = format_samples(csv_path, excluded_path, seed)
    features = FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100000, sublinear_tf=True)),
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3,
                                max_features=120000, sublinear_tf=True)),
    ])
    estimator = make_pipeline(features, LinearSVC(C=0.5, random_state=seed))
    estimator.fit([row[1] for row in training], [int(row[3] == 'video') for row in training])
    scores = estimator.decision_function([row[1] for row in validation])
    is_video = np.array([row[3] == 'video' for row in validation])
    thresholds = [float(np.quantile(scores[~is_video], q, method='higher')) for q in (.98, .99, .995)]
    return estimator, thresholds, {
        'training_titles': len(training),
        'validation_articles': int(np.count_nonzero(~is_video)),
        'validation_videos': int(np.count_nonzero(is_video)),
        'thresholds': [{'threshold': threshold,
                        'article_routed': float(np.mean(scores[~is_video] > threshold)),
                        'video_routed': float(np.mean(scores[is_video] > threshold))}
                       for threshold in thresholds],
    }


def apply_policy(scores, misses, style, intercept, policy):
    routed = (style > policy['threshold']) & misses if policy['threshold'] is not None else np.zeros_like(misses)
    proposed = scores['bert'] + policy['svm_scale'] * scores['svm'] + intercept + policy['bias_delta']
    return np.where(routed, proposed > 0, scores['v7'] > 0), routed


def select_policy(rows, scores, hits, style, intercept, thresholds):
    fit = np.array([first_half(row[3], 'v7-format-policy') for row in rows])
    misses = np.array([hit is None for hit in hits])
    target = np.array([row[2] == 'NBC' for row in rows])
    fixed = np.array([hit == 'NBC' for hit in hits])
    original = np.where(misses, scores['v7'] > 0, fixed)
    original_fox = int(np.sum((original == target) & ~target & fit))
    best = {'threshold': None, 'svm_scale': 1., 'bias_delta': 0.}
    rank = int(np.sum((original == target) & fit)), 0
    for threshold in thresholds:
        for scale in (0., .25, .5):
            for bias in (0., -.10):
                candidate = {'threshold': threshold, 'svm_scale': scale, 'bias_delta': bias}
                pred, routed = apply_policy(scores, misses, style, intercept, candidate)
                correct = (np.where(misses, pred, fixed) == target) & fit
                candidate_rank = int(np.count_nonzero(correct)), -int(np.count_nonzero(routed & fit))
                if np.count_nonzero(correct & ~target) >= original_fox and candidate_rank > rank:
                    best, rank = candidate, candidate_rank
    return best, fit


def record(rows, scores, hits, style, intercept, policy, formats, output=None):
    misses = np.array([hit is None for hit in hits])
    predicted, routed = apply_policy(scores, misses, style, intercept, policy)
    v7 = [hit or PUBLISHERS[int(x > 0)] for hit, x in zip(hits, scores['v7'])]
    candidate = [hit or PUBLISHERS[int(x)] for hit, x in zip(hits, predicted)]
    buckets = Counter()
    for row, fmt, v7_label, label, used in zip(rows, formats, v7, candidate, routed):
        group = f'{row[2]}:{fmt or "other"}'
        for field, value in [('rows', 1), ('v7_correct', v7_label == row[2]),
                             ('candidate_correct', label == row[2]), ('routed', bool(used))]:
            buckets[group, field] += value
    grouped = {key: {field: buckets[key, field] for field in ('rows', 'v7_correct', 'candidate_correct', 'routed')}
               for key in sorted({key for key, _ in buckets})}
    if output:
        with output.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(('url', 'text', 'label', 'group', 'format', 'format_score', 'routed', 'v7', 'candidate'))
            writer.writerows((*row, fmt, float(score), int(used), base, new)
                             for row, fmt, score, used, base, new in
                             zip(rows, formats, style, routed, v7, candidate))
    return {'v7': compare(rows, v7, v7, None), 'candidate': compare(rows, candidate, v7, None),
            'routed': int(np.sum(routed)), 'by_source_and_format': grouped}


def run(args):
    hashes, _ = inputs(args.dataset_dir, ['train.csv', 'calibration.csv', 'audit.csv'])
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    evaluator_path = verified_evaluator()
    evaluator = load_module(evaluator_path, 'v7_format_evaluator')
    baseline, baseline_hash = load_v7(args.v7)
    device = choose_device(torch, args.device)
    scorer = SharedScorer(baseline, device)
    intercept = baseline.base.mix_intercept.item()
    print('Training video-style classifier on NBC articles and videos', flush=True)
    classifier, thresholds, format_metrics = fit_format(args.dataset_dir / 'train.csv',
                                                        args.exclude_samples, args.seed)
    joblib.dump(classifier, args.output / 'format.joblib', compress=3)

    def historical(name):
        path = args.dataset_dir / f'{name}.csv'
        rows = read_frozen(path, evaluator)
        formats = [news_format(row['url'], row['sitemap_type'])
                   for row in csv_rows(path, {'url', 'sitemap_type'})]
        return rows, formats

    def score(rows):
        titles = [row[1] for row in rows]
        scores, hits = scorer.score(titles, use_index=True, batch_size=64, v7_components=True)
        style = classifier.decision_function(titles)
        return scores, hits, style

    cal, formats = historical('calibration')
    scores, hits, style = score(cal)
    policy, fitting = select_policy(cal, scores, hits, style, intercept, thresholds)
    print('Locked policy:', policy, flush=True)
    report = {'input_sha256': hashes, 'v7_sha256': baseline_hash, 'device': device,
              'format_model_sha256': digest(args.output / 'format.joblib'),
              'format_validation': format_metrics, 'policy': policy}
    for name, mask in [('calibration_fit', fitting), ('calibration_holdout', ~fitting)]:
        report[name] = record([r for r, used in zip(cal, mask) if used],
                              {key: values[mask] for key, values in scores.items()},
                              [hit for hit, used in zip(hits, mask) if used],
                              style[mask], intercept, policy,
                              [fmt for fmt, used in zip(formats, mask) if used],
                              args.output / f'{name}_predictions.csv')
    audit, formats = historical('audit')
    scores, hits, style = score(audit)
    report['audit'] = record(audit, scores, hits, style, intercept, policy, formats,
                             args.output / 'audit_predictions.csv')
    if args.probe.is_file():
        rows = [(r['url'], r['text'], r['label'], r['published_day'])
                for r in csv_rows(args.probe, {'url', 'text', 'label', 'published_day'})]
        scores, hits, style = score(rows)
        report['recent'] = record(rows, scores, hits, style, intercept, policy, ['article'] * len(rows),
                                  args.output / 'recent_predictions.csv')
    save_json(args.output / 'report.json', report)
    for name in ('calibration_fit', 'calibration_holdout', 'audit', 'recent'):
        if name in report:
            r = report[name]
            print(name, r['routed'], r['v7']['accuracy'], r['candidate']['accuracy'], r['candidate']['recall'],
                  r['by_source_and_format'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v7', type=Path, default=DEFAULT_V7)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--exclude-samples', type=Path, default=DEFAULT_EXCLUDE)
    parser.add_argument('--probe', type=Path, default=DEFAULT_PROBE)
    parser.add_argument('--output', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--seed', type=int, default=79)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
