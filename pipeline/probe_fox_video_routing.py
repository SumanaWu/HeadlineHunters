"""Evaluate high-confidence video routing from frozen, aligned model predictions."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
from random import Random

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

from train_v7 import ROOT, compare, save_json
from v7_data import PUBLISHERS, csv_rows, signatures
from verify_release import digest

VIDEO_RUN = ROOT / 'experiments/v7_fox_video'
ARTICLES = ROOT / 'experiments/v7_article_svm/matched_examples.csv'
OUTPUT = ROOT / 'experiments/v7_fox_video_routing'
BRANCHES = ('both_video_25', 'both_video_50', 'both_video_100')
COHORTS = ('video_calibration', 'video_heldout', 'post_snapshot_videos', 'audit', 'recent_articles')


def fit_format(video_run, articles_path, reserved):
    rows = list(csv_rows(video_run / 'title_samples.csv', {'split', 'label', 'text', 'date_or_group'}))
    video = [row for row in rows if row['split'] == 'both_video' and row['date_or_group'][4:5] == '-']
    articles = list(csv_rows(articles_path, {'split', 'label', 'text'}))
    known = {key for row in video for key in signatures(row['text'])}
    blocked = known | reserved
    train, y = [], []
    rng = Random(212)
    for label in PUBLISHERS:
        clips = [row['text'] for row in video if row['label'] == label]
        text = [row['text'] for row in articles if row['label'] == label and row['split'] == 'train'
                and not blocked.intersection(signatures(row['text']))]
        rng.shuffle(text)
        size = min(len(clips), len(text))
        train.extend(clips[:size] + text[:size])
        y.extend([1] * size + [0] * size)
    classifier = make_pipeline(FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_features=75000)),
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True,
                                min_df=3, max_features=100000)),
    ]), LinearSVC(C=.5, random_state=212))
    classifier.fit(train, y)
    all_train = {key for title in train for key in signatures(title)}
    ordinary = [row for row in articles if row['split'] == 'matched_holdout'
                and not all_train.intersection(signatures(row['text']))]
    return classifier, len(train), ordinary


def gate_floor(style, labels, error_rate):
    return max(float(np.quantile(style[labels == label], 1 - error_rate, method='higher'))
               for label in PUBLISHERS)


def make_predictions(rows, style, policy):
    original = np.array([row['tiered'] for row in rows], dtype=object)
    if policy is None:
        return original, np.zeros(len(rows), dtype=bool)
    routed = (style[policy['gate']] > policy['threshold']) & np.array([not row['index_hit'] for row in rows])
    branch = np.array([row[policy['branch']] for row in rows], dtype=object)
    return np.where(routed, branch, original), routed


def choose(rows, style, floors, fit):
    label = np.array([row['label'] for row in rows], dtype=object)
    base, _ = make_predictions(rows, style, None)
    fox = label == 'FoxNews'
    base_fox = np.count_nonzero(fit & fox & (base == label))
    base_nbc = np.count_nonzero(fit & ~fox & (base == label))
    best, best_score = None, (base_fox + base_nbc, 0)
    exploratory, exploratory_score = None, (base_fox + base_nbc, 0)
    tested = 0
    for gate, minimum in floors.items():
        values = style[gate][fit & (style[gate] > minimum)]
        thresholds = [minimum]
        if values.size:
            thresholds += np.quantile(values, [.25, .5, .75, .9], method='higher').tolist()
        for threshold in sorted(set(thresholds)):
            for branch in BRANCHES:
                policy = {'gate': gate, 'threshold': float(threshold), 'branch': branch}
                prediction, _ = make_predictions(rows, style, policy)
                correct = fit & (prediction == label)
                score = np.count_nonzero(correct), -np.count_nonzero(fit & (prediction != base))
                fox_correct = np.count_nonzero(correct & fox)
                nbc_correct = np.count_nonzero(correct & ~fox)
                tested += 1
                if fox_correct > base_fox and score > exploratory_score:
                    exploratory, exploratory_score = policy, score
                if fox_correct > base_fox and nbc_correct >= base_nbc and score > best_score:
                    best, best_score = policy, score
    return best, exploratory, tested


def report_slice(rows, style, policies, path):
    prediction = {name: make_predictions(rows, style, policy) for name, policy in policies.items()}
    original = prediction['tiered'][0]
    cohort = [(row['url'], row['text'], row['label'], row['group_or_date']) for row in rows]
    results = {}
    for name, (labels, routed) in prediction.items():
        result = compare(cohort, labels.tolist(), original.tolist(), None)
        result.pop('inference_seconds')
        result['routed'] = int(np.count_nonzero(routed))
        results[name] = result
        print(path.stem, name, f'{result["accuracy"]:.2%}', f'Fox {result["recall"]["FoxNews"]:.2%}',
              f'NBC {result["recall"]["NBC"]:.2%}', f'net {result["net_correct"]:+}', flush=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'group_or_date', *prediction))
        writer.writerows((*row, *labels) for row, *labels in zip(cohort, *(v[0] for v in prediction.values())))
    return results


def run(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    cohort = {}
    hashes = {}
    for name in COHORTS:
        path = args.video_run / f'{name}_predictions.csv'
        if path.is_file():
            cohort[name] = list(csv_rows(path, {'url', 'text', 'label', 'group_or_date',
                                               'index_hit', 'format_score', 'tiered', *BRANCHES}))
            hashes[name] = digest(path)
    reserved = {key for rows in cohort.values() for row in rows for key in signatures(row['text'])}
    classifier, trained, ordinary = fit_format(args.video_run, args.articles, reserved)
    joblib.dump(classifier, args.output / 'format_both_publishers.joblib', compress=3)
    style = {name: {'original_gate': np.array([float(row['format_score']) for row in rows]),
                    'both_publishers_gate': classifier.decision_function([row['text'] for row in rows])}
             for name, rows in cohort.items()}

    # Score the identical ordinary-title proxy with both gates.
    old_gate_path = ROOT / 'experiments/v7_format_tiered/format.joblib'
    old_gate = joblib.load(old_gate_path)
    labels = np.array([row['label'] for row in ordinary])
    texts = [row['text'] for row in ordinary]
    ordinary_scores = {'original_gate': old_gate.decision_function(texts),
                       'both_publishers_gate': classifier.decision_function(texts)}
    floors = {name: gate_floor(values, labels, .01) for name, values in ordinary_scores.items()}
    calibration = cohort['video_calibration']
    if len(calibration) % 2:
        raise ValueError('Video calibration requires pairs')
    fit = np.repeat(np.array([sha256(f'video-route:{row["url"]}'.encode()).digest()[0] < 128
                              for row in calibration[::2]]), 2)
    policy, exploration, tested = choose(calibration, style['video_calibration'], floors, fit)
    print('Locked constrained policy:', policy, 'exploratory without NBC guard:', exploration, flush=True)
    run_policies = {'tiered': None, 'constrained': policy, 'exploratory': exploration}
    report = {'input_hashes': hashes, 'source_article_hash': digest(args.articles),
              'both_publisher_router_training_titles': trained, 'tested_policies': tested,
              'ordinary_threshold_proxy': {name: {'floor': floors[name],
                   'trigger_rates': {label: float(np.mean(values[labels == label] > floors[name]))
                                     for label in PUBLISHERS}}
                   for name, values in ordinary_scores.items()},
              'policy': policy, 'exploratory_policy': exploration}
    for split, mask in [('calibration_fit', fit), ('calibration_holdout', ~fit)]:
        report[split] = report_slice([r for r, keep in zip(calibration, mask) if keep],
                                     {k: v[mask] for k, v in style['video_calibration'].items()},
                                     run_policies, args.output / f'{split}_predictions.csv')
    for name in COHORTS[1:]:
        if name in cohort:
            report[name] = report_slice(cohort[name], style[name], run_policies,
                                        args.output / f'{name}_predictions.csv')
    save_json(args.output / 'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video-run', type=Path, default=VIDEO_RUN)
    parser.add_argument('--articles', type=Path, default=ARTICLES)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
