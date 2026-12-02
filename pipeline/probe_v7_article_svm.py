"""Test a topic-, year-, and length-matched article SVM behind the v7 format gate."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path
from random import Random
from urllib.parse import urlsplit

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
import torch

from evaluate_v8 import DEFAULT_V7, load_v7, read_frozen
from finetune_v7_hard import DEFAULT_EXCLUDE, DEFAULT_PROBE, SharedScorer
from refine_v7_format import DEFAULT_RUN as TIERED, decision
from train_v7 import ROOT, checked, compare, inputs, load_module, save_json
from train_v8 import DEFAULT_DATA, choose_device
from v7_data import PUBLISHERS, csv_rows, news_format
from verify_release import digest, read_json

DEFAULT_RUN = ROOT / 'experiments/v7_article_svm'
TOPICS = {
    'politics': 'politics', 'white-house': 'politics', 'congress': 'politics',
    'us': 'us', 'us-news': 'us', 'crime-courts': 'us',
    'world': 'world', 'world-news': 'world', 'health': 'health', 'health-news': 'health',
    'business': 'business', 'sports': 'sports', 'entertainment': 'entertainment',
    'pop-culture': 'entertainment', 'science': 'science', 'science-news': 'science',
    'tech': 'technology', 'technology': 'technology', 'weather': 'weather',
}


def sample_pairs(source, exclude, seed, quota):
    rng = Random(seed)
    excluded = {row['group'] for row in csv_rows(exclude, {'group'})}
    groups = defaultdict(list)
    seen = Counter()
    for row in csv_rows(source, {'url', 'label', 'group', 'split', 'sitemap_type', 'lastmod', 'text'}):
        url, label, group = row['url'], row['label'], row['group']
        if (row['split'] != 'train' or label not in PUBLISHERS or not group
                or group in excluded or not row['text'] or news_format(url, row['sitemap_type']) != 'article'):
            continue
        sections = urlsplit(url).path.strip('/').split('/')[:-1]
        topic = next((TOPICS[part] for part in sections if part in TOPICS), 'other')
        text = row['text'].replace('-', ' ')
        year = row['lastmod'][:4] if row['lastmod'][:4].isdigit() else 'unknown'
        band = min(len(text.split()) // 3, 6)
        key = topic, year, band, label
        seen[key] += 1
        items = groups[key]
        item = (url, text, label, group, topic, year, band)
        if len(items) < 384:
            items.append(item)
        else:
            slot = rng.randrange(seen[key])
            if slot < len(items):
                items[slot] = item
    pairs = []
    used = set()
    for key in sorted({key[:3] for key in groups}):
        left, right = (groups[(*key, label)] for label in PUBLISHERS)
        rng.shuffle(left)
        rng.shuffle(right)
        while left and right:
            a, b = left.pop(), right.pop()
            if a[3] != b[3] and a[3] not in used and b[3] not in used:
                pairs.append((a, b))
                used.update((a[3], b[3]))
    rng.shuffle(pairs)
    if len(pairs) < quota:
        raise ValueError(f'Only {len(pairs)} matched pairs available')
    return pairs[:quota]


def choose_policy(base, scores, hits, style, intercept, proposed, labels, max_style):
    old, _ = decision(scores, hits, style, intercept, base)
    target = np.array([label == 'NBC' for label in labels])
    best, rank = None, (np.count_nonzero(old == target), 0)
    fox = np.count_nonzero((old == target) & ~target)
    for confidence, weight, limits, bias in product(
        (max_style, 0.), (.25, .5, 1.), (.5, 1., 1.5), (-.15, 0., .15),
    ):
        policy = {'max_style': confidence, 'new_weight': weight, 'max_margin': limits, 'bias': bias}
        new, _ = apply(base, scores, hits, style, intercept, proposed, policy, old)
        correct = new == target
        objective = np.count_nonzero(correct), -np.count_nonzero(new != old)
        if np.count_nonzero(correct & ~target) >= fox and objective > rank:
            best, rank = policy, objective
    return best


def apply(base, scores, hits, style, intercept, proposed, policy, old):
    if policy is None:
        return old, np.zeros(len(old), dtype=bool)
    misses = np.array([hit is None for hit in hits])
    selected = (misses & (style <= policy['max_style']) & (style <= base['threshold'])
                & (np.abs(scores['v7']) < policy['max_margin']))
    sparse = (1 - policy['new_weight']) * scores['svm'] + policy['new_weight'] * proposed
    values = scores['bert'] + sparse + intercept + policy['bias']
    return np.where(selected, values > 0, old), selected


def run(args):
    hashes, release = inputs(args.dataset_dir, ['train.csv', 'audit.csv'])
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = sample_pairs(args.dataset_dir / 'train.csv', args.exclude_samples, args.seed, args.pairs)
    portions = (pairs[:-4000], pairs[-4000:-2000], pairs[-2000:])
    training, tuning, matched_holdout = [[row for pair in chunk for row in pair] for chunk in portions]
    print('Matched article samples:',
          {'train': len(training), 'tune': len(tuning), 'holdout': len(matched_holdout)}, flush=True)
    with (args.output / 'matched_examples.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('split', 'url', 'text', 'label', 'group', 'topic', 'lastmod_year', 'length_band'))
        for name, rows in zip(('train', 'tune', 'matched_holdout'), (training, tuning, matched_holdout)):
            writer.writerows((name, *row) for row in rows)

    classifier = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                                                max_features=200000, sublinear_tf=True),
                               LinearSVC(C=.75, random_state=args.seed))
    classifier.fit([row[1] for row in training], [int(row[2] == 'NBC') for row in training])
    joblib.dump(classifier, args.output / 'article_svm.joblib', compress=3)
    old = read_json(args.base / 'report.json')
    router_path = args.base / 'format.joblib'
    checked(router_path, old['format_model_sha256'])
    router = joblib.load(router_path)
    model, baseline_hash = load_v7(args.v7)
    if baseline_hash != old['v7_sha256']:
        raise ValueError('Base package differs from the tiered report')
    device = choose_device(torch, args.device)
    scorer = SharedScorer(model, device)
    intercept = model.base.mix_intercept.item()

    def score(rows, use_index=True):
        titles = [row[1] for row in rows]
        margins, hits = scorer.score(titles, use_index=use_index, batch_size=64, v7_components=True)
        return margins, hits, router.decision_function(titles), classifier.decision_function(titles)

    fit_scores, fit_hits, fit_style, fit_svm = score(tuning, use_index=False)
    article_rows = fit_style <= old['policy']['threshold']
    baseline_scale = np.std(fit_scores['svm'][article_rows])
    trained_scale = np.std(fit_svm[article_rows])
    scale = float(baseline_scale / trained_scale)
    policy = choose_policy(old['policy'], fit_scores, fit_hits, fit_style, intercept,
                           fit_svm * scale, [row[2] for row in tuning], old['policy']['threshold'])
    print('Locked article probe policy:', policy, flush=True)

    report = {'policy': policy, 'article_svm_scale': scale, 'dataset_sha256': hashes,
              'base_policy': old['policy'], 'v7_sha256': baseline_hash, 'device': device,
              'matched_eval_scope': 'Training snapshot groups disjoint within this experiment; '
                                    'v7 may have prior exposure. Title index disabled only here.'}

    def record(name, rows, result):
        margins, hits, style, article = result
        baseline, _ = decision(margins, hits, style, intercept, old['policy'])
        candidate, changed = apply(old['policy'], margins, hits, style, intercept, article * scale, policy, baseline)
        previous = [PUBLISHERS[int(x)] for x in baseline]
        predicted = [PUBLISHERS[int(x)] for x in candidate]
        with (args.output / f'{name}_predictions.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(('url', 'text', 'label', 'group', 'routed', 'baseline', 'candidate'))
            writer.writerows((*row[:4], int(routed), a, b)
                             for row, routed, a, b in zip(rows, changed, previous, predicted))
        report[name] = {'baseline': compare([row[:4] for row in rows], previous, previous, None),
                        'candidate': compare([row[:4] for row in rows], predicted, previous, None)}
        original, new = report[name]['baseline'], report[name]['candidate']
        print(name, f'{original["accuracy"]:.2%} -> {new["accuracy"]:.2%}',
              f'Fox {original["recall"]["FoxNews"]:.2%} -> {new["recall"]["FoxNews"]:.2%}', flush=True)

    record('matched_tune', tuning, (fit_scores, fit_hits, fit_style, fit_svm))
    record('matched_holdout', matched_holdout, score(matched_holdout, use_index=False))
    evaluator_path = ROOT / 'eval/eval_project_b.py'
    checked(evaluator_path, release['frozen_inputs']['eval/eval_project_b.py'])
    evaluator = load_module(evaluator_path, 'v7_article_svm_evaluator')
    audit = read_frozen(args.dataset_dir / 'audit.csv', evaluator)
    record('audit', audit, score(audit))
    if args.probe.is_file():
        recent = [(r['url'], r['text'], r['label'], r['published_day'])
                  for r in csv_rows(args.probe, {'url', 'text', 'label', 'published_day'})]
        record('recent', recent, score(recent))
    report['classifier_sha256'] = digest(args.output / 'article_svm.joblib')
    save_json(args.output / 'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v7', type=Path, default=DEFAULT_V7)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--base', type=Path, default=TIERED)
    parser.add_argument('--exclude-samples', type=Path, default=DEFAULT_EXCLUDE)
    parser.add_argument('--probe', type=Path, default=DEFAULT_PROBE)
    parser.add_argument('--output', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--seed', type=int, default=113)
    parser.add_argument('--pairs', type=int, default=11000)
    args = parser.parse_args()
    if args.pairs <= 4000:
        parser.error('--pairs must exceed the 4,000 pairs reserved for tuning and evaluation')
    run(args)


if __name__ == '__main__':
    main()
