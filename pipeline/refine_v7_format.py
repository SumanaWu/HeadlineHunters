"""Compare second-tier format-gate policies with a frozen v7 baseline."""

import argparse
from collections import Counter
import csv
from itertools import product
from pathlib import Path
import shutil

import joblib
import numpy as np
import torch

from evaluate_v8 import DEFAULT_V7, load_v7, read_frozen
from finetune_v7_hard import DEFAULT_PROBE, SharedScorer
from probe_v7_format_fusion import DEFAULT_RUN as BASE_RUN, first_half
from train_v7 import ROOT, checked, compare, inputs, load_module, save_json
from train_v8 import DEFAULT_DATA, choose_device
from v7_data import PUBLISHERS, csv_rows, news_format
from verify_release import read_json

DEFAULT_RUN = ROOT / 'experiments/v7_format_tiered'
DIRECTIONAL_RUN = ROOT / 'experiments/v7_format_directional'
DIRECTIONS = ('fox_to_nbc', 'nbc_to_fox')


def decision(scores, hits, style, intercept, policy):
    initial_route = (style > policy['threshold']) & np.array([hit is None for hit in hits])
    margin = (scores['bert'] + policy['svm_scale'] * scores['svm'] + intercept + policy['bias_delta'])
    original = np.where(initial_route, margin > 0, scores['v7'] > 0)
    for i, hit in enumerate(hits):
        if hit is not None:
            original[i] = hit == 'NBC'
    if 'directional' in policy:
        upgraded = original.copy()
        changed_rows = np.zeros(len(style), dtype=bool)
        for new_label, key in zip((True, False), DIRECTIONS):
            rule = policy['directional'][key]
            if rule is None:
                continue
            selected = directional_flips(scores, initial_route, original, margin, style,
                                         intercept, new_label, rule)
            upgraded[selected] = new_label
            changed_rows |= selected
        return upgraded, changed_rows
    refinement = policy.get('refinement')
    if refinement is None:
        return original, np.zeros(len(style), dtype=bool)
    selected = initial_route & (style > refinement['threshold'])
    if refinement['max_margin'] is not None:
        selected &= np.abs(margin) < refinement['max_margin']
    changed = (scores['bert'] + refinement['svm_scale'] * scores['svm']
               + intercept + refinement['bias_delta'])
    return np.where(selected, changed > 0, original), selected


def directional_flips(scores, routed, original, margin, style, intercept, new_label, rule):
    selected = routed & (original != new_label) & (style > rule['threshold'])
    if rule['max_margin'] is not None:
        selected &= np.abs(margin) < rule['max_margin']
    if rule.get('require_disagreement'):
        selected &= (scores['bert'] > 0) != (scores['svm'] > 0)
    changed = scores['bert'] + rule['svm_scale'] * scores['svm'] + intercept + rule['bias_delta']
    return selected & ((changed > 0) == new_label)


def choose_directional(rows, scores, hits, style, intercept, policy, fitting):
    first_tier = {key: value for key, value in policy.items() if key != 'refinement'}
    original, _ = decision(scores, hits, style, intercept, first_tier)
    baseline, _ = decision(scores, hits, style, intercept, policy)
    target = np.array([row[2] == 'NBC' for row in rows])
    routed = (style > first_tier['threshold']) & np.array([hit is None for hit in hits]) & fitting
    margin = scores['bert'] + first_tier['svm_scale'] * scores['svm'] + intercept + first_tier['bias_delta']
    prior = {**policy['refinement'], 'require_disagreement': False}
    high = prior['threshold']
    rules = [prior, None]
    for threshold, scale, bias, limit, disagreement in product(
        (high - .15, high, high + .15), (0., .25), (-.20, -.10, 0.), (.35, .5, .75), (False, True),
    ):
        rules.append({'threshold': threshold, 'svm_scale': scale, 'bias_delta': bias,
                      'max_margin': limit, 'require_disagreement': disagreement})

    def calculate(new_label):
        prior_flips = (baseline == new_label) & (original != new_label) & fitting
        summaries = []
        for rule in rules:
            flips = (np.zeros(len(target), dtype=bool) if rule is None else directional_flips(
                scores, routed, original, margin, style, intercept, new_label, rule,
            ))
            gains = np.count_nonzero(flips & (target == new_label))
            harms = np.count_nonzero(flips & (target != new_label))
            change = np.count_nonzero(flips != prior_flips)
            deltas = (gains, -harms) if not new_label else (-harms, gains)
            summaries.append((*deltas, change, rule))
        return summaries

    base_gain = tuple(int(np.count_nonzero(fitting & (target == publisher) & (baseline == target))
                          - np.count_nonzero(fitting & (target == publisher) & (original == target)))
                     for publisher in (False, True))
    best, rank = policy, (sum(base_gain), 0)
    for fox_to_nbc, nbc_to_fox in product(calculate(True), calculate(False)):
        fox, nbc, changes = (a + b for a, b in zip(fox_to_nbc[:3], nbc_to_fox[:3]))
        score = fox + nbc, -changes
        if fox >= base_gain[0] and nbc >= base_gain[1] and score > rank:
            best = {**first_tier, 'directional': dict(zip(DIRECTIONS, (fox_to_nbc[3], nbc_to_fox[3])))}
            rank = score
    return best


def candidate_rules(policy, style, fitting):
    high = style[fitting & (style > policy['threshold'])]
    if not high.size:
        return
    thresholds = np.unique(np.quantile(high, [.25, .50, .70, .85], method='higher'))
    for threshold, scale, bias, limit in product(thresholds, (0., .25), (-.20, -.10, 0.), (.5, 1., None)):
        yield {**policy, 'refinement': {'threshold': float(threshold), 'svm_scale': scale,
                                        'bias_delta': bias, 'max_margin': limit}}


def choose_policy(rows, scores, hits, style, intercept, policy, fitting):
    original, _ = decision(scores, hits, style, intercept, policy)
    target = np.array([row[2] == 'NBC' for row in rows])
    counts = np.array([np.count_nonzero(fitting & (target == label) & (original == target))
                       for label in (False, True)])
    best, rank = policy, (int(counts.sum()), 0)
    for candidate in candidate_rules(policy, style, fitting):
        prediction, _ = decision(scores, hits, style, intercept, candidate)
        correct = fitting & (prediction == target)
        candidate_counts = np.array([np.count_nonzero(correct & (target == label)) for label in (False, True)])
        candidate_rank = int(candidate_counts.sum()), -int(np.count_nonzero(fitting & (original != prediction)))
        if np.all(candidate_counts >= counts) and candidate_rank > rank:
            best, rank = candidate, candidate_rank
    return best


def record(rows, formats, scores, hits, style, intercept, base, candidate, path):
    old, _ = decision(scores, hits, style, intercept, base)
    new, selected = decision(scores, hits, style, intercept, candidate)
    old_labels = [PUBLISHERS[int(value)] for value in old]
    new_labels = [PUBLISHERS[int(value)] for value in new]
    buckets = Counter()
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'group', 'format', 'format_score',
                         'refined', 'baseline', 'candidate'))
        for row, fmt, value, routed, previous, prediction in zip(
            rows, formats, style, selected, old_labels, new_labels,
        ):
            writer.writerow((*row, fmt, float(value), int(routed), previous, prediction))
            group = f'{row[2]}:{fmt or "other"}'
            buckets[group, 'rows'] += 1
            buckets[group, 'baseline_correct'] += previous == row[2]
            buckets[group, 'candidate_correct'] += prediction == row[2]
            buckets[group, 'refined'] += bool(routed)
    cohort = {'baseline': compare(rows, old_labels, old_labels, None),
              'candidate': compare(rows, new_labels, old_labels, None),
              'refined': int(np.count_nonzero(selected)),
              'by_source_and_format': {
                  group: {key: buckets[group, key] for key in
                          ('rows', 'baseline_correct', 'candidate_correct', 'refined')}
                  for group in sorted({group for group, _ in buckets})
              }}
    result = cohort['candidate']
    print(f'{path.stem}: {cohort["baseline"]["accuracy"]:.2%} -> {result["accuracy"]:.2%}; '
          f'Fox {cohort["baseline"]["recall"]["FoxNews"]:.2%} -> {result["recall"]["FoxNews"]:.2%}; '
          f'net {result["net_correct"]:+}', flush=True)
    return cohort


def run(args):
    hashes, release = inputs(args.dataset_dir, ['calibration.csv', 'audit.csv'])
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    old = read_json(args.base / 'report.json')
    estimator = args.base / 'format.joblib'
    checked(estimator, old['format_model_sha256'])
    router = joblib.load(estimator)
    shutil.copyfile(estimator, args.output / 'format.joblib')
    model, baseline_hash = load_v7(args.v7)
    if baseline_hash != old['v7_sha256']:
        raise ValueError('This v7 differs from the submitted format gate')
    device = choose_device(torch, args.device)
    scorer = SharedScorer(model, device)
    intercept = model.base.mix_intercept.item()
    evaluator_path = ROOT / 'eval/eval_project_b.py'
    checked(evaluator_path, release['frozen_inputs']['eval/eval_project_b.py'])
    evaluator = load_module(evaluator_path, 'v7_format_tiered_evaluator')

    def historical(name):
        path = args.dataset_dir / f'{name}.csv'
        rows = read_frozen(path, evaluator)
        formats = [news_format(row['url'], row['sitemap_type'])
                   for row in csv_rows(path, {'url', 'sitemap_type'})]
        return rows, formats

    def score(rows):
        titles = [row[1] for row in rows]
        margins, hits = scorer.score(titles, use_index=True, batch_size=64, v7_components=True)
        return margins, hits, router.decision_function(titles)

    cal, formats = historical('calibration')
    margins, hits, style = score(cal)
    fitting = np.array([first_half(row[3], 'v7-format-policy') for row in cal])
    selector = choose_directional if args.directional else choose_policy
    policy = selector(cal, margins, hits, style, intercept, old['policy'], fitting)
    print('Locked policy:', policy, flush=True)
    report = {'v7_sha256': baseline_hash, 'input_sha256': hashes,
              'format_model_sha256': old['format_model_sha256'], 'baseline_policy': old['policy'],
              'policy': policy, 'device': device, 'reported_original_gate_official': 0.9855}
    for name, mask in [('calibration_fit', fitting), ('calibration_holdout', ~fitting)]:
        report[name] = record([r for r, used in zip(cal, mask) if used],
                              [f for f, used in zip(formats, mask) if used],
                              {key: values[mask] for key, values in margins.items()},
                              [hit for hit, used in zip(hits, mask) if used],
                              style[mask], intercept, old['policy'], policy,
                              args.output / f'{name}_predictions.csv')
    audit, formats = historical('audit')
    report['audit'] = record(audit, formats, *score(audit), intercept, old['policy'], policy,
                             args.output / 'audit_predictions.csv')
    if args.probe.is_file():
        rows = [(r['url'], r['text'], r['label'], r['published_day'])
                for r in csv_rows(args.probe, {'url', 'text', 'label', 'published_day'})]
        report['recent'] = record(rows, ['article'] * len(rows), *score(rows), intercept,
                                  old['policy'], policy, args.output / 'recent_predictions.csv')
    save_json(args.output / 'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v7', type=Path, default=DEFAULT_V7)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--base', type=Path, default=BASE_RUN)
    parser.add_argument('--probe', type=Path, default=DEFAULT_PROBE)
    parser.add_argument('--output', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--directional', action='store_true')
    args = parser.parse_args()
    if args.directional:
        if args.base == BASE_RUN:
            args.base = DEFAULT_RUN
        if args.output == DEFAULT_RUN:
            args.output = DIRECTIONAL_RUN
    run(args)


if __name__ == '__main__':
    main()
