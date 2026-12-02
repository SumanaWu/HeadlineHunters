"""Measure the effect of adding Fox videos to both-publisher title fine-tuning."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
from pathlib import Path
from random import Random
import re
import unicodedata

import joblib
import numpy as np
import torch

from evaluate_v8 import DEFAULT_V7, load_v7, read_frozen
from finetune_v7_hard import DEFAULT_EXCLUDE, DEFAULT_PROBE, SharedScorer, tail_candidates
from probe_v7_article_svm import sample_pairs
from refine_v7_format import DEFAULT_RUN as TIERED, decision
from train_v7 import ROOT, BATCH_SIZE, checked, compare, inputs, load_module, save_json, train_arm
from train_v8 import DEFAULT_DATA, choose_device
from v7_data import PUBLISHERS, csv_rows, signatures
from verify_release import digest, read_json

DEFAULT_RUN = ROOT / 'experiments/v7_fox_video'
DEFAULT_VIDEOS = ROOT / 'data/v7_videos/public_video_titles.csv'
ARMS = ('no_fox_video', 'both_video')
PUBLISHER_NAMES = re.compile(r'\b(?:fox\s+news|nbc(?:\s+news)?|msnbc|fox\s+business)\b')


def normalize_title(text):
    # Run both publisher metadata sources through the same headline-only normalization.
    text = unicodedata.normalize('NFKC', text).lower()
    words = re.findall(r'[^\W_]+', text)
    return ' '.join(word for word in words if not any(char.isdigit() for char in word))


def partition(day):
    if day < date(2026, 10, 1):
        return 'video_train'
    if day < date(2026, 11, 16):
        return 'video_calibration'
    return 'video_heldout'


def video_pairs(path, seed):
    rng = Random(seed)
    buckets = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    distinct = set()
    for row in csv_rows(path, {'label', 'url', 'title', 'published_at', 'duration_seconds'}):
        label = row['label']
        try:
            day = date.fromisoformat(row['published_at'][:10])
            seconds = int(row['duration_seconds'])
        except ValueError:
            continue
        title = normalize_title(row['title'])
        if (label not in PUBLISHERS or not date(2025, 1, 1) <= day <= date(2026, 12, 1)
                or not 25 <= seconds <= 900 or len(title.split()) < 4
                or PUBLISHER_NAMES.search(title) or title in distinct):
            continue
        distinct.add(title)
        split = partition(day)
        # Match publication calendar week and headline length. Labels need equal quotas per cell.
        year, week, _ = day.isocalendar()
        key = split, year, week, min(len(title.split()) // 4, 6)
        buckets[key][label].append((row['url'], title, label, day.isoformat()))
        counts[split, label] += 1

    reserved = set()
    pairs = defaultdict(list)
    for key in sorted(buckets, key=lambda cell: cell[1:], reverse=True):
        fox, nbc = (buckets[key][label] for label in PUBLISHERS)
        rng.shuffle(fox)
        rng.shuffle(nbc)

        def take(values, extra=()):
            while values:
                row = values.pop()
                keys = set(signatures(row[1]))
                if not keys.intersection(reserved) and not keys.intersection(extra):
                    return row, keys
            return None

        while fox and nbc:
            left = take(fox)
            if left is None:
                break
            right = take(nbc, left[1])
            if right is None:
                break
            pairs[key[0]].append((left[0], right[0]))
            reserved.update(left[1] | right[1])
    for values in pairs.values():
        rng.shuffle(values)
    return pairs, counts


def training_signatures(controls):
    return {signature for rows in controls.values() for row in rows for signature in signatures(row[1])}


def overlaps(pair, known):
    return any(signature in known for row in pair for signature in signatures(row[1]))


def run(args):
    hashes, release = inputs(args.dataset_dir, ['train.csv', 'audit.csv'])
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    pairs, counts = video_pairs(args.videos, args.seed)
    if not all(pairs[split] for split in ('video_train', 'video_calibration', 'video_heldout')):
        raise ValueError(f'Matched video coverage is missing in one of the date splits: {dict(counts)}')
    n = min(args.videos_per_source, len(pairs['video_train']))
    n -= n % 16
    if not 0 < n < args.per_source or args.per_source % 16:
        raise ValueError('Use a positive matched-video quota smaller than the publisher quota')
    matched_articles = sample_pairs(args.dataset_dir / 'train.csv', args.exclude_samples, args.seed, args.per_source)
    fox_a = [pair[0][:4] for pair in matched_articles]
    nbc_a = [pair[1][:4] for pair in matched_articles]
    fox_v, nbc_v = [list(items) for items in zip(*pairs['video_train'][:n])]
    controls = {'no_fox_video': fox_a + nbc_a[:-n] + nbc_v,
                'both_video': fox_a[:-n] + fox_v + nbc_a[:-n] + nbc_v}
    known = training_signatures(controls)
    excluded_pairs = {}
    for split in ('video_calibration', 'video_heldout'):
        kept = [pair for pair in pairs[split] if not overlaps(pair, known)]
        excluded_pairs[split] = len(pairs[split]) - len(kept)
        pairs[split] = kept
    with (args.output / 'title_samples.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('split', 'url', 'text', 'label', 'date_or_group'))
        for name, rows in controls.items():
            writer.writerows((name, *row) for row in rows)
        for name in ('video_calibration', 'video_heldout'):
            writer.writerows((name, *row) for pair in pairs[name] for row in pair)
    print('Matched video pairs:', {name: len(rows) for name, rows in pairs.items()},
          f'training {n} videos per enabled publisher, {args.per_source} titles per publisher', flush=True)

    base = read_json(args.tiered / 'report.json')
    checked(args.tiered / 'format.joblib', base['format_model_sha256'])
    router = joblib.load(args.tiered / 'format.joblib')
    model, baseline_hash = load_v7(args.v7)
    if baseline_hash != base['v7_sha256']:
        raise ValueError('This v7 differs from the tiered baseline')
    weight = torch.load(args.v7 / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    keys = release['changed_tensors_vs_team_v5']
    device = choose_device(torch, args.device)
    args.steps = 2 * args.per_source // BATCH_SIZE
    details = {'dataset_sha256': hashes, 'video_metadata_sha256': digest(args.videos),
               'baseline_sha256': baseline_hash, 'base_gate': base['policy'],
               'device': device, 'steps': args.steps, 'seed': args.seed,
               'learning_rate': args.learning_rate, 'training_titles_per_publisher': args.per_source,
               'training_videos_per_enabled_publisher': n,
               'matched_video_pairs': {name: len(rows) for name, rows in pairs.items()},
               'removed_training_overlap_pairs': excluded_pairs,
               'eligible_video_counts': {f'{split}:{label}': size for (split, label), size in sorted(counts.items())}}
    save_json(args.output / 'training.json', details)

    candidates = {}
    for name in ARMS:
        print('Training', name, flush=True)
        tail = train_arm(torch, model, weight, keys, controls[name], args, device)
        torch.save(tail, args.output / f'{name}_tail.pt')
        choices = tail_candidates(weight, tail)
        candidates.update({f'{name}_{scale[:-1]}': choices[scale] for scale in ('25%', '50%', '100%')})

    model.base.neural.to('cpu')
    model.load_state_dict(weight, strict=True)
    scorer = SharedScorer(model, device, candidates)
    intercept = model.base.mix_intercept.item()
    methods = ('tiered', *candidates)

    def evaluate(name, rows, *, use_index=True):
        titles = [row[1] for row in rows]
        margins, hits = scorer.score(titles, use_index=use_index, batch_size=64, v7_components=True)
        style = router.decision_function(titles)
        outputs, metrics = {}, {}
        for method in methods:
            values = {'v7': margins[method if method != 'tiered' else 'v7'], 'svm': margins['svm'],
                      'bert': margins[f'{method}_bert' if method != 'tiered' else 'bert']}
            pred, _ = decision(values, hits, style, intercept, base['policy'])
            outputs[method] = [PUBLISHERS[int(x)] for x in pred]
            results = compare(rows, outputs[method], outputs['tiered'], None)
            results.pop('inference_seconds')
            metrics[method] = results
            print(name, method, f'{results["accuracy"]:.2%}', f'Fox {results["recall"]["FoxNews"]:.2%}',
                  f'NBC {results["recall"]["NBC"]:.2%}', f'net {results["net_correct"]:+}', flush=True)
        with (args.output / f'{name}_predictions.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(('url', 'text', 'label', 'group_or_date', 'index_hit', 'format_score', *outputs))
            writer.writerows((*row, hit or '', float(value), *labels)
                             for row, hit, value, *labels in zip(rows, hits, style, *outputs.values()))
        return metrics

    report = {'training': details, 'scope': 'Video-title test uses public sitemap metadata, with exact lookup '
                                          'disabled on the video cohorts; official inputs use URL-derived titles.'}
    for split in ('video_calibration', 'video_heldout'):
        report[split] = evaluate(split, [row for pair in pairs[split] for row in pair], use_index=False)
    after_snapshot = [pair for pair in pairs['video_heldout'] if all(row[3] >= '2026-11-27' for row in pair)]
    if after_snapshot:
        report['post_snapshot_videos'] = evaluate('post_snapshot_videos',
                                                  [row for pair in after_snapshot for row in pair], use_index=False)
    evaluator_path = ROOT / 'eval/eval_project_b.py'
    checked(evaluator_path, release['frozen_inputs']['eval/eval_project_b.py'])
    evaluator = load_module(evaluator_path, 'fox_video_evaluator')
    report['audit'] = evaluate('audit', read_frozen(args.dataset_dir / 'audit.csv', evaluator))
    if args.probe.is_file():
        rows = [(row['url'], row['text'], row['label'], row['published_day'])
                for row in csv_rows(args.probe, {'url', 'text', 'label', 'published_day'})]
        report['recent_articles'] = evaluate('recent_articles', rows)
    save_json(args.output / 'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v7', type=Path, default=DEFAULT_V7)
    parser.add_argument('--tiered', type=Path, default=TIERED)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--videos', type=Path, default=DEFAULT_VIDEOS)
    parser.add_argument('--exclude-samples', type=Path, default=DEFAULT_EXCLUDE)
    parser.add_argument('--probe', type=Path, default=DEFAULT_PROBE)
    parser.add_argument('--output', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--seed', type=int, default=146)
    parser.add_argument('--per-source', type=int, default=4096)
    parser.add_argument('--videos-per-source', type=int, default=1536)
    parser.add_argument('--learning-rate', type=float, default=5e-6)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
