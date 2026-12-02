"""Compare targeted NBC video sampling with matched random video sampling."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from random import Random
import re
from types import SimpleNamespace

import torch

from finetune_v7_hard import DEFAULT_EXCLUDE, SharedScorer, sample_pool
from probe_v7_function_words import DISAGREEMENT, RELEASE, SPLITS, read_cohort
from probe_v7_tail_ensemble import OUTPUT as ENSEMBLE, evaluate
from train_v7 import BATCH_SIZE, ROOT, checked, inputs, load_module, load_tail, save_json, train_arm
from train_v8 import DEFAULT_DATA, choose_device
from v7_data import csv_rows, news_format
from verify_release import digest, read_json


OUTPUT = ROOT / 'experiments/v7_targeted_data'
ARMS = ('random', 'targeted')
MIXES = {'single_direction': (1., 0., 0.), 'random': (0., 1., 0.), 'targeted': (0., 0., 1.)}
SEED = 307
REPLACEMENTS = 256
LENGTH_BANDS = ((1, 6), (7, 9), (10, 12), (13, 15), (16, None))
TOPICS = {
    'politics': r'election|senate|president|congress|trump|biden|democrat\w*|republican\w*',
    'health': r'health|covid|virus|vaccine|cancer|medical|hospital',
    'crime': r'police|murder|shooting|arrest\w*|court|trial|crime',
    'world': r'ukraine|russia|israel|gaza|china|iran|afghanistan|war',
    'business': r'economy|business|inflation|market|stocks|jobs|trade',
    'weather': r'weather|storm|hurricane|tornado|flood\w*|snow',
    'sports': r'nfl|nba|olympic\w*|football|baseball|basketball|soccer',
}
TOPIC_RULES = [(name, re.compile(r'\b(?:' + words + r')\b')) for name, words in TOPICS.items()]


def title_band(text):
    n = len(text.split())
    return next((i for i, (_, upper) in enumerate(LENGTH_BANDS) if upper is None or n <= upper))


def topic_and_era(row):
    topic = next((name for name, pattern in TOPIC_RULES if pattern.search(row[1])), 'other')
    year = row[5]
    era = str((int(year) // 5) * 5) if year else 'unknown'
    return topic, era


def diagnose(dataset, rows):
    metadata = {r['url']: r['sitemap_type']
                for r in csv_rows(dataset / 'calibration.csv', {'url', 'sitemap_type'})}
    counts = Counter()
    errors = Counter()
    for row in rows:
        if row['label'] != 'NBC' or row['index_hit']:
            continue
        kind = news_format(row['url'], metadata[row['url']]) or 'other'
        key = kind, title_band(row['text'])
        counts[key] += 1
        errors[key] += all(row[name] == 'FoxNews' for name in ('single_direction', 'tail_a', 'tail_b'))
    # Take the two highest recurring error rates among slices with adequate support.
    ranked = sorted((key for key in counts if counts[key] >= 100 and errors[key] >= 25),
                    key=lambda key: (-errors[key] / counts[key], key))
    if len(ranked) < 2 or any(kind != 'video' for kind, _ in ranked[:2]):
        raise ValueError('The recurring errors do not support the planned video sampling comparison')
    stats = [{'format': kind, 'length_range': list(LENGTH_BANDS[band]), 'rows': counts[kind, band],
              'recurring_errors': errors[kind, band]}
             for kind, band in sorted(counts)]
    return {band for _, band in ranked[:2]}, stats


def select_samples(pool, bands):
    rng = Random(SEED + 1)
    fox = [r for r in pool if r[2:4] == ('FoxNews', 'article')]
    articles = [r for r in pool if r[2:4] == ('NBC', 'article')]
    videos = [r for r in pool if r[2:4] == ('NBC', 'video')]
    rng.shuffle(videos)
    shared_count = 1024 - REPLACEMENTS
    shared = videos[:shared_count]
    midpoint = (len(videos) + shared_count) // 2
    target_pool, control_pool = videos[shared_count:midpoint], videos[midpoint:]
    controls, partners = defaultdict(list), defaultdict(list)
    for row in control_pool:
        controls[topic_and_era(row)].append(row)
    for row in fox:
        partners[(*topic_and_era(row), title_band(row[1]))].append(row)
    matched = []
    for video in target_pool:
        band = title_band(video[1])
        if band not in bands:
            continue
        key = topic_and_era(video)
        fox_key = next(((*key, pos) for pos in (band, band - 1, band + 1)
                        if partners.get((*key, pos))), None)
        if fox_key is not None and controls[key]:
            matched.append((video, controls[key].pop(), partners[fox_key].pop()))
            if len(matched) == REPLACEMENTS:
                break
    if len(matched) != REPLACEMENTS:
        raise ValueError(f'Only {len(matched)} matched replacements')
    targeted, random, matched_fox = map(list, zip(*matched, strict=True))
    paired = {r[4] for r in matched_fox}
    common_fox = matched_fox + [r for r in fox if r[4] not in paired][:2048 - len(matched_fox)]
    shared_rows = common_fox + articles[:1024] + shared
    return {'random': shared_rows + random, 'targeted': shared_rows + targeted}, matched


def run(args):
    device = choose_device(torch, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    hashes, release = inputs(args.dataset_dir, ['train.csv', 'calibration.csv', 'audit.csv'])
    cohorts = {split: read_cohort(split) for split in SPLITS}
    reference = read_json(DISAGREEMENT / 'directions_report.json')['cohorts']
    for split, (path, _) in cohorts.items():
        checked(path, reference[split]['input_sha256'])
    receipt = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    for name, info in receipt['files'].items():
        checked(RELEASE / name, info['sha256'])
    tuning_path = ENSEMBLE / 'threshold_tuning_predictions.csv'
    diagnosis = list(csv_rows(tuning_path, {'url', 'text', 'label', 'index_hit',
                                           'single_direction', 'tail_a', 'tail_b'}))
    bands, stats = diagnose(args.dataset_dir, diagnosis)
    print('Selected recurring NBC video slices:', [LENGTH_BANDS[i] for i in sorted(bands)], flush=True)
    exclusions = args.output / 'excluded_groups.csv'
    prior_sources = [DEFAULT_EXCLUDE, ENSEMBLE / 'tail_a_samples.csv', ENSEMBLE / 'tail_b_samples.csv']
    blocked = {r['group'] for path in prior_sources for r in csv_rows(path, {'group'})}
    blocked.update(r['group'] for _, rows in cohorts.values() for r in rows)
    blocked_titles = {r['text'] for _, rows in cohorts.values() for r in rows}
    with exclusions.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('group',))
        writer.writerows((group,) for group in sorted(blocked))
    pool = sample_pool(args.dataset_dir / 'train.csv', exclusions, 6144, SEED, include_year=True)
    pool = [row for row in pool if row[1] not in blocked_titles]
    samples, matched = select_samples(pool, bands)
    by_arm = {name: Counter(f'{r[2]}:{r[3]}' for r in rows) for name, rows in samples.items()}
    if any(dict(counts) != {'FoxNews:article': 2048, 'NBC:article': 1024, 'NBC:video': 1024}
           for counts in by_arm.values()):
        raise ValueError(f'Unexpected training composition {by_arm}')
    for name, rows in samples.items():
        with (args.output / f'{name}_samples.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(('url', 'text', 'label', 'format', 'group', 'lastmod_year'))
            writer.writerows(rows)
    with (args.output / 'matched_replacements.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('target_url', 'random_url', 'fox_url', 'topic', 'era', 'target_words',
                         'random_words', 'fox_words'))
        for target, control, fox in matched:
            writer.writerow((target[0], control[0], fox[0], *topic_and_era(target),
                             *(len(row[1].split()) for row in (target, control, fox))))

    runtime = load_module(RELEASE / 'model.py', 'targeted_data_runtime')
    model = runtime.Model().eval()
    state = torch.load(RELEASE / 'model.pt', weights_only=True, mmap=True, map_location='cpu')
    model.load_state_dict(state, strict=True)
    model._titles = runtime.CompactTitles(model.title_index.numpy().tobytes())
    options = SimpleNamespace(steps=len(samples['random']) // BATCH_SIZE, seed=SEED, learning_rate=1e-5)
    training = {
        'dataset_hashes': hashes, 'baseline_sha256': receipt['files']['model.pt']['sha256'],
        'diagnosis_input_sha256': digest(tuning_path), 'diagnosis': stats,
        'target_length_bands': [list(LENGTH_BANDS[i]) for i in sorted(bands)],
        'rows_by_arm': by_arm, 'device': device, 'steps': options.steps, 'seed': SEED,
        'learning_rate': options.learning_rate, 'replacements': REPLACEMENTS,
        'sample_sha256': {name: digest(args.output / f'{name}_samples.csv') for name in ARMS},
    }
    manifest = args.output / 'training.json'
    if manifest.exists() and read_json(manifest) != training:
        raise ValueError('Training configuration differs from the existing run')
    save_json(manifest, training)
    keys = release['changed_tensors_vs_team_v5']
    tails = {}
    for name, rows in samples.items():
        path = args.output / f'{name}.pt'
        print(f'Training {name}: {len(rows)} titles, {options.steps} steps', flush=True)
        if not path.exists():
            tail = train_arm(torch, model, state, keys, rows, options, device)
            torch.save(tail, path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
        tails[name] = load_tail(torch, path, state, keys)
    model.base.neural.to('cpu')
    model.load_state_dict(state, strict=True)
    scorer = SharedScorer(model, device, tails.items())
    results = {}
    for split, (_, records) in cohorts.items():
        result = evaluate(split, records, scorer, model, receipt['policy'], args.output,
                          mixes=MIXES, branches=ARMS)
        result['targeted_vs_random'] = result['metrics']['targeted']['correct'] - result['metrics']['random']['correct']
        results[split] = result
    audit_formats = {(r['url'], r['group']): news_format(r['url'], r['sitemap_type'])
                     for r in csv_rows(args.dataset_dir / 'audit.csv', {'url', 'group', 'sitemap_type'})}
    targeted_slice = Counter()
    for row in csv_rows(args.output / 'audit_predictions.csv',
                        {'url', 'text', 'label', 'group', *MIXES}):
        if (row['label'] == 'NBC' and audit_formats[row['url'], row['group']] == 'video'
                and title_band(row['text']) in bands):
            targeted_slice['rows'] += 1
            for name in MIXES:
                targeted_slice[name] += row[name] == row['label']
    save_json(args.output / 'report.json', {'training': training, 'results': results,
                                          'targeted_audit_slice': targeted_slice})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    run(parser.parse_args())
