"""Downweight directly similar training headlines from opposite publishers."""

import argparse
from collections import Counter, defaultdict
import csv
from difflib import SequenceMatcher
from pathlib import Path
from random import Random
from types import SimpleNamespace

import torch

from evaluate_v7_recent_stratified import OUTPUT as RECENT
from finetune_v7_hard import DEFAULT_EXCLUDE, GROUPS, SharedScorer, sample_pool
from probe_v7_function_words import DISAGREEMENT, RELEASE, SPLITS, read_cohort
from probe_v7_tail_ensemble import evaluate
from train_v7 import BATCH_SIZE, ROOT, checked, inputs, load_module, load_tail, save_json, train_arm
from train_v8 import DEFAULT_DATA, choose_device
from v7_data import PUBLISHERS, csv_rows, news_format
from verify_release import digest, read_json


OUTPUT = ROOT / 'experiments/v7_conflicting_titles'
ARMS = ('control', 'downweighted')
METHODS = {'single_direction': (1., 0., 0.), 'control': (0., 1., 0.),
           'downweighted': (0., 0., 1.)}
SEED = 503
CONFLICT_WEIGHT = .25
MAX_CONFLICT_PAIRS = 512


def find_conflicts(path):
    label_bits = {name: 1 << i for i, name in enumerate(PUBLISHERS)}
    masks = {}
    for row in csv_rows(path, {'group', 'label'}):
        group = row['group']
        if group:
            masks[group] = masks.get(group, 0) | label_bits[row['label']]
    mixed = {group for group, mask in masks.items() if mask == 3}
    del masks
    groups = defaultdict(lambda: defaultdict(list))
    for row in csv_rows(path, {'url', 'text', 'label', 'group', 'sitemap_type'}):
        if row['group'] not in mixed:
            continue
        title = ' '.join(row['text'].replace('-', ' ').lower().split())
        if title:
            fmt = news_format(row['url'], row['sitemap_type']) or 'other'
            groups[row['group']][row['label']].append(
                ((row['url'], title, row['label'], fmt, row['group']), set(title.split())),
            )
    pairs = []
    for sources in groups.values():
        for left, left_words in sources[PUBLISHERS[0]]:
            for right, right_words in sources[PUBLISHERS[1]]:
                if left[1] == right[1]:
                    pairs.append((left, right, 'exact', 1., 1.))
                    continue
                if min(len(left_words), len(right_words)) < 5:
                    continue
                jaccard = len(left_words & right_words) / len(left_words | right_words)
                matcher = SequenceMatcher(None, left[1], right[1], autojunk=False)
                ratio = matcher.ratio() if jaccard >= .8 or matcher.quick_ratio() >= .9 else 0.
                if jaccard >= .8 or ratio >= .9:
                    pairs.append((left, right, 'near', jaccard, ratio))
    return mixed, pairs


def select_pairs(pairs, blocked, titles):
    rng = Random(SEED)
    # Keep one directly matched opposite-label pair per frozen title group.
    shuffled = pairs.copy()
    rng.shuffle(shuffled)
    selected = {}
    for left, right, kind, jaccard, ratio in shuffled:
        if (left[4] in blocked or left[3] != 'article' or right[3] not in ('article', 'video')
                or left[1] in titles or right[1] in titles):
            continue
        priority = (kind == 'exact', max(jaccard, ratio))
        if left[4] not in selected or priority > selected[left[4]][0]:
            selected[left[4]] = (priority, left, right)
    picks = list(selected.values())
    rng.shuffle(picks)
    return [row for _, left, right in picks[:MAX_CONFLICT_PAIRS] for row in (left, right)]


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    dataset_hashes, release = inputs(args.dataset_dir, ['train.csv'])
    cohorts = {split: read_cohort(split) for split in SPLITS}
    reference = read_json(DISAGREEMENT / 'directions_report.json')['cohorts']
    for name, (path, _) in cohorts.items():
        checked(path, reference[name]['input_sha256'])
    recent = RECENT.with_name(RECENT.name + '_near') / 'predictions.csv'
    recent_rows = list(csv_rows(recent, {'url', 'text', 'label', 'pair_id', 'format', 'single_direction'}))
    for kind in ('article', 'video'):
        records = [{**r, 'group': r['pair_id'], 'baseline': r['single_direction'],
                    'candidate': r['single_direction']} for r in recent_rows if r['format'] == kind]
        cohorts[f'recent_{kind}'] = (recent, records)
    receipt = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    for name, item in receipt['files'].items():
        checked(RELEASE / name, item['sha256'])
    blocked = {r['group'] for r in csv_rows(DEFAULT_EXCLUDE, {'group'})}
    blocked.update(r['group'] for _, records in cohorts.values() for r in records)
    blocked_titles = {r['text'] for _, records in cohorts.values() for r in records}

    path = args.dataset_dir / 'train.csv'
    mixed, pairs = find_conflicts(path)
    kinds = Counter(kind for _, _, kind, _, _ in pairs)
    conflicts = select_pairs(pairs, blocked, blocked_titles)
    if not conflicts:
        raise ValueError('No eligible cross-source pairs in the training strata')
    weights = {row[0]: CONFLICT_WEIGHT for row in conflicts}
    print(f'Found {len(mixed):,} mixed groups; direct pairs {dict(kinds)}; '
          f'training on {len(conflicts) // 2:,} pairs', flush=True)
    with (args.output / 'conflicts.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('group', 'match', 'word_jaccard', 'character_similarity', 'fox_format', 'nbc_format',
                         'fox_url', 'nbc_url', 'fox_text', 'nbc_text', 'selected'))
        for left, right, kind, jaccard, ratio in pairs:
            writer.writerow((left[4], kind, jaccard, ratio, left[3], right[3], left[0], right[0],
                             left[1], right[1], int(left[0] in weights and right[0] in weights)))

    exclusions = args.output / 'excluded_groups.csv'
    with exclusions.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('group',))
        writer.writerows((group,) for group in sorted(blocked | mixed))
    pool = sample_pool(path, exclusions, 1024, SEED)
    counts = Counter(row[2:4] for row in conflicts)
    rows = conflicts.copy()
    for key in GROUPS:
        quota = (2048 if key[0] == 'FoxNews' else 1024) - counts[key]
        clean = [row for row in pool if row[2:4] == key and row[1] not in blocked_titles][:quota]
        if len(clean) != quota:
            raise ValueError(f'Insufficient unambiguous training samples for {key}')
        rows.extend(clean)
    if len({r[0] for r in rows}) != len(rows) or len(rows) != 4096:
        raise ValueError('Training batch composition is invalid')
    sample_path = args.output / 'samples.csv'
    with sample_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'format', 'group', 'downweighted_weight'))
        writer.writerows((*r, weights.get(r[0], 1.)) for r in rows)

    device = choose_device(torch, args.device)
    settings = SimpleNamespace(seed=SEED, steps=len(rows) // BATCH_SIZE, learning_rate=1e-5)
    manifest = {
        'training_sha256': dataset_hashes['train.csv'], 'baseline_sha256': receipt['files']['model.pt']['sha256'],
        'trainer_sha256': digest(Path(__file__).with_name('train_v7.py')),
        'cohort_sha256': {split: digest(path) for split, (path, _) in cohorts.items()},
        'sample_sha256': digest(sample_path), 'mixed_groups': len(mixed), 'direct_pairs': dict(kinds),
        'direct_unique_rows': len({r[0] for left, right, *_ in pairs for r in (left, right)}),
        'selected_pairs': len(conflicts) // 2, 'selected_by_publisher_format': {
            f'{name}:{fmt}': count for (name, fmt), count in counts.items()
        }, 'sample_weight': CONFLICT_WEIGHT, 'seed': SEED, 'steps': settings.steps,
        'learning_rate': settings.learning_rate, 'device': device,
    }
    manifest_path = args.output / 'training.json'
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError('Training configuration differs from this run')
    save_json(manifest_path, manifest)
    runtime = load_module(RELEASE / 'model.py', 'conflicting_titles_runtime')
    state = torch.load(RELEASE / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    model = runtime.Model().eval()
    model.load_state_dict(state, strict=True)
    model._titles = runtime.CompactTitles(model.title_index.numpy().tobytes())
    keys = release['changed_tensors_vs_team_v5']
    tails = {}
    for name in ARMS:
        destination = args.output / f'{name}.pt'
        print(f'Training {name}: {len(rows):,} titles, {settings.steps} steps', flush=True)
        if not destination.exists():
            tail = train_arm(torch, model, state, keys, rows, settings, device,
                             sample_weights=weights if name == 'downweighted' else None)
            torch.save(tail, destination.with_suffix('.tmp'))
            destination.with_suffix('.tmp').replace(destination)
        tails[name] = load_tail(torch, destination, state, keys)
    model.base.neural.to('cpu')
    model.load_state_dict(state, strict=True)
    scorer = SharedScorer(model, device, tails.items())
    results = {}
    for name, (_, rows) in cohorts.items():
        result = evaluate(name, rows, scorer, model, receipt['policy'], args.output,
                          mixes=METHODS, branches=ARMS)
        scores = result['metrics']
        result['downweighting_vs_control'] = scores['downweighted']['correct'] - scores['control']['correct']
        results[name] = result
    save_json(args.output / 'report.json', {'training': manifest, 'results': results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    run(parser.parse_args())
