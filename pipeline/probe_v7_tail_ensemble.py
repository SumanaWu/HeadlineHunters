"""Train two independent BERT tails and test shared-prefix score ensembles."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from random import Random
from types import SimpleNamespace

import numpy as np
import torch

from finetune_v7_hard import DEFAULT_EXCLUDE, GROUPS, SharedScorer, sample_pool
from probe_v7_disagreement import features
from probe_v7_function_words import DISAGREEMENT, RELEASE, SPLITS, read_cohort
from refine_v7_format import decision
from train_v7 import BATCH_SIZE, ROOT, checked, compare, inputs, load_module, load_tail, save_json, train_arm
from train_v8 import DEFAULT_DATA, choose_device
from v7_data import PUBLISHERS, csv_rows
from verify_release import digest, read_json


OUTPUT = ROOT / 'experiments/v7_tail_ensemble'
SEEDS = (193, 281)
MIXES = {
    'single_direction': (1., 0., 0.),
    'tail_a': (0., 1., 0.),
    'tail_b': (0., 0., 1.),
    'mean_two': (0., .5, .5),
    'mean_three': (1 / 3, 1 / 3, 1 / 3),
    'half_original': (.5, .25, .25),
}


def train_tails(output, model, state, keys, data, cohorts, device, quota, learning_rate):
    exclusions = output / 'excluded_groups.csv'
    blocked = {r['group'] for r in csv_rows(DEFAULT_EXCLUDE, {'group'})}
    blocked.update(r['group'] for _, rows in cohorts.values() for r in rows)
    blocked_titles = {r['text'] for _, rows in cohorts.values() for r in rows}
    with exclusions.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('group',))
        writer.writerows((group,) for group in sorted(blocked))

    # Draw a balanced pool once, then divide each stratum into two disjoint samples.
    pool = sample_pool(data, exclusions, quota, SEEDS[0])
    rng = Random(SEEDS[1])
    samples = [[], []]
    for stratum in GROUPS:
        rows = [row for row in pool if row[2:4] == stratum]
        rng.shuffle(rows)
        midpoint = len(rows) // 2
        samples[0].extend(rows[:midpoint])
        samples[1].extend(rows[midpoint:])
    if any(row[1] in blocked_titles for row in pool):
        raise ValueError('A sampled training title overlaps evaluation')
    if {r[4] for r in samples[0]} & {r[4] for r in samples[1]}:
        raise ValueError('The tail branches share a training group')

    tails, counts = {}, {}
    for name, seed, rows in zip(('tail_a', 'tail_b'), SEEDS, samples, strict=True):
        file = output / f'{name}.pt'
        with (output / f'{name}_samples.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(('url', 'text', 'label', 'format', 'group'))
            writer.writerows(rows)
        counts[name] = dict(Counter(f'{r[2]}:{r[3]}' for r in rows))
        settings = SimpleNamespace(seed=seed, steps=len(rows) // BATCH_SIZE, learning_rate=learning_rate)
        print(f'Training {name}: {len(rows):,} titles, {settings.steps} steps, seed {seed}', flush=True)
        if not file.is_file():
            trained = train_arm(torch, model, state, keys, rows, settings, device)
            torch.save(trained, file.with_suffix('.tmp'))
            file.with_suffix('.tmp').replace(file)
        tails[name] = load_tail(torch, file, state, keys)
    return tails, counts


def predict(bert, svm, style, hits, intercept, policy, transform, settings, standard=None):
    scores = {'bert': bert, 'svm': svm, 'v7': bert + svm + intercept if standard is None else standard}
    tiered, _ = decision(scores, hits, style, intercept, policy)
    eligible = (np.array([hit is None for hit in hits]) & ~tiered & ((bert > 0) != (svm > 0)))
    values = features(bert[eligible], svm[eligible], style[eligible], intercept, policy)
    mean, scale, coef = transform
    bias, threshold = settings
    tiered[eligible] = ((values - mean) / scale) @ coef + bias >= threshold
    return tiered


def evaluate(split, records, scorer, model, policy, output, *, mixes=MIXES,
             branches=('tail_a', 'tail_b')):
    rows = [tuple(row[key] for key in ('url', 'text', 'label', 'group')) for row in records]
    titles = [r[1] for r in rows]
    scores, hits = scorer.score(titles, use_index=True, batch_size=64, v7_components=True)
    style = model._format_scores(titles)
    intercept = model.base.mix_intercept.item()
    transform = model.disagreement_transforms[0].numpy()
    settings = model.disagreement_settings[0].numpy()
    margins = np.stack([scores[k] for k in ('bert', *(f'{name}_bert' for name in branches))])
    output_labels = {}
    for name, weights in mixes.items():
        labels = predict(np.array(weights) @ margins, scores['svm'], style, hits, intercept, policy,
                         transform, settings, standard=scores['v7'] if name == 'single_direction' else None)
        output_labels[name] = [PUBLISHERS[int(label)] for label in labels]
    expected = [r['candidate'] if r['baseline'] == 'FoxNews' else 'NBC' for r in records]
    if output_labels['single_direction'] != expected:
        mismatches = sum(actual != old for actual, old in zip(output_labels['single_direction'], expected))
        raise ValueError(f'{split}: {mismatches} baseline predictions disagree with the packaged reference')
    with (output / f'{split}_predictions.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'group', 'index_hit', *mixes))
        writer.writerows((*row, hit or '', *predictions) for row, hit, predictions in
                         zip(rows, hits, zip(*output_labels.values(), strict=True), strict=True))
    metrics = {name: compare(rows, predictions, expected, None) for name, predictions in output_labels.items()}
    wrong = np.array([row[2] != base for row, base in zip(rows, expected, strict=True)])
    left, right = [
        wrong & np.array([row[2] == prediction for row, prediction in zip(rows, output_labels[name])])
        for name in branches
    ]
    overlap = {
        'a_only': int(np.count_nonzero(left & ~right)),
        'b_only': int(np.count_nonzero(right & ~left)),
        'both': int(np.count_nonzero(left & right)),
    }
    print(split, {name: value['net_correct'] for name, value in metrics.items()}, flush=True)
    return {'metrics': metrics, 'complementary_fixes': overlap}


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    device = choose_device(torch, args.device)
    paths = {split: read_cohort(split) for split in SPLITS}
    reference = read_json(DISAGREEMENT / 'directions_report.json')['cohorts']
    for split, (path, _) in paths.items():
        checked(path, reference[split]['input_sha256'])
    receipt = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    for name, info in receipt['files'].items():
        checked(RELEASE / name, info['sha256'])
    hashes, release = inputs(args.dataset_dir, ['train.csv'])
    hashes.update({split: reference[split]['input_sha256'] for split in SPLITS})
    manifest = {'device': device, 'seeds': list(SEEDS), 'quota': args.quota, 'learning_rate': args.learning_rate,
                'input_sha256': hashes, 'excluded_v7_training_sha256': digest(DEFAULT_EXCLUDE),
                'baseline_sha256': receipt['files']['model.pt']['sha256']}
    manifest_path = args.output / 'training.json'
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError(f'Training configuration changed for {args.output}')
    save_json(manifest_path, manifest)
    runtime = load_module(RELEASE / 'model.py', 'tail_ensemble_release')
    model = runtime.Model().eval()
    state = torch.load(RELEASE / 'model.pt', weights_only=True, mmap=True, map_location='cpu')
    model.load_state_dict(state, strict=True)
    model._titles = runtime.CompactTitles(model.title_index.numpy().tobytes())
    tails, counts = train_tails(args.output, model, state, release['changed_tensors_vs_team_v5'],
                                args.dataset_dir / 'train.csv', paths, device, args.quota, args.learning_rate)
    model.base.neural.to('cpu')
    model.load_state_dict(state, strict=True)
    scorer = SharedScorer(model, device, tails.items())
    results = {'threshold_tuning': evaluate('threshold_tuning', paths['threshold_tuning'][1],
                                            scorer, model, receipt['policy'], args.output)}
    tuning = results['threshold_tuning']['metrics']
    eligible = [name for name in ('mean_two', 'mean_three', 'half_original')
                if tuning[name]['net_correct'] > 0 and min(tuning[name]['recall_delta'].values()) >= 0]
    selected = max(eligible, key=lambda name: (tuning[name]['net_correct'], -tuning[name]['new_errors']),
                   default='single_direction')
    print(f'Frozen selection: {selected}', flush=True)
    for split in ('calibration_holdout', 'audit', 'recent'):
        results[split] = evaluate(split, paths[split][1], scorer, model, receipt['policy'], args.output)
    save_json(args.output / 'report.json', {'training': manifest, 'training_rows': counts, 'mixes': MIXES,
                                          'selected': selected, 'results': results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--quota', type=int, default=1024, help='NBC articles or videos per tail')
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    args = parser.parse_args()
    if args.quota < 8 or args.quota % 8 or args.learning_rate <= 0:
        parser.error('Supply a positive learning rate and a positive quota divisible by eight')
    run(args)
