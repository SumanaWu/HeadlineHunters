"""Compare identical hard-example training with and without protected replay."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from evaluate_v7_recent_stratified import OUTPUT as RECENT
from finetune_v7_hard import DEFAULT_EXCLUDE, GROUPS, SharedScorer, sample_pool
from probe_v7_disagreement import features
from probe_v7_function_words import DISAGREEMENT, RELEASE, SPLITS, read_cohort
from probe_v7_tail_ensemble import OUTPUT as ENSEMBLE, evaluate, predict
from probe_v7_targeted_data import OUTPUT as TARGETED
from train_v7 import BATCH_SIZE, ROOT, checked, inputs, load_module, load_tail, save_json, train_arm
from train_v8 import DEFAULT_DATA, choose_device
from v7_data import csv_rows
from verify_release import digest, read_json


OUTPUT = ROOT / 'experiments/v7_protected_replay'
ARMS = ('control', 'protected')
MIXES = {'single_direction': (1., 0., 0.), 'control': (0., 1., 0.), 'protected': (0., 0., 1.)}
SEED = 709
REPLAY_WEIGHT = 1.


def mine(model, state, keys, pool, policy, device):
    source = TARGETED / 'targeted.pt'
    tail = load_tail(torch, source, state, keys)
    scorer = SharedScorer(model, device, [('miner', tail)])
    titles = [row[1] for row in pool]
    scores, no_hits = scorer.score(titles, use_index=False, batch_size=64, v7_components=True)
    style = model._format_scores(titles)
    intercept = model.base.mix_intercept.item()
    transform = model.disagreement_transforms[0].numpy()
    settings = model.disagreement_settings[0].numpy()
    base = predict(scores['bert'], scores['svm'], style, no_hits, intercept, policy,
                   transform, settings, standard=scores['v7'])
    alternate = predict(scores['miner_bert'], scores['svm'], style, no_hits, intercept, policy,
                        transform, settings)
    truth = np.array([row[2] == 'NBC' for row in pool])
    base_correct = base == truth
    fragile = base_correct & (alternate != truth)
    margin = features(scores['bert'], scores['svm'], style, intercept, policy)[:, -1]

    chosen = []
    for source, kind in GROUPS:
        quota = 1024 if source == 'FoxNews' else 512
        members = [i for i, row in enumerate(pool) if row[2:4] == (source, kind)]
        anchors = sorted((i for i in members if base_correct[i]),
                         key=lambda i: (not fragile[i], margin[i]))[:quota]
        held = set(anchors)
        hard = sorted((i for i in members if i not in held),
                      key=lambda i: (base_correct[i], margin[i]))[:quota]
        if len(anchors) != quota or len(hard) != quota:
            raise ValueError(f'Insufficient training samples for {source}:{kind}')
        chosen.extend((i, 'protected') for i in anchors)
        chosen.extend((i, 'hard') for i in hard)
    return chosen, (scores['bert'] / model.base.mix_weight[0].item()), base_correct, fragile


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    hashes, release = inputs(args.dataset_dir, ['train.csv'])
    cohorts = {split: read_cohort(split) for split in SPLITS}
    reference = read_json(DISAGREEMENT / 'directions_report.json')['cohorts']
    for split, (path, _) in cohorts.items():
        checked(path, reference[split]['input_sha256'])
    new_path = RECENT.with_name(RECENT.name + '_near') / 'predictions.csv'
    new_records = list(csv_rows(new_path, {'url', 'text', 'label', 'format', 'pair_id', 'single_direction'}))
    for kind in ('article', 'video'):
        records = [{**r, 'group': r['pair_id'], 'baseline': r['single_direction'],
                    'candidate': r['single_direction']} for r in new_records if r['format'] == kind]
        cohorts[f'recent_{kind}'] = (new_path, records)
    receipt = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    for name, item in receipt['files'].items():
        checked(RELEASE / name, item['sha256'])

    runtime = load_module(RELEASE / 'model.py', 'protected_replay_runtime')
    state = torch.load(RELEASE / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    model = runtime.Model().eval()
    model.load_state_dict(state, strict=True)
    model._titles = runtime.CompactTitles(model.title_index.numpy().tobytes())
    keys = release['changed_tensors_vs_team_v5']
    device = choose_device(torch, args.device)

    prior = [DEFAULT_EXCLUDE, *(folder / f'{name}_samples.csv' for folder, names in (
        (ENSEMBLE, ('tail_a', 'tail_b')), (TARGETED, ('random', 'targeted')),
    ) for name in names)]
    excluded = {r['group'] for path in prior for r in csv_rows(path, {'group'})}
    excluded.update(r['group'] for _, records in cohorts.values() for r in records)
    excluded_titles = {r['text'] for _, records in cohorts.values() for r in records}
    exclusions = args.output / 'excluded_groups.csv'
    with exclusions.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('group',))
        writer.writerows((group,) for group in sorted(excluded))
    pool = sample_pool(args.dataset_dir / 'train.csv', exclusions, 1024, SEED)
    pool = [r for r in pool if r[1] not in excluded_titles]
    print(f'Mining protected and hard training rows from {len(pool):,} fresh titles', flush=True)
    chosen, teacher, base_correct, fragile = mine(model, state, keys, pool, receipt['policy'], device)
    model.base.neural.to('cpu')
    rows = [pool[i] for i, _ in chosen]
    replay = {pool[i][0]: float(teacher[i]) for i, role in chosen if role == 'protected'}
    sample_path = args.output / 'samples.csv'
    with sample_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'format', 'group', 'role', 'baseline_correct',
                         'targeted_breaks_baseline', 'original_bert_margin'))
        for i, role in chosen:
            writer.writerow((*pool[i], role, int(base_correct[i]), int(fragile[i]), float(teacher[i])))
    counts = Counter(f'{pool[i][2]}:{pool[i][3]}:{role}' for i, role in chosen)
    fragiles = Counter(f'{pool[i][2]}:{pool[i][3]}' for i, role in chosen if fragile[i] and role == 'protected')
    settings = SimpleNamespace(seed=SEED, steps=len(rows) // BATCH_SIZE, learning_rate=1e-5)
    manifest = {
        'training_sha256': hashes['train.csv'], 'baseline_sha256': receipt['files']['model.pt']['sha256'],
        'miner_sha256': digest(TARGETED / 'targeted.pt'), 'sample_sha256': digest(sample_path),
        'cohort_sha256': {split: digest(path) for split, (path, _) in cohorts.items()},
        'seed': SEED, 'device': device, 'replay_weight': REPLAY_WEIGHT, 'steps': settings.steps,
        'learning_rate': settings.learning_rate, 'counts': dict(counts),
        'protected_originally_broken_by_targeted': dict(fragiles),
    }
    manifest_path = args.output / 'training.json'
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError('Training configuration differs from this run')
    save_json(manifest_path, manifest)
    tails = {}
    for arm in ARMS:
        path = args.output / f'{arm}.pt'
        print(f'Training {arm}: {len(rows):,} titles, {settings.steps} updates', flush=True)
        if not path.exists():
            weights = train_arm(torch, model, state, keys, rows, settings, device, replay_targets=replay,
                                replay_weight=REPLAY_WEIGHT if arm == 'protected' else 0.)
            torch.save(weights, path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
        tails[arm] = load_tail(torch, path, state, keys)

    model.base.neural.to('cpu')
    model.load_state_dict(state, strict=True)
    scorer = SharedScorer(model, device, tails.items())
    results = {}
    for split, (_, records) in cohorts.items():
        result = evaluate(split, records, scorer, model, receipt['policy'], args.output,
                          mixes=MIXES, branches=ARMS)
        path = args.output / f'{split}_predictions.csv'
        rows = list(csv_rows(path, {'label', *MIXES}))
        previously_correct = [r for r in rows if r['label'] == r['single_direction']]
        result['protection_vs_control'] = {
            'net_correct': result['metrics']['protected']['correct'] - result['metrics']['control']['correct'],
            'recovered_control_errors': sum(r['protected'] == r['label'] != r['control']
                                            for r in previously_correct),
            'introduced_errors_on_original_hits': sum(r['control'] == r['label'] != r['protected']
                                                       for r in previously_correct),
        }
        results[split] = result
    save_json(args.output / 'report.json', {'training': manifest, 'results': results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    run(parser.parse_args())
