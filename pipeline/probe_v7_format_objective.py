"""Run an equal-budget source-only versus source-plus-format comparison."""

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

from finetune_v7_hard import SharedScorer
from probe_v7_function_words import DISAGREEMENT, RELEASE, SPLITS, read_cohort
from probe_v7_tail_ensemble import OUTPUT as ENSEMBLE, evaluate
from train_v7 import BATCH_SIZE, ROOT, checked, load_module, load_tail, save_json, train_arm
from train_v8 import choose_device
from v7_data import csv_rows
from verify_release import digest, read_json


OUTPUT = ROOT / 'experiments/v7_format_objective'
ARMS = ('source_only', 'source_and_format')
METHODS = {'single_direction': (1., 0., 0.), 'source_only': (0., 1., 0.),
           'source_and_format': (0., 0., 1.)}
SEED = 193
LEARNING_RATE = 1e-5
FORMAT_WEIGHT = .25


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    device = choose_device(torch, args.device)
    cohorts = {split: read_cohort(split) for split in SPLITS}
    reference = read_json(DISAGREEMENT / 'directions_report.json')['cohorts']
    cohort_hashes = {name: checked(path, reference[name]['input_sha256'])
                     for name, (path, _) in cohorts.items()}
    receipt = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    package = {name: checked(RELEASE / name, info['sha256']) for name, info in receipt['files'].items()}
    fields = ('url', 'text', 'label', 'format', 'group')
    sources = [ENSEMBLE / f'tail_{name}_samples.csv' for name in ('a', 'b')]
    rows = [tuple(row[key] for key in fields)
            for path in sources for row in csv_rows(path, set(fields))]
    counts = Counter(f'{r[2]}:{r[3]}' for r in rows)
    if (len(rows) % BATCH_SIZE or len({r[4] for r in rows}) != len(rows)
            or counts != {'FoxNews:article': 4096, 'NBC:article': 2048, 'NBC:video': 2048}):
        raise ValueError(f'Unexpected training rows or format balance: {counts}')
    eval_groups = {r['group'] for _, records in cohorts.values() for r in records}
    eval_titles = {r['text'] for _, records in cohorts.values() for r in records}
    if any(row[1] in eval_titles or row[4] in eval_groups for row in rows):
        raise ValueError('Training rows overlap evaluation')
    options = SimpleNamespace(steps=len(rows) // BATCH_SIZE, seed=SEED, learning_rate=LEARNING_RATE)
    manifest = {
        'device': device, 'seed': SEED, 'steps': options.steps,
        'learning_rate': LEARNING_RATE, 'format_loss_weight': FORMAT_WEIGHT,
        'format_supervision': 'NBC articles and videos only', 'training_counts': dict(counts),
        'sample_sha256': {path.name: digest(path) for path in sources},
        'cohort_sha256': cohort_hashes, 'baseline_sha256': package['model.pt'],
        'trainer_sha256': digest(Path(__file__).with_name('train_v7.py')),
    }
    manifest_path = args.output / 'training.json'
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError(f'Training configuration differs for {args.output}')
    save_json(manifest_path, manifest)
    runtime = load_module(RELEASE / 'model.py', 'format_objective_runtime')
    model = runtime.Model().eval()
    state = torch.load(RELEASE / 'model.pt', weights_only=True, mmap=True, map_location='cpu')
    model.load_state_dict(state, strict=True)
    model._titles = runtime.CompactTitles(model.title_index.numpy().tobytes())
    release = read_json(ROOT / 'results/release_manifest.json')
    keys = release['changed_tensors_vs_team_v5']
    tails = {}
    for name in ARMS:
        print(f'Training {name}: {len(rows):,} titles, {options.steps} steps on {device}', flush=True)
        destination = args.output / f'{name}.pt'
        if not destination.is_file():
            torch.manual_seed(SEED)
            head = torch.nn.Linear(model.base.neural.classifier.in_features, 2) if name == ARMS[1] else None
            tensors = train_arm(torch, model, state, keys, rows, options, device,
                                format_head=head, format_weight=FORMAT_WEIGHT)
            temporary = destination.with_suffix('.tmp')
            torch.save(tensors, temporary)
            temporary.replace(destination)
        tails[name] = load_tail(torch, destination, state, keys)

    model.base.neural.to('cpu')
    model.load_state_dict(state, strict=True)
    scorer = SharedScorer(model, device, tails.items())
    results = {}
    for name, (_, records) in cohorts.items():
        result = evaluate(name, records, scorer, model, receipt['policy'], args.output,
                          mixes=METHODS, branches=ARMS)
        path = args.output / f'{name}_predictions.csv'
        for method in ARMS:
            metric = result['metrics'][method]
            print(f'{name} {method}: {metric["accuracy"]:.2%}, {metric["recall"]}', flush=True)
        results[name] = {
            **result,
            'format_vs_source_only': (
                result['metrics'][ARMS[1]]['correct'] - result['metrics'][ARMS[0]]['correct']
            ),
            'predictions_sha256': digest(path),
        }
    save_json(args.output / 'report.json', {'training': manifest, 'results': results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    run(parser.parse_args())
