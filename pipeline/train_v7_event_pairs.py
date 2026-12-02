"""Compare classification-only and same-event pair training from v7."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import joblib
import numpy as np
import torch

from evaluate_v8 import DEFAULT_V7, load_v7, read_frozen
from finetune_v7_hard import DEFAULT_PROBE, SharedScorer
from refine_v7_format import DEFAULT_RUN as TIERED, decision
from train_v7 import ROOT, BATCH_SIZE, checked, compare, inputs, load_module, save_json, train_arm
from train_v8 import DEFAULT_DATA, choose_device
from v7_data import PUBLISHERS, csv_rows
from verify_release import digest, read_json

DEFAULT_RUN = ROOT / 'experiments/v7_event_pairs'
ARMS = ('classification', 'paired')


def read_pairs(path):
    groups = {}
    events = set()
    examples = defaultdict(list)
    columns = {'split', 'event', *(f'{p}_{field}' for p in ('fox', 'nbc')
                                for field in ('url', 'title', 'label', 'group'))}
    for row in csv_rows(path, columns):
        event, split = row['event'], row['split']
        if event in events:
            raise ValueError('Expected one article pair per event')
        events.add(event)
        for name, label in zip(('fox', 'nbc'), PUBLISHERS):
            if row[f'{name}_label'] != label or split not in ('train', 'calibration', 'heldout'):
                raise ValueError('Invalid source or split')
            group = row[f'{name}_group']
            if groups.setdefault(group, split) != split:
                raise ValueError('Title group spans event splits')
            examples[split].append((row[f'{name}_url'], row[f'{name}_title'], label, event))
    if any(not examples[name] for name in ('train', 'calibration', 'heldout')):
        raise ValueError('All three event splits require pairs')
    return examples


def interpolation(initial, weight):
    return {key: torch.lerp(initial[key], value, .5) for key, value in weight.items()}


def run(args):
    hashes, release = inputs(args.dataset_dir, ['train.csv', 'audit.csv'])
    pairs_path = args.run_dir / 'pairs.csv'
    paired = read_pairs(pairs_path)
    training = paired['train']
    args.steps = len(training) // BATCH_SIZE
    if not args.steps:
        raise ValueError('Not enough training pairs for one batch')
    tiered = read_json(args.tiered / 'report.json')
    checked(args.tiered / 'format.joblib', tiered['format_model_sha256'])
    router = joblib.load(args.tiered / 'format.joblib')
    model, baseline_sha = load_v7(args.v7)
    if baseline_sha != tiered['v7_sha256']:
        raise ValueError('The v7 checkpoint is not the tiered BERT baseline')
    previous = torch.load(args.v7 / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    keys = release['changed_tensors_vs_team_v5']
    device = choose_device(torch, args.device)
    manifest = {'v7_sha256': baseline_sha, 'base_gate': tiered['policy'],
                'pairs_sha256': digest(pairs_path), 'dates_sha256': digest(args.dates),
                'dataset_sha256': hashes, 'seed': args.seed, 'device': device,
                'pair_weight': args.pair_weight, 'learning_rate': args.learning_rate,
                'steps_per_arm': args.steps, 'pairs': {k: len(v) // 2 for k, v in paired.items()},
                'scope': 'Likely event links from title similarity and sitemap lastmod dates; '
                         'not human-verified exhaustively. Fixed article pairs and event splits.'}
    receipt = args.run_dir / 'training.json'
    if receipt.exists() and read_json(receipt) != manifest:
        raise ValueError('Training configuration changed; use a new experiment directory')
    save_json(receipt, manifest)
    print('Pair partitions:', manifest['pairs'], 'steps per arm:', args.steps, flush=True)

    weights = {}
    for name, pair_weight in zip(ARMS, (0., args.pair_weight)):
        target = args.run_dir / f'{name}_tail.pt'
        if target.exists():
            weights[name] = torch.load(target, weights_only=True, map_location='cpu')
        else:
            print(f'Training {name} with pair loss weight {pair_weight}', flush=True)
            weights[name] = train_arm(torch, model, previous, keys, training, args, device,
                                      pair_weight=pair_weight)
            stage = target.with_suffix('.tmp')
            torch.save(weights[name], stage)
            stage.replace(target)

    model.base.neural.to('cpu')
    model.load_state_dict(previous, strict=True)
    candidates = {}
    for name, tail in weights.items():
        candidates[f'{name}_50'] = interpolation(previous, tail)
        candidates[f'{name}_100'] = tail
    scorer = SharedScorer(model, device, candidates)
    intercept = model.base.mix_intercept.item()

    def evaluate(rows, name, *, events=False):
        texts = [row[1] for row in rows]
        scores, hits = scorer.score(texts, use_index=not events, batch_size=64, v7_components=True)
        style = router.decision_function(texts)
        predictions = {}
        metrics = {}
        for name_of_model in ('v7', *candidates):
            output = {'v7': scores[name_of_model], 'svm': scores['svm'],
                      'bert': scores['bert' if name_of_model == 'v7' else f'{name_of_model}_bert']}
            signs, _ = decision(output, hits, style, intercept, tiered['policy'])
            predicted = [PUBLISHERS[int(value)] for value in signs]
            predictions[name_of_model] = predicted
            result = compare(rows, predicted, predictions['v7'], None)
            result.pop('inference_seconds')
            if events:
                margins = output['bert']
                result['bert_pair_order_accuracy'] = float(np.mean(margins[1::2] > margins[::2]))
                result['both_correct_pairs'] = sum(a == 'FoxNews' and b == 'NBC'
                                                   for a, b in zip(predicted[::2], predicted[1::2]))
            metrics[name_of_model] = result
            print(name, name_of_model, f'{result["accuracy"]:.2%}',
                  f'Fox {result["recall"]["FoxNews"]:.2%}', f'net {result["net_correct"]:+}', flush=True)
        with (args.run_dir / f'{name}_predictions.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(('url', 'text', 'label', 'group', 'index_hit', *predictions))
            writer.writerows((*row, hit or '', *outputs)
                             for row, hit, *outputs in zip(rows, hits, *predictions.values()))
        return metrics

    report = {'training': manifest}
    calibration = evaluate(paired['calibration'], 'event_calibration', events=True)
    report['event_calibration'] = calibration
    report['selected'] = max((name for name, result in calibration.items()
                              if result['recall_delta']['FoxNews'] >= 0),
                             key=lambda name: calibration[name]['correct'])
    report['event_heldout'] = evaluate(paired['heldout'], 'event_heldout', events=True)
    evaluator_path = ROOT / 'eval/eval_project_b.py'
    checked(evaluator_path, release['frozen_inputs']['eval/eval_project_b.py'])
    evaluator = load_module(evaluator_path, 'event_pair_evaluator')
    report['audit'] = evaluate(read_frozen(args.dataset_dir / 'audit.csv', evaluator), 'audit')
    if args.probe.is_file():
        rows = [(row['url'], row['text'], row['label'], row['published_day'])
                for row in csv_rows(args.probe, {'url', 'text', 'label', 'published_day'})]
        report['recent'] = evaluate(rows, 'recent')
    save_json(args.run_dir / 'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v7', type=Path, default=DEFAULT_V7)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--dates', type=Path, default=ROOT / 'data/v7_events/nbc_sitemap_dates.csv')
    parser.add_argument('--tiered', type=Path, default=TIERED)
    parser.add_argument('--probe', type=Path, default=DEFAULT_PROBE)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--learning-rate', type=float, default=7.5e-6)
    parser.add_argument('--pair-weight', type=float, default=.3)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
