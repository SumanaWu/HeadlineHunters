"""Compare supervised and teacher-assisted updates to the tiered v7 BERT tail."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from random import Random

import joblib
import numpy as np
import torch

from evaluate_v8 import DEFAULT_V7, load_v7, read_frozen
from evaluate_v9 import blend_margin, group_splits
from finetune_v7_hard import GROUPS, DEFAULT_PROBE, SharedScorer, sample_pool, tail_candidates
from refine_v7_format import DEFAULT_RUN as TIERED, decision
from train_v7 import ROOT, BATCH_SIZE, checked, compare, inputs, load_module, load_tail, save_json, train_arm
from train_v8 import DEFAULT_DATA, choose_device
from v7_data import PUBLISHERS, csv_rows
from verify_release import digest, read_json

OUTPUT = ROOT / 'experiments/v7_tiered_distilled'
V9 = ROOT / 'experiments/v9'


def collect_excluded(output):
    groups = set()
    sources = [
        ROOT / 'experiments/v7/control_samples.csv',
        ROOT / 'experiments/v7/articles_samples.csv',
        ROOT / 'experiments/v8/train_samples.csv',
        V9 / 'train_samples.csv',
    ]
    for source in sources:
        groups.update(row['group'] for row in csv_rows(source, {'group'}))
    for row in csv_rows(ROOT / 'experiments/v7_event_pairs/pairs.csv', {'fox_group', 'nbc_group', 'split'}):
        if row['split'] == 'train':
            groups.update((row['fox_group'], row['nbc_group']))
    for row in csv_rows(ROOT / 'experiments/v7_fox_video/title_samples.csv', {'split', 'date_or_group'}):
        group = row['date_or_group']
        if row['split'] in ('no_fox_video', 'both_video') and len(group) == 64:
            groups.add(group)
    with output.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('group',))
        writer.writerows((group,) for group in sorted(groups))


def components(scores, name):
    return {'v7': scores[name], 'svm': scores['svm'],
            'bert': scores['bert' if name == 'v7' else f'{name}_bert']}


def fallback_margin(scores, style, intercept, policy):
    routed = style > policy['threshold']
    regular = scores['bert'] + policy['svm_scale'] * scores['svm'] + intercept + policy['bias_delta']
    result = np.where(routed, regular, scores['v7'])
    refinement = policy['refinement']
    eligible = routed & (style > refinement['threshold'])
    if refinement['max_margin'] is not None:
        eligible &= np.abs(regular) < refinement['max_margin']
    changed = scores['bert'] + refinement['svm_scale'] * scores['svm'] + intercept + refinement['bias_delta']
    return np.where(eligible, changed, result)


@torch.inference_mode()
def v9_margin(titles, rows, scores, device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    checkpoint = V9 / 'deberta'
    evaluation = V9 / 'evaluation'
    report = read_json(evaluation / 'report.json')
    checked(checkpoint / 'model.safetensors', report['deberta_checkpoint_sha256'])
    checked(evaluation / 'character.joblib', report['character_checkpoint_sha256'])
    policy = read_json(evaluation / 'fusion.json')
    if policy != report['policy']:
        raise ValueError('V9 teacher fusion differs from its recorded experiment')
    neural = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, use_fast=False)
    character = joblib.load(evaluation / 'character.joblib')
    predictions = []
    for offset in range(0, len(titles), 64):
        inputs = tokenizer(titles[offset:offset + 64], padding=True, truncation=True,
                           max_length=policy['max_length'], return_tensors='pt').to(device)
        logits = neural(**inputs).logits
        predictions.extend((logits[:, 1] - logits[:, 0]).cpu().tolist())
        if offset and offset % 8192 == 0:
            print(f'V9 teacher scored {offset:,}/{len(titles):,}', flush=True)
    margins = np.column_stack((scores['v7'], predictions, character.decision_function(titles)))
    return blend_margin(rows, margins, policy['fusion'])


def select_samples(pool, baseline, neural, teachers, quota, seed):
    rng = Random(seed + 1)
    labels = np.array([row[2] == 'NBC' for row in pool])
    old_correct = (baseline > 0) == labels
    teacher_correct = (teachers > 0) == labels[None, :]
    normalized = teachers * (np.std(neural) / np.maximum(np.std(teachers, axis=1, keepdims=True), 1e-6))
    result = []
    for publisher, fmt in GROUPS:
        indices = [i for i, row in enumerate(pool) if row[2:4] == (publisher, fmt)]
        size = quota if publisher == 'FoxNews' else quota // 2
        half = size // 2
        corrections = [i for i in indices if not old_correct[i] and teacher_correct[:, i].any()]
        rng.shuffle(corrections)
        corrections = corrections[:half]
        used = set(corrections)
        preserved = [i for i in indices if old_correct[i]]
        rng.shuffle(preserved)
        preserved = preserved[:half]
        if len(preserved) != half:
            raise ValueError(f'Insufficient correct v7 predictions for {publisher} {fmt}')
        used.update(preserved)
        rest = [i for i in indices if i not in used]
        rng.shuffle(rest)
        result.extend((*pool[i], 'classification', None) for i in rest[:half - len(corrections)])
        result.extend((*pool[i], 'preserve', float(neural[i])) for i in preserved)
        for i in corrections:
            signal = np.mean(normalized[:, i][teacher_correct[:, i]])
            target = float(np.clip(abs(signal), .75, 6.)) * (1 if labels[i] else -1)
            result.append((*pool[i], 'correction', target))
    rng.shuffle(result)
    return result


def selection_metrics(calibration_path, methods):
    raw = list(csv_rows(calibration_path, {'url', 'text', 'label', 'group', *methods}))
    rows = [tuple(row[key] for key in ('url', 'text', 'label', 'group')) for row in raw]
    _, selection = group_splits(rows)
    heldout = [rows[i] for i in selection]
    baseline = [raw[i]['v7'] for i in selection]
    metrics = {name: compare(heldout, [raw[i][name] for i in selection], baseline, None)
               for name in methods}
    for result in metrics.values():
        result.pop('inference_seconds')
    return metrics


def prepare(args, model, weights, keys, router, gate, device):
    exclusion = args.output / 'excluded_groups.csv'
    collect_excluded(exclusion)
    pool = sample_pool(args.dataset_dir / 'train.csv', exclusion, args.quota, args.seed)
    print(f'Scoring {len(pool):,} public training titles with the tiered and frozen teacher models', flush=True)
    event = ROOT / 'experiments/v7_event_pairs/classification_tail.pt'
    video = ROOT / 'experiments/v7_fox_video/both_video_tail.pt'
    event_head = load_tail(torch, event, weights, keys)
    video_head = load_tail(torch, video, weights, keys)
    teachers = {'event': event_head,
                'video': tail_candidates(weights, video_head)['50%']}
    scorer = SharedScorer(model, device, teachers)
    intercept = model.base.mix_intercept.item()
    texts = [row[1] for row in pool]
    scores, _ = scorer.score(texts, use_index=False, batch_size=64, v7_components=True)
    style = router.decision_function(texts)
    baseline = fallback_margin(components(scores, 'v7'), style, intercept, gate)
    signals = [fallback_margin(components(scores, name), style, intercept, gate) for name in teachers]
    del scorer
    signals.append(v9_margin(texts, pool, scores, device))
    return select_samples(pool, baseline, scores['bert'] / model.base.mix_weight[0].item(),
                          np.asarray(signals), args.quota, args.seed)


def run(args):
    if args.quota < 32 or args.quota % 32:
        raise ValueError('--quota must be a positive multiple of 32')
    hashes, release = inputs(args.dataset_dir, ['train.csv', 'calibration.csv', 'audit.csv'])
    args.output.mkdir(parents=True, exist_ok=True)
    base = read_json(TIERED / 'report.json')
    gate = base['policy']
    router_path = TIERED / 'format.joblib'
    checked(router_path, base['format_model_sha256'])
    router = joblib.load(router_path)
    model, baseline_hash = load_v7(args.v7)
    if baseline_hash != base['v7_sha256']:
        raise ValueError('This v7 differs from the tiered baseline')
    weight = torch.load(args.v7 / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    device = choose_device(torch, args.device)
    keys = release['changed_tensors_vs_team_v5']
    args.steps = args.quota * 2 // BATCH_SIZE
    config = {'dataset_sha256': hashes, 'baseline_sha256': baseline_hash, 'base_gate': gate,
              'seed': args.seed, 'device': device, 'quota_fox_and_total_nbc': args.quota,
              'steps_per_arm': args.steps, 'learning_rate': args.learning_rate,
              'replay_weight': .8, 'correction_weight': .35}
    manifest = args.output / 'training_config.json'
    if manifest.exists() and read_json(manifest) != config:
        raise ValueError('Use a fresh output for revised settings')
    save_json(manifest, config)
    sample_path = args.output / 'training_samples.csv'
    columns = ('url', 'text', 'label', 'format', 'group', 'signal', 'teacher_margin')
    if sample_path.is_file():
        rows = [tuple(row[column] for column in columns) for row in csv_rows(sample_path, set(columns))]
        samples = [(*row[:-1], float(row[-1]) if row[-1] else None) for row in rows]
    else:
        samples = prepare(args, model, weight, keys, router, gate, device)
        stage = sample_path.with_suffix('.tmp')
        with stage.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(samples)
        stage.replace(sample_path)

    replay = {row[0]: row[-1] for row in samples if row[5] == 'preserve'}
    corrections = {row[0]: row[-1] for row in samples if row[5] == 'correction'}
    print('Training titles by signal:', dict(Counter(row[5] for row in samples)), flush=True)
    candidates = {}
    for name in ('classification', 'distilled'):
        target = args.output / f'{name}_tail.pt'
        if target.is_file():
            tail = load_tail(torch, target, weight, keys)
        else:
            print('Training', name, flush=True)
            tail = train_arm(torch, model, weight, keys, samples, args, device, replay_targets=replay,
                             replay_weight=config['replay_weight'] if name == 'distilled' else 0.,
                             correction_targets=corrections,
                             correction_weight=config['correction_weight'] if name == 'distilled' else 0.)
            temp = target.with_suffix('.tmp')
            torch.save(tail, temp)
            temp.replace(target)
        candidates.update({f'{name}_{strength[:-1]}': value
                           for strength, value in tail_candidates(weight, tail).items()})

    model.base.neural.to('cpu')
    model.load_state_dict(weight, strict=True)
    scorer = SharedScorer(model, device, candidates)
    intercept = model.base.mix_intercept.item()
    evaluator_path = ROOT / 'eval/eval_project_b.py'
    checked(evaluator_path, release['frozen_inputs']['eval/eval_project_b.py'])
    evaluator = load_module(evaluator_path, 'v7_distill_evaluator')

    def evaluate(name, rows):
        titles = [row[1] for row in rows]
        scores, hits = scorer.score(titles, use_index=True, batch_size=64, v7_components=True)
        style = router.decision_function(titles)
        output, results = {}, {}
        for method in ('v7', *candidates):
            labels, _ = decision(components(scores, method), hits, style, intercept, gate)
            output[method] = [PUBLISHERS[int(x)] for x in labels]
            result = compare(rows, output[method], output['v7'], None)
            result.pop('inference_seconds')
            results[method] = result
            print(name, method, f'{result["accuracy"]:.2%}', f'Fox {result["recall"]["FoxNews"]:.2%}',
                  f'NBC {result["recall"]["NBC"]:.2%}', f'net {result["net_correct"]:+}', flush=True)
        with (args.output / f'{name}_predictions.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(('url', 'text', 'label', 'group', 'index_hit', *output))
            writer.writerows((*row, hit or '', *labels) for row, hit, *labels in zip(rows, hits, *output.values()))
        return results

    calibration = evaluate('calibration', read_frozen(args.dataset_dir / 'calibration.csv', evaluator))
    selection = selection_metrics(args.output / 'calibration_predictions.csv', calibration)
    selected = max((name for name, result in selection.items()
                    if min(result['recall_delta'].values()) >= 0), key=lambda name: selection[name]['correct'])
    save_json(args.output / 'selection.json', {'selected': selected, 'selection_holdout': selection})
    report = {'training': config, 'training_signals': dict(Counter(row[5] for row in samples)),
              'selected': selected, 'calibration': calibration, 'selection_holdout': selection}
    report['audit'] = evaluate('audit', read_frozen(args.dataset_dir / 'audit.csv', evaluator))
    if args.probe.is_file():
        rows = [(row['url'], row['text'], row['label'], row['published_day'])
                for row in csv_rows(args.probe, {'url', 'text', 'label', 'published_day'})]
        report['recent'] = evaluate('recent', rows)
    save_json(args.output / 'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v7', type=Path, default=DEFAULT_V7)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--probe', type=Path, default=DEFAULT_PROBE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', choices=('auto', 'mps', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--quota', type=int, default=6144)
    parser.add_argument('--learning-rate', type=float, default=5e-6)
    parser.add_argument('--seed', type=int, default=181)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
