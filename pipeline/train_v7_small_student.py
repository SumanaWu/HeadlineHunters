"""Distill the single-direction teacher and test a standalone and cascading student."""

import argparse
from collections import Counter
import csv
from itertools import product
from math import log
from pathlib import Path
from random import Random
from shutil import copyfile
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_v7_recent_stratified import OUTPUT as RECENT
from finetune_v7_hard import DEFAULT_EXCLUDE, SharedScorer, sample_pool
from probe_v7_early_exit import CONFIDENCE, MIN_SPEEDUP
from probe_v7_function_words import DISAGREEMENT, RELEASE, read_cohort
from probe_v7_tail_ensemble import predict
from refine_v7_format import decision
from train_v7 import ROOT, checked, compare, inputs, load_module, save_json
from train_v8 import DEFAULT_DATA, choose_device
from v7_data import PUBLISHERS, csv_rows
from v7_student_runtime import Student
from verify_release import digest, read_json


OUTPUT = ROOT / 'experiments/v7_small_student'
SEED = 809
LAYERS = (0, 2, 4, 6, 8, 11)
EPOCHS = 2
BATCH = 64
QUOTA = 3072
LR = 2e-4
TEACHER_WEIGHT = .65
METHODS = ('baseline', 'student', 'cascade')


def initialize(student, neural):
    def copy(dst, src):
        dst.copy_(src[tuple(slice(0, size) for size in dst.shape)])

    def copy_module(dst, src):
        for key, target in dst.state_dict().items():
            copy(target, src.state_dict()[key])

    with torch.no_grad():
        embeddings = neural.bert.embeddings
        copy_module(student.words, embeddings.word_embeddings)
        copy_module(student.positions, embeddings.position_embeddings)
        copy(student.token_type, embeddings.token_type_embeddings.weight[0])
        copy_module(student.embedding_norm, embeddings.LayerNorm)
        for layer, index in zip(student.layers, LAYERS, strict=True):
            source = neural.bert.encoder.layer[index]
            for key, dest in layer.qkv.state_dict().items():
                projections = [getattr(source.attention.self, name).state_dict()[key][:384]
                               for name in ('query', 'key', 'value')]
                copy(dest, torch.cat(projections, dim=0))
            copy_module(layer.attention_output, source.attention.output.dense)
            copy_module(layer.attention_norm, source.attention.output.LayerNorm)
            copy_module(layer.up, source.intermediate.dense)
            copy_module(layer.down, source.output.dense)
            copy_module(layer.output_norm, source.output.LayerNorm)
        copy_module(student.pooler, neural.bert.pooler.dense)
        for target, value in zip(student.classifier.parameters(), neural.classifier.parameters(), strict=True):
            copy(target[0], value[1] - value[0])


def mine(model, rows, policy, device):
    titles = [row[1] for row in rows]
    scorer = SharedScorer(model, device)
    scores, hits = scorer.score(titles, use_index=False, batch_size=BATCH, v7_components=True)
    bert, svm = scores['bert'], scores['svm']
    style = model._format_scores(titles)
    intercept = model.base.mix_intercept.item()
    tiered, _ = decision(scores, hits, style, intercept, policy)
    labels = predict(bert, svm, style, hits, intercept, policy,
                     model.disagreement_transforms[0].numpy(),
                     model.disagreement_settings[0].numpy(), standard=scores['v7'])
    first = bert + policy['svm_scale'] * svm + intercept + policy['bias_delta']
    routed = style > policy['threshold']
    refine = policy['refinement']
    deeper = routed & (style > refine['threshold']) & (np.abs(first) < refine['max_margin'])
    high = bert + refine['svm_scale'] * svm + intercept + refine['bias_delta']
    signed = np.where(deeper, high, np.where(routed, first, scores['v7']))
    # A one-way flip also flips the teacher margin, with reduced confidence near the boundary.
    return np.where(labels != tiered, np.maximum(np.abs(signed) * .5, .05), signed)


def train(student, teacher, model, rows, device):
    student.to(device).train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=LR)
    generator = Random(SEED)
    targets = np.array([r[2] == 'NBC' for r in rows], dtype=np.float32)
    for epoch in range(EPOCHS):
        order = list(range(len(rows)))
        generator.shuffle(order)
        losses = []
        for start in range(0, len(rows), BATCH):
            indices = order[start:start + BATCH]
            ids, mask = model.base.neural.tokenize([rows[i][1] for i in indices])
            predictions = student(ids.to(device), mask.to(device))
            truth = torch.as_tensor(targets[indices], device=device)
            soft = torch.as_tensor(teacher[indices], dtype=torch.float32, device=device)
            loss = ((1 - TEACHER_WEIGHT) * F.binary_cross_entropy_with_logits(predictions, truth)
                    + TEACHER_WEIGHT * F.binary_cross_entropy_with_logits(predictions, (2 * soft).sigmoid()))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            if len(losses) % 128 == 0:
                print(f'Epoch {epoch + 1}/{EPOCHS}, batch {len(losses)}: loss {sum(losses)/len(losses):.4f}', flush=True)
        print(f'Epoch {epoch + 1}/{EPOCHS} complete: loss {sum(losses)/len(losses):.4f}', flush=True)
    return student.eval()


@torch.inference_mode()
def score_student(student, model, records, device):
    rows = [(r['url'], r['text'], r['label'], r.get('group', r.get('pair_id', ''))) for r in records]
    truth = np.array([row[2] == 'NBC' for row in rows], dtype=int)
    original = np.array([r['single_direction'] == 'NBC' for r in records])
    hits = [model._titles.get(row[1]) for row in rows]
    misses = np.array([hit is None for hit in hits])
    indices = np.flatnonzero(misses)
    margins = np.zeros(len(rows))
    for start in range(0, len(indices), BATCH):
        section = indices[start:start + BATCH]
        ids, mask = model.base.neural.tokenize([rows[i][1] for i in section])
        margins[section] = student(ids.to(device), mask.to(device)).cpu().numpy()
    return rows, truth, original, misses, margins


def choices(data, cutoffs):
    _, _, baseline, misses, margins = data
    small = np.where(misses, margins > 0, baseline)
    handled = misses & ((margins < -cutoffs[0]) | (margins > cutoffs[1]))
    return small, np.where(handled, small, baseline), handled


def select(data):
    _, truth, baseline, _, _ = data
    options = [float('inf'), *(log(p / (1 - p)) for p in (.55, .60, .65, *CONFIDENCE))]
    score, selected = (0, 0), (float('inf'), float('inf'))
    for cutoffs in product(options, repeat=2):
        _, cascade, handled = choices(data, cutoffs)
        gains = np.bincount(truth, weights=(cascade == truth).astype(int) - (baseline == truth), minlength=2)
        rank = int(handled.sum()), int(gains.sum())
        if min(gains) >= 0 and rank > score:
            score, selected = rank, cutoffs
    return selected


def record(name, data, cutoffs, output):
    rows, truth, baseline, misses, margins = data
    small, cascade, handled = choices(data, cutoffs)
    labels = [[PUBLISHERS[int(p)] for p in method] for method in (baseline, small, cascade)]
    with (output / f'{name}_predictions.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'group', 'index_miss', 'student_margin', 'skipped_teacher', *METHODS))
        writer.writerows((*row, int(miss), margin, int(skip), *preds)
                         for row, miss, margin, skip, preds in zip(rows, misses, margins, handled,
                                                                  zip(*labels, strict=True), strict=True))
    metrics = {method: compare(rows, preds, labels[0], None)
               for method, preds in zip(METHODS, labels, strict=True)}
    print(f'{name}: skip {handled.sum()}/{misses.sum()}, '
          f'{[(key, round(value["accuracy"]*100, 3), value["net_correct"]) for key, value in metrics.items()]}',
          flush=True)
    return {'skipped_teacher': int(handled.sum()), 'index_misses': int(misses.sum()), 'metrics': metrics}


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    receipt = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    for name, row in receipt['files'].items():
        checked(RELEASE / name, row['sha256'])
    hashes, _ = inputs(args.dataset_dir, ['train.csv'])
    cohorts = {}
    ref = read_json(DISAGREEMENT / 'directions_report.json')['cohorts']
    for split in ('threshold_tuning', 'calibration_holdout', 'audit', 'recent'):
        path, rows = read_cohort(split)
        checked(path, ref[split]['input_sha256'])
        cohorts[split] = [{**r, 'single_direction': r['candidate'] if r['baseline'] == 'FoxNews' else 'NBC'}
                          for r in rows]
    recent = RECENT.with_name(RECENT.name + '_near') / 'predictions.csv'
    recent_rows = list(csv_rows(recent, {'url', 'text', 'label', 'format', 'pair_id', 'single_direction'}))
    for kind in ('article', 'video'):
        cohorts[f'recent_{kind}'] = [r for r in recent_rows if r['format'] == kind]
    blocked = {r['group'] for r in csv_rows(DEFAULT_EXCLUDE, {'group'})}
    blocked.update(r.get('group', r.get('pair_id')) for rows in cohorts.values() for r in rows)
    titles = {r['text'] for rows in cohorts.values() for r in rows}
    exclusions = out / 'excluded_groups.csv'
    with exclusions.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('group',))
        writer.writerows((group,) for group in sorted(blocked))
    runtime = load_module(RELEASE / 'model.py', 'small_student_teacher')
    state = torch.load(RELEASE / 'model.pt', weights_only=True, mmap=True, map_location='cpu')
    model = runtime.Model().eval()
    model.load_state_dict(state, strict=True)
    model._titles = runtime.CompactTitles(model.title_index.numpy().tobytes())
    device = choose_device(torch, args.device)
    student = Student()
    checkpoint = out / 'student.pt'
    configuration = {'teacher_sha256': receipt['files']['model.pt']['sha256'], 'train_sha256': hashes['train.csv'],
                     'seed': SEED, 'epochs': EPOCHS, 'batch_size': BATCH, 'width': 384,
                     'teacher_layer_indices': LAYERS, 'teacher_weight': TEACHER_WEIGHT, 'learning_rate': LR,
                     'device': device}
    if checkpoint.exists():
        saved = read_json(out / 'training.json')
        if any(saved[key] != value for key, value in configuration.items() if key != 'teacher_layer_indices'):
            raise ValueError('Student checkpoint configuration changed')
        student.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'), strict=True)
        student.to(device).eval()
        configuration = saved
    else:
        print('Sampling the frozen training data', flush=True)
        rows = [r for r in sample_pool(args.dataset_dir / 'train.csv', exclusions, QUOTA, SEED)
                if r[1] not in titles]
        initialize(student, model.base.neural)
        print(f'Getting teacher margins for {len(rows):,} titles on {device}', flush=True)
        margins = mine(model, rows, receipt['policy'], device)
        sample_path = out / 'training_samples.csv'
        with sample_path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(('url', 'text', 'label', 'format', 'group', 'teacher_margin'))
            writer.writerows((*row, float(margin)) for row, margin in zip(rows, margins, strict=True))
        model.base.neural.to('cpu')
        train(student, margins, model, rows, device)
        configuration.update({'samples_sha256': digest(sample_path),
                              'sample_counts': dict(Counter(f'{r[2]}:{r[3]}' for r in rows))})
        save_json(out / 'training.json', configuration)
        torch.save(student.to('cpu').state_dict(), checkpoint.with_suffix('.tmp'))
        checkpoint.with_suffix('.tmp').replace(checkpoint)
        student.to(device).eval()
    tuning = score_student(student, model, cohorts['threshold_tuning'], device)
    cutoffs = select(tuning)
    thresholds = [None if not np.isfinite(x) else float(1 / (1 + np.exp(-x))) for x in cutoffs]
    print(f'Frozen cascade confidence thresholds: {thresholds}', flush=True)
    results = {}
    for name, rows in cohorts.items():
        data = tuning if name == 'threshold_tuning' else score_student(student, model, rows, device)
        results[name] = record(name, data, cutoffs, out)
    save_json(out / 'scores.json', {'training': configuration, 'confidence': dict(zip(PUBLISHERS, thresholds)),
                                 'results': results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    run(parser.parse_args())
