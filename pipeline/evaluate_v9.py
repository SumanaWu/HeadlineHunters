"""Train a character model and evaluate Fox-recall-constrained v9 fusion."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import torch

from evaluate_v8 import DEFAULT_V7, load_v7, read_frozen, score_cohort
from train_v7 import ROOT, checked, compare, inputs, load_module, save_json
from train_v8 import DEFAULT_DATA
from v7_data import PUBLISHERS, csv_rows, news_format
from verify_release import digest

DEFAULT_RUN = ROOT / 'experiments/v9'
BASELINE = 'v7'
METHODS = (BASELINE, 'deberta', 'character', 'unconstrained', 'guarded')


def train_character_model(training_file):
    samples = list(csv_rows(training_file, {'text', 'label'}))
    model = make_pipeline(
        TfidfVectorizer(analyzer='char', ngram_range=(3, 5), sublinear_tf=True, min_df=3,
                        max_features=160000, dtype=np.float32),
        LinearSVC(C=0.75, random_state=49),
    )
    model.fit([row['text'] for row in samples], [int(row['label'] == 'NBC') for row in samples])
    return model


def features(rows, margins):
    lengths = np.asarray([np.log1p(len(row[1].split())) for row in rows])
    return np.column_stack((margins, margins * lengths[:, None]))


def fit_blend(rows, scores, indexed, calibration):
    chosen = [i for i in calibration if indexed[i] is None]
    x = features([rows[i] for i in chosen], scores[chosen])
    target = [int(rows[i][2] == 'NBC') for i in chosen]
    fitted = make_pipeline(StandardScaler(), LogisticRegression(C=0.5))
    fitted.fit(x, target)
    scale, classifier = fitted.steps[0][1], fitted.steps[1][1]
    return {'center': scale.mean_.tolist(), 'scale': scale.scale_.tolist(),
            'coefficients': classifier.coef_[0].tolist(), 'intercept': float(classifier.intercept_[0])}


def blend_margin(rows, scores, fusion):
    return ((features(rows, scores) - fusion['center']) / fusion['scale']
            @ fusion['coefficients'] + fusion['intercept'])


def group_splits(rows):
    fit, select = [], []
    for i, row in enumerate(rows):
        bucket = sha256(('v9:' + row[3]).encode()).digest()[0]
        (fit if bucket < 128 else select).append(i)
    return fit, select


def guarded_predictions(baseline, fused, indexed, fox_to_nbc, nbc_to_fox):
    baseline = np.asarray(baseline, dtype=bool)
    flip_to_nbc = np.zeros(len(baseline), dtype=bool)
    flip_to_fox = flip_to_nbc.copy()
    if fox_to_nbc is not None:
        flip_to_nbc = ~baseline & (fused > fox_to_nbc)
    if nbc_to_fox is not None:
        flip_to_fox = baseline & (fused < -nbc_to_fox)
    misses = np.fromiter((item is None for item in indexed), dtype=bool)
    return (baseline | (flip_to_nbc & misses)) & ~(flip_to_fox & misses)


def choose_guard(rows, baseline, fused, indexed, indices):
    baseline = np.asarray(baseline, dtype=bool)[indices]
    fused = fused[indices]
    indexed = [indexed[i] for i in indices]
    target = np.asarray([rows[i][2] == 'NBC' for i in indices])
    base_fox = np.count_nonzero(~baseline & ~target)
    base_nbc = np.count_nonzero(baseline & target)
    base_correct = np.count_nonzero(baseline == target)
    best = (base_correct, 0, base_fox, base_nbc)
    choice = {'fox_to_nbc': None, 'nbc_to_fox': None}
    # Test separate promotion thresholds in logits. None disables that direction.
    options = (None, 0., 0.25, 0.5, 0.75, 1., 1.5, 2., 3.)
    for fox_to_nbc in options:
        for nbc_to_fox in options:
            predicted = guarded_predictions(baseline, fused, indexed, fox_to_nbc, nbc_to_fox)
            fox = np.count_nonzero(~predicted & ~target)
            nbc = np.count_nonzero(predicted & target)
            if fox < base_fox or nbc < base_nbc:
                continue
            rank = (fox + nbc, -np.count_nonzero(predicted != baseline), fox, nbc)
            if rank > best:
                best = rank
                choice = {'fox_to_nbc': fox_to_nbc, 'nbc_to_fox': nbc_to_fox}
    return choice


def predict(rows, scores, indexed, fusion, guard):
    blended = blend_margin(rows, scores, fusion)
    chosen = {'v7': scores[:, 0] > 0, 'deberta': scores[:, 1] > 0,
              'character': scores[:, 2] > 0, 'unconstrained': blended > 0}
    baseline = [value == 'NBC' if value is not None else pred for value, pred in zip(indexed, chosen['v7'])]
    chosen['guarded'] = guarded_predictions(baseline, blended, indexed, **guard)
    return {name: [hit or PUBLISHERS[int(value)] for hit, value in zip(indexed, binary)]
            for name, binary in chosen.items()}


def record(rows, scores, indexed, fusion, guard, path):
    output = predict(rows, scores, indexed, fusion, guard)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'group', 'index_hit',
                         'v7_margin', 'deberta_margin', 'char_margin', *METHODS))
        for i, row in enumerate(rows):
            writer.writerow((*row, indexed[i] or '', *scores[i], *(output[name][i] for name in METHODS)))
    result = {}
    for name, predictions in output.items():
        summary = compare(rows, predictions, output[BASELINE], None)
        summary.pop('inference_seconds')
        result[name] = summary
    return result


def run(args):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    hashes, release = inputs(args.dataset_dir, ['calibration.csv', 'dev.csv', 'audit.csv'])
    training = json.loads((args.run_dir / 'training.json').read_text(encoding='utf-8'))
    if 'steps_completed' not in training:
        raise ValueError('Training is incomplete')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Use an empty output directory: {args.output}')
    args.output.mkdir(parents=True, exist_ok=True)
    evaluator_path = ROOT / 'eval/eval_project_b.py'
    checked(evaluator_path, release['frozen_inputs']['eval/eval_project_b.py'])
    evaluator = load_module(evaluator_path, 'v9_evaluator')
    v7, v7_hash = load_v7(args.v7)
    torch.set_num_threads(args.threads)
    weights = args.run_dir / 'deberta'
    model = AutoModelForSequenceClassification.from_pretrained(weights, local_files_only=True).to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True, use_fast=False)
    char_model = train_character_model(args.run_dir / 'train_samples.csv')
    joblib.dump(char_model, args.output / 'character.joblib')
    max_length = training['max_length']

    def score(rows):
        margins, hits = score_cohort(rows, v7, model, tokenizer, max_length, args.device)
        letters = char_model.decision_function([row[1] for row in rows])
        return np.column_stack((margins, letters)), hits

    print('Fitting fusion on pinned calibration data', flush=True)
    calib = read_frozen(args.dataset_dir / 'calibration.csv', evaluator)
    calib_scores, calib_index = score(calib)
    fitting, selecting = group_splits(calib)
    blend = fit_blend(calib, calib_scores, calib_index, fitting)
    fused = blend_margin(calib, calib_scores, blend)
    baseline = [value == 'NBC' if value is not None else score > 0
                for value, score in zip(calib_index, calib_scores[:, 0])]
    guard = choose_guard(calib, baseline, fused, calib_index, selecting)
    policy = {'fusion': blend, 'guard': guard, 'selected': 'guarded' if any(v is not None for v in guard.values())
              else BASELINE, 'max_length': max_length}
    save_json(args.output / 'fusion.json', policy)
    print('Locked thresholds:', guard, flush=True)

    report = {'training': training, 'input_sha256': hashes, 'v7_checkpoint_sha256': v7_hash,
              'deberta_checkpoint_sha256': digest(weights / 'model.safetensors'), 'policy': policy,
              'character_checkpoint_sha256': digest(args.output / 'character.joblib'),
              'deberta_evaluation_device': args.device, 'selection_fit_rows': len(fitting)}
    report['selection'] = record([calib[i] for i in selecting], calib_scores[selecting],
                                 [calib_index[i] for i in selecting], blend, guard,
                                 args.output / 'selection_predictions.csv')
    for name in ('dev', 'audit', 'recent'):
        if name == 'recent':
            if not args.probe.is_file():
                continue
            rows = [(row['url'], row['text'], row['label'], row['published_day'])
                    for row in csv_rows(args.probe, {'url', 'text', 'label', 'published_day'})]
        else:
            rows = read_frozen(args.dataset_dir / f'{name}.csv', evaluator)
            if name == 'dev':
                report['dev_source_format_counts'] = dict(Counter(
                    f'{row[2]}:{news_format(row[0])}' for row in rows))
        scores, indexed = score(rows)
        report[name] = record(rows, scores, indexed, blend, guard, args.output / f'{name}_predictions.csv')
        print(name, {method: round(metrics['accuracy'] * 100, 4)
                     for method, metrics in report[name].items()}, flush=True)
    save_json(args.output / 'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--output', type=Path, default=DEFAULT_RUN / 'evaluation')
    parser.add_argument('--v7', type=Path, default=DEFAULT_V7)
    parser.add_argument('--probe', type=Path, default=ROOT / 'experiments/v7/recent_probe_predictions.csv')
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=6)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
