"""Route disagreements between original BERT and the single-direction package."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from evaluate_v7_recent_stratified import OUTPUT as RECENT
from finetune_v7_hard import SharedScorer
from probe_v7_disagreement import (
    THRESHOLDS, apply_thresholds, features, fit, predict_probabilities, select_thresholds,
)
from probe_v7_function_words import DISAGREEMENT, RELEASE, SPLITS
from probe_v7_tail_ensemble import predict
from train_v7 import ROOT, checked, compare, load_module, save_json
from train_v8 import choose_device
from v7_data import PUBLISHERS, csv_rows
from verify_release import digest, read_json


OUTPUT = ROOT / 'experiments/v7_original_bert_routing'
ONE_WAY_OUTPUT = ROOT / 'experiments/v7_original_bert_fox_to_nbc'
ROW_FIELDS = ('url', 'text', 'label', 'group')
INPUT_FIELDS = {'bert', 'svm', 'format', 'abs_tiered_margin', 'baseline', 'candidate'}
FEATURES = ('bert_margin', 'svm_margin', 'format_margin', 'abs_tiered_margin',
            'single_direction_flipped', 'words')


def prepare(rows, bert, svm, style, abs_tiered, base, tiered, hits):
    eligible = np.array([hit is None for hit in hits]) & (base != (bert > 0))
    bert_only = np.array([hit == 'NBC' if hit is not None else b > 0
                          for hit, b in zip(hits, bert, strict=True)])
    truth = np.array([PUBLISHERS.index(row[2]) for row in rows])
    length = [len(row[1].split()) for row in rows]
    values = np.column_stack((bert, svm, style, abs_tiered, base != tiered, length))
    return rows, values, eligible, base, truth, bert_only, hits


def load_cached(path, index):
    raw = list(csv_rows(path, set(ROW_FIELDS) | INPUT_FIELDS))
    rows = [tuple(row[key] for key in ROW_FIELDS) for row in raw]
    hits = [index.get(row[1]) for row in rows]
    bert, svm, style, margin = [np.array([float(r[key]) for r in raw])
                                for key in ('bert', 'svm', 'format', 'abs_tiered_margin')]
    base = np.array([(r['candidate'] if r['baseline'] == 'FoxNews' else 'NBC') == 'NBC' for r in raw])
    tiered = np.array([r['baseline'] == 'NBC' for r in raw])
    return prepare(rows, bert, svm, style, margin, base, tiered, hits)


def load_recent(path, scorer, model, policy):
    raw = list(csv_rows(path, {'url', 'text', 'label', 'pair_id', 'format', 'single_direction'}))
    rows = [(r['url'], r['text'], r['label'], r['pair_id']) for r in raw]
    titles = [r[1] for r in rows]
    margins, hits = scorer.score(titles, use_index=True, batch_size=64, v7_components=True)
    style = model._format_scores(titles)
    intercept = model.base.mix_intercept.item()
    transform = model.disagreement_transforms[0].numpy()
    settings = model.disagreement_settings[0].numpy()
    bert, svm = margins['bert'], margins['svm']
    base = predict(bert, svm, style, hits, intercept, policy, transform, settings, standard=margins['v7'])
    if not np.array_equal(base, [r['single_direction'] == 'NBC' for r in raw]):
        raise ValueError(f'{path}: baseline differs from the verified recent predictions')
    # Disabling the single-direction correction recovers the tiered prediction.
    tiered = predict(bert, svm, style, hits, intercept, policy, transform, [settings[0], np.inf],
                     standard=margins['v7'])
    margin = features(bert, svm, style, intercept, policy)[:, -1]
    return prepare(rows, bert, svm, style, margin, base, tiered, hits), [r['format'] for r in raw]


def record(split, path, data, probability, thresholds, output, formats=None):
    rows, values, eligible, base, truth, bert, hits = data
    candidate = apply_thresholds(probability, eligible, base, thresholds)
    old, raw, new = [[PUBLISHERS[int(value)] for value in decisions]
                     for decisions in (base, bert, candidate)]
    selected = base != candidate
    if not np.array_equal(candidate[selected], bert[selected]):
        raise ValueError('Routing switched to a prediction other than original BERT')
    with (output / f'{split}_predictions.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow((*ROW_FIELDS, 'format', 'index_hit', *FEATURES, 'eligible',
                         'routing_probability', 'routed', 'single_direction', 'original_bert', 'routed_model'))
        for i, row in enumerate(rows):
            writer.writerow((*row, formats[i] if formats else '', hits[i] or '', *values[i], int(eligible[i]),
                             probability[i] if eligible[i] else '', int(selected[i]), old[i], raw[i], new[i]))
    result = {
        'input_sha256': digest(path), 'eligible': int(eligible.sum()), 'routed': int(selected.sum()),
        'single_direction': compare(rows, old, old, None),
        'original_bert': compare(rows, raw, old, None),
        'routed_model': compare(rows, new, old, None),
        'routing_directions': {PUBLISHERS[source]: {
            'eligible': int(np.sum(eligible & (base == source))),
            'routed': int(np.sum(selected & (base == source))),
            'corrected': int(np.sum(selected & (base == source) & (candidate == truth))),
            'new_errors': int(np.sum(selected & (base == source) & (candidate != truth))),
        } for source in (0, 1)},
    }
    if formats:
        result['by_format'] = {}
        for kind in sorted(set(formats)):
            indices = [i for i, fmt in enumerate(formats) if fmt == kind]
            labels = [rows[i] for i in indices]
            old_subset, raw_subset, new_subset = [[preds[i] for i in indices] for preds in (old, raw, new)]
            result['by_format'][kind] = {
                'routed': sum(bool(selected[i]) for i in indices),
                'single_direction': compare(labels, old_subset, old_subset, None),
                'original_bert': compare(labels, raw_subset, old_subset, None),
                'routed_model': compare(labels, new_subset, old_subset, None),
            }
    outcome = result['routed_model']
    print(f'{split}: {result["routed"]} routed, {outcome["accuracy"]:.2%}, '
          f'net {outcome["net_correct"]:+d}', flush=True)
    return result


def select_fox_to_nbc_threshold(probability, eligible, base, truth):
    best_rank, selected = (0, 0), None
    trials = []
    for threshold in THRESHOLDS:
        prediction = apply_thresholds(probability, eligible, base, (threshold, None))
        changed = prediction != base
        corrected = int(np.sum(changed & (prediction == truth)))
        new_errors = int(np.sum(changed & (prediction != truth)))
        rank = (corrected - new_errors, -new_errors)
        trials.append({'threshold': threshold, 'corrected': corrected, 'new_errors': new_errors,
                       'net_correct': rank[0]})
        if rank > best_rank:
            best_rank, selected = rank, threshold
    return (selected, None), trials


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    for name, info in receipt['files'].items():
        checked(RELEASE / name, info['sha256'])
    runtime = load_module(RELEASE / 'model.py', 'original_bert_routing_reference')
    state = torch.load(RELEASE / 'model.pt', weights_only=True, mmap=True, map_location='cpu')
    model = runtime.Model().eval()
    model.load_state_dict(state, strict=True)
    index = runtime.CompactTitles(model.title_index.numpy().tobytes())
    model._titles = index
    del state
    checkpoints = read_json(DISAGREEMENT / 'directions_report.json')['cohorts']
    files = {name: DISAGREEMENT / f'{name}_predictions.csv' for name in ('fit', *SPLITS)}
    for split in SPLITS:
        checked(files[split], checkpoints[split]['input_sha256'])
    training = load_cached(files['fit'], index)
    tuning = load_cached(files['threshold_tuning'], index)
    if {row[3] for row in training[0]} & {row[3] for row in tuning[0]}:
        raise ValueError('Routing fit and threshold groups overlap')
    _, values, eligible, base, truth, *_ = training
    estimators = fit(values, eligible, base, truth, np.ones(len(truth), dtype=bool))
    _, values, eligible, base, truth, *_ = tuning
    probability = predict_probabilities(estimators, values, eligible, base)
    if args.fox_to_nbc_only:
        thresholds, trials = select_fox_to_nbc_threshold(probability, eligible, base, truth)
    else:
        thresholds = select_thresholds(probability, eligible, base, truth)
        trials = None
    print(f'Frozen thresholds for Fox-to-NBC and NBC-to-Fox: {thresholds}', flush=True)
    report = {
        'baseline_sha256': receipt['files']['model.pt']['sha256'], 'features': FEATURES,
        'fox_to_nbc_only': args.fox_to_nbc_only, 'threshold_trials': trials,
        'thresholds_by_single_direction_prediction': dict(zip(PUBLISHERS, thresholds, strict=True)),
        'fit_sha256': digest(files['fit']),
        'fit_disagreements': int(training[2].sum()),
        'models': {name: {'mean': estimator[0].mean_.tolist(), 'scale': estimator[0].scale_.tolist(),
                          'coef': estimator[1].coef_[0].tolist(), 'intercept': estimator[1].intercept_.item()}
                   for name, estimator in zip(PUBLISHERS, estimators, strict=True)},
        'results': {},
    }
    for split in SPLITS:
        data = tuning if split == 'threshold_tuning' else load_cached(files[split], index)
        p = predict_probabilities(estimators, data[1], data[2], data[3])
        result = record(split, files[split], data, p, thresholds, args.output)
        if result['single_direction']['correct'] != checkpoints[split]['fox_to_nbc']['correct']:
            raise ValueError(f'{split}: baseline correct count differs from the verified package')
        report['results'][split] = result
    scorer = SharedScorer(model, choose_device(torch, args.device))
    for split, folder in (('recent_strict', RECENT), ('recent_near', RECENT.with_name(RECENT.name + '_near'))):
        path = folder / 'predictions.csv'
        data, formats = load_recent(path, scorer, model, receipt['policy'])
        p = predict_probabilities(estimators, data[1], data[2], data[3])
        report['results'][split] = record(split, path, data, p, thresholds, args.output, formats=formats)
    save_json(args.output / 'report.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--fox-to-nbc-only', action='store_true')
    args = parser.parse_args()
    if args.output is None:
        args.output = ONE_WAY_OUTPUT if args.fox_to_nbc_only else OUTPUT
    run(args)
