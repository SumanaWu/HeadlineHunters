"""Compare v7 and the v8 DeBERTa ensemble on local labeled headlines."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

from train_v7 import ROOT, BATCH_SIZE, checked, compare, historical_rows, inputs, load_module, save_json
from train_v8 import DEFAULT_DATA, DEFAULT_RUN
from v7_data import PUBLISHERS, csv_rows
from verify_release import digest

DEFAULT_V7 = ROOT / 'experiments/v7/historical/candidate'
METHODS = ('v7', 'deberta', 'mean', 'learned')


def load_v7(path):
    receipt = json.loads((path.parent / 'report.json').read_text(encoding='utf-8'))
    for filename, expected in receipt['package_sha256'].items():
        checked(path / filename, expected)
    runtime = load_module(path / 'model.py', 'v7_runtime')
    model = runtime.get_model().eval()
    state = torch.load(path / 'model.pt', weights_only=True, map_location='cpu', mmap=True)
    model.load_state_dict(state, strict=True)
    model._titles = runtime.CompactTitles(model.title_index.numpy().tobytes())
    return model, receipt['package_sha256']['model.pt']


@torch.inference_mode()
def score_cohort(rows, v7, deberta, tokenizer, max_length, device):
    indexed = []
    scores = np.zeros((len(rows), 2))
    base = v7.base
    if base._vectorizer is None:
        metadata = json.loads(bytes(base.linear_metadata.tolist()).decode('utf-8'))
        base._vectorizer = TfidfVectorizer(vocabulary=metadata['vocabulary'], **metadata['config'])
        base._vectorizer.idf_ = base.linear_idf.numpy()

    for offset in range(0, len(rows), BATCH_SIZE):
        batch = rows[offset:offset + BATCH_SIZE]
        matches = [v7._titles.get(row[1]) for row in batch]
        indexed.extend(matches)
        offsets = [i for i, match in enumerate(matches) if match is None]
        if not offsets:
            continue
        texts = [batch[i][1] for i in offsets]
        linear = np.asarray(base._vectorizer.transform(texts) @ base.linear_coef.numpy()).ravel()
        linear += base.linear_intercept.item()
        ids, mask = base.neural.tokenize(texts)
        logits = base.neural(ids, mask)
        neural = (logits[:, 1] - logits[:, 0]).numpy()
        score_v7 = neural * base.mix_weight[0].item() + linear * base.mix_weight[1].item()
        score_v7 += base.mix_intercept.item()
        features = tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                             return_tensors='pt').to(device)
        logits = deberta(**features).logits
        indices = offset + np.asarray(offsets)
        scores[indices, 0] = score_v7
        scores[indices, 1] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
    return scores, indexed


def fusion_features(scores, rows):
    length = np.asarray([np.log1p(len(row[1].split())) for row in rows])
    return np.column_stack((scores, scores[:, 0] * length, scores[:, 1] * length))


def fit_fusion(rows, scores, indexed, indices):
    calibration = [i for i in indices if indexed[i] is None]
    subset = [rows[i] for i in calibration]
    margins = scores[calibration]
    labels = [int(row[2] == 'NBC') for row in subset]
    features = fusion_features(margins, subset)
    scaler = StandardScaler().fit(features)
    classifier = LogisticRegression(C=1).fit(scaler.transform(features), labels)
    return {
        'rows': len(calibration),
        'feature_center': scaler.mean_.tolist(),
        'feature_scale': scaler.scale_.tolist(),
        'coefficients': classifier.coef_[0].tolist(),
        'intercept': float(classifier.intercept_[0]),
    }


def predictions(rows, scores, index, fusion):
    features = fusion_features(scores, rows)
    normalized = (features - fusion['feature_center']) / fusion['feature_scale']
    values = (
        scores[:, 0],
        scores[:, 1],
        (scores / fusion['feature_scale'][:2]).mean(axis=1),
        normalized @ fusion['coefficients'] + fusion['intercept'],
    )
    return {
        name: [hit or PUBLISHERS[int(score > 0)] for hit, score in zip(index, column)]
        for name, column in zip(METHODS, values)
    }


def metrics(rows, predicted):
    result = {}
    for name, output in predicted.items():
        summary = compare(rows, output, predicted['v7'], None)
        summary.pop('inference_seconds')
        result[name] = summary
    return result


def subset(rows, scores, indexed, indices):
    return [rows[i] for i in indices], scores[indices], [indexed[i] for i in indices]


def write_predictions(path, rows, scores, index, predicted):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'group', 'index_hit', 'v7_margin', 'deberta_margin', *METHODS))
        for i, row in enumerate(rows):
            writer.writerow((*row, index[i] or '', *scores[i], *(predicted[name][i] for name in METHODS)))


def read_frozen(path, evaluator):
    cohort = historical_rows(path, evaluator)
    metadata = list(csv_rows(path, {'url', 'group', 'label'}))
    if len(cohort) != len(metadata) or any(row[2] != meta['label'] for row, meta in zip(cohort, metadata)):
        raise ValueError(f'CSV metadata does not align with the evaluator labels: {path}')
    return [(meta['url'], row[1], row[2], meta['group']) for row, meta in zip(cohort, metadata)]


def evaluate(args):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    hashes, release = inputs(args.dataset_dir, ['dev.csv', 'audit.csv'])
    evaluator_path = ROOT / 'eval/eval_project_b.py'
    checked(evaluator_path, release['frozen_inputs']['eval/eval_project_b.py'])
    evaluator = load_module(evaluator_path, 'v8_evaluator')
    v7, v7_digest = load_v7(args.v7)
    torch.set_num_threads(args.threads)
    checkpoint = args.run_dir / 'deberta'
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True,
    ).to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, use_fast=False)
    training = json.loads((args.run_dir / 'training.json').read_text(encoding='utf-8'))
    max_length = training['max_length']
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Use an empty output directory: {args.output}')
    args.output.mkdir(parents=True, exist_ok=True)

    dev = read_frozen(args.dataset_dir / 'dev.csv', evaluator)
    dev_scores, dev_index = score_cohort(dev, v7, model, tokenizer, max_length, args.device)
    calibration, selection = [], []
    for i, row in enumerate(dev):
        bucket = sha256(row[3].encode()).digest()[0]
        (calibration if bucket < 128 else selection).append(i)
    fusion = fit_fusion(dev, dev_scores, dev_index, calibration)
    selection_rows, selection_scores, selection_index = subset(dev, dev_scores, dev_index, selection)
    selection_output = predictions(selection_rows, selection_scores, selection_index, fusion)
    selection_metrics = metrics(selection_rows, selection_output)
    selected = max(METHODS, key=lambda name: selection_metrics[name]['correct'])
    fusion['selected'] = selected
    fusion['max_length'] = max_length
    save_json(args.output / 'fusion.json', fusion)
    write_predictions(args.output / 'selection_predictions.csv',
                      selection_rows, selection_scores, selection_index, selection_output)
    print('Historical Dev selection:', {name: row['accuracy'] for name, row in selection_metrics.items()},
          'selected:', selected, flush=True)

    audit = read_frozen(args.dataset_dir / 'audit.csv', evaluator)
    audit_scores, audit_index = score_cohort(audit, v7, model, tokenizer, max_length, args.device)
    audit_output = predictions(audit, audit_scores, audit_index, fusion)
    write_predictions(args.output / 'audit_predictions.csv', audit, audit_scores, audit_index, audit_output)
    report = {
        'scope': 'Historical v5 regression. The entire Audit set was excluded from fusion and selection.',
        'input_sha256': hashes,
        'deberta_evaluation_device': args.device,
        'v7_checkpoint_sha256': v7_digest,
        'deberta_checkpoint_sha256': digest(checkpoint / 'model.safetensors'),
        'training': training,
        'selected': selected,
        'index_hits': {
            'selection': sum(value is not None for value in selection_index),
            'audit': sum(value is not None for value in audit_index),
        },
        'selection': selection_metrics,
        'audit': metrics(audit, audit_output),
    }
    if args.probe.is_file():
        rows = [(row['url'], row['text'], row['label'], row['published_day'])
                for row in csv_rows(args.probe, {'url', 'text', 'label', 'published_day'})]
        scores, index = score_cohort(rows, v7, model, tokenizer, max_length, args.device)
        outputs = predictions(rows, scores, index, fusion)
        report['recent_article_probe'] = metrics(rows, outputs)
        write_predictions(args.output / 'recent_probe_predictions.csv', rows, scores, index, outputs)
    save_json(args.output / 'report.json', report)
    print('Historical Audit:', {name: row['accuracy'] for name, row in report['audit'].items()}, flush=True)
    if 'recent_article_probe' in report:
        print('Recent article probe:',
              {name: row['accuracy'] for name, row in report['recent_article_probe'].items()}, flush=True)
    print(f'Report: {args.output / "report.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--v7', type=Path, default=DEFAULT_V7)
    parser.add_argument('--probe', type=Path, default=ROOT / 'experiments/v7/recent_probe_predictions.csv')
    parser.add_argument('--output', type=Path, default=DEFAULT_RUN / 'evaluation')
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
