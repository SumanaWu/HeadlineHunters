"""Build and verify the three-file v7 format-gated Project B candidate."""

import argparse
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import zlib

import joblib
import numpy as np
import torch

from train_v7 import ROOT, checked, load_module, save_json
from verify_release import digest, read_json

RUN = ROOT / 'experiments/v7_format_gate'
V7 = ROOT / 'experiments/v7/historical/candidate'
OUTPUT = ROOT / 'submission/v7_format_gate'


def disagreement_thresholds(report, fox_to_nbc_only):
    thresholds = report['thresholds'].copy()
    if fox_to_nbc_only:
        thresholds['NBC'] = None
    return thresholds


def disagreement_parameters(path, tiered_run, tiered_report, fox_to_nbc_only):
    report = read_json(path / 'report.json')
    if report['model_sha256'] != tiered_report['v7_sha256']:
        raise ValueError('The disagreement experiment used a different v7 checkpoint')
    if report['features'] != ['bert', 'svm', 'format', 'abs_bert', 'abs_svm', 'abs_tiered_margin']:
        raise ValueError('Unexpected disagreement features')
    for split, expected in report['input_sha256'].items():
        checked(tiered_run / f'{split}_predictions.csv', expected)
    transforms = []
    settings = []
    thresholds = disagreement_thresholds(report, fox_to_nbc_only)
    for publisher in ('FoxNews', 'NBC'):
        model = report['models'][publisher]
        threshold = thresholds[publisher]
        logit = float('inf') if threshold is None else np.log(threshold / (1 - threshold))
        transforms.append([model['mean'], model['scale'], model['coef']])
        settings.append([model['intercept'], logit])
    return {
        'disagreement_transforms': torch.tensor(transforms, dtype=torch.float64),
        'disagreement_settings': torch.tensor(settings, dtype=torch.float64),
    }


def build(args):
    destination = args.output.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    report = read_json(args.run / 'report.json')
    policy = report['policy']
    if policy['threshold'] is None:
        raise ValueError('The chosen policy is the original v7')
    receipt = read_json(args.v7.parent / 'report.json')
    for name, expected in receipt['package_sha256'].items():
        checked(args.v7 / name, expected)
    if receipt['package_sha256']['model.pt'] != report['v7_sha256']:
        raise ValueError('This v7 checkpoint differs from the evaluated baseline')
    classifier_path = args.run / 'format.joblib'
    checked(classifier_path, report['format_model_sha256'])
    router = joblib.load(classifier_path)
    features, classifier = [step[1] for step in router.steps]
    specifications = []
    extra = {}
    split = 0
    for number, (_, vectorizer) in enumerate(features.transformer_list):
        width = len(vectorizer.vocabulary_)
        specifications.append({
            'vocabulary': {name: int(i) for name, i in vectorizer.vocabulary_.items()},
            'config': {key: getattr(vectorizer, key) for key in
                       ('analyzer', 'ngram_range', 'sublinear_tf', 'lowercase', 'norm', 'use_idf')},
        })
        extra[f'format_idf_{number}'] = torch.from_numpy(vectorizer.idf_.copy())
        extra[f'format_coef_{number}'] = torch.from_numpy(classifier.coef_[0, split:split + width].copy())
        split += width
    if split != classifier.coef_.shape[1]:
        raise ValueError('Vectorizer width differs from the format classifier')
    metadata = json.dumps(specifications, ensure_ascii=False, separators=(',', ':')).encode()
    extra['format_metadata'] = torch.frombuffer(bytearray(zlib.compress(metadata)), dtype=torch.uint8)
    extra['format_intercept'] = torch.from_numpy(classifier.intercept_.copy())
    parameters = [policy[key] for key in ('threshold', 'svm_scale', 'bias_delta')]
    if 'refinement' in policy:
        refinement = policy['refinement']
        parameters.extend(refinement[key] for key in ('threshold', 'svm_scale', 'bias_delta'))
        parameters.append(float('inf') if refinement['max_margin'] is None else refinement['max_margin'])
    extra['format_policy'] = torch.tensor(parameters, dtype=torch.float64)
    if args.disagreement_run:
        extra.update(disagreement_parameters(args.disagreement_run, args.run, report, args.fox_to_nbc_only))
    source = (args.v7 / 'model.py').read_text(encoding='utf-8')
    runtime = Path(__file__).with_name('v7_format_submission_runtime.py').read_text(encoding='utf-8')
    shapes = '\n'.join(f'    {name!r}: ({tuple(tensor.shape)!r}, {tensor.dtype}),'
                       for name, tensor in extra.items())
    base_state = torch.load(args.v7 / 'model.pt', weights_only=True, map_location='cpu', mmap=True)
    with TemporaryDirectory(dir=destination.parent) as storage:
        stage = Path(storage) / 'package'
        stage.mkdir()
        (stage / 'model.py').write_text(
            f'{source}\n\n{runtime}\n\nModel = build_format_gate(Model, CompactTitles, {{\n{shapes}\n}})\n',
            encoding='utf-8',
        )
        shutil.copyfile(args.v7 / 'preprocess.py', stage / 'preprocess.py')
        torch.save({**base_state, **extra}, stage / 'model.pt')
        stage.rename(destination)
    print(f'Exported {destination}', flush=True)


def verify(args):
    folder = args.output.resolve()
    report = read_json(args.run / 'report.json')
    evaluator = load_module(ROOT / 'eval/eval_project_b.py', 'course_v7_format_evaluator')
    code = evaluator._dynamic_import(str(folder / 'model.py'), 'submission_v7_format')
    preprocessing = evaluator._dynamic_import(str(folder / 'preprocess.py'), 'submission_v7_format_preprocess')
    model = evaluator._load_checkpoint(evaluator._instantiate_model(code), str(folder / 'model.pt'))
    assert model.predict([]) == []
    predictions_dir = args.disagreement_run or args.run
    splits = ('recent', 'audit')
    format_column = 'format_score'
    receipt = {'policy': report['policy']}
    if args.disagreement_run:
        parameters = disagreement_parameters(args.disagreement_run, args.run, report, args.fox_to_nbc_only)
        for name, expected in parameters.items():
            torch.testing.assert_close(getattr(model, name), expected, rtol=0., atol=0.)
        splits = ('recent', 'calibration_holdout', 'audit')
        format_column = 'format'
        receipt['disagreement_thresholds'] = disagreement_thresholds(
            read_json(predictions_dir / 'report.json'), args.fox_to_nbc_only,
        )
    checked(args.dataset_dir / 'audit.csv', report['input_sha256']['audit.csv'])
    labels, masked = evaluator._hide_answers(str(args.dataset_dir / 'audit.csv'))
    try:
        official_texts, _ = preprocessing.prepare_data(masked)
    finally:
        Path(masked).unlink()
    results = {}
    for split in splits:
        with (predictions_dir / f'{split}_predictions.csv').open(encoding='utf-8', newline='') as handle:
            rows = list(csv.DictReader(handle))
        titles = [row['text'] for row in rows]
        targets = [row['label'] for row in rows]
        if split == 'audit' and (titles != official_texts or targets != labels):
            raise ValueError('Audit rows differ from the course preprocessing')
        margins = model._format_scores(titles)
        measured = np.array([float(row[format_column]) for row in rows])
        np.testing.assert_allclose(margins, measured, atol=1e-10, rtol=1e-10)
        predictions, total, average = evaluator._predict_in_batches(model, titles)
        expected = [row['baseline'] if args.fox_to_nbc_only and row['baseline'] == 'NBC'
                    else row['candidate'] for row in rows]
        if predictions != expected:
            errors = [(i, a, b) for i, (a, b) in enumerate(zip(predictions, expected)) if a != b]
            raise ValueError(f'{split} predictions differ: {len(errors)}, first differences {errors[:5]}')
        results[split] = {'rows': len(rows), 'accuracy': evaluator.accuracy_robust(predictions, targets),
                          'seconds_cpu': total, 'average_ms_cpu': average, 'changed_vs_reference': 0}
        print(split, results[split], flush=True)
    files = {path.name: {'bytes': path.stat().st_size, 'sha256': digest(path)}
             for path in sorted(folder.iterdir()) if path.is_file()}
    filename = ('fox_to_nbc_submission_verification.json' if args.fox_to_nbc_only
                else 'submission_verification.json')
    save_json(predictions_dir / filename, {**receipt, 'files': files, 'results': results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'verify'))
    parser.add_argument('--v7', type=Path, default=V7)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--disagreement-run', type=Path)
    parser.add_argument('--fox-to-nbc-only', action='store_true', help='Disable NBC-to-Fox flips')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--dataset-dir', type=Path, default=ROOT / 'data/v5')
    args = parser.parse_args()
    if args.fox_to_nbc_only and not args.disagreement_run:
        parser.error('--fox-to-nbc-only requires --disagreement-run')
    (build if args.action == 'build' else verify)(args)


if __name__ == '__main__':
    main()
