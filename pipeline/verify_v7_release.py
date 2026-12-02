"""Verify the standalone v7 release and optionally replay the pinned historical Audit."""

import argparse
from pathlib import Path

import torch

from train_v7 import ROOT, checked, load_module
from verify_release import read_json


def verify(audit_csv):
    manifest = read_json(ROOT / 'results/v7_release_manifest.json')
    folder = ROOT / manifest['directory']
    for name, item in manifest['files'].items():
        path = folder / name
        if path.stat().st_size != item['bytes']:
            raise ValueError(f'{name}: unexpected size; run git lfs pull for the v7 weight')
        checked(path, item['sha256'])

    evaluator_path = ROOT / 'eval/eval_project_b.py'
    v6_manifest = read_json(ROOT / 'results/release_manifest.json')
    checked(evaluator_path, v6_manifest['frozen_inputs']['eval/eval_project_b.py'])
    evaluator = load_module(evaluator_path, 'v7_course_evaluator')
    code = evaluator._dynamic_import(str(folder / 'model.py'), 'published_v7_model')
    preprocess = evaluator._dynamic_import(str(folder / 'preprocess.py'), 'published_v7_preprocess')
    model = evaluator._instantiate_model(code)
    weights = torch.load(folder / 'model.pt', weights_only=True, map_location='cpu', mmap=True)
    model.load_state_dict(weights, strict=True)
    model.eval()
    if model.predict([]) != []:
        raise ValueError('v7 returned predictions for an empty batch')
    smoke = ['a local team wins the championship', 'officials announce a new health plan']
    if len(model.predict(smoke)) != len(smoke):
        raise ValueError('v7 returned the wrong number of predictions')
    print('v7 file hashes, strict CPU loading and batch prediction verified.', flush=True)
    if audit_csv is None:
        return

    checked(audit_csv, manifest['historical_audit_sha256'])
    truth, masked = evaluator._hide_answers(str(audit_csv))
    try:
        titles, _ = preprocess.prepare_data(masked)
    finally:
        Path(masked).unlink()
    labels, seconds, average = evaluator._predict_in_batches(model, titles)
    expected = manifest['verification']['audit']
    accuracy = evaluator.accuracy_robust(labels, truth)
    if len(labels) != len(truth) or len(labels) != expected['rows'] or accuracy != expected['accuracy']:
        raise ValueError(f'Historical Audit differs from the v7 receipt: {accuracy:.4%} on {len(labels)} rows')
    print(f'Historical Audit: {accuracy:.2%} on {len(labels):,} rows; {seconds:.3f}s ({average:.2f} ms/title).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-csv', type=Path)
    verify(parser.parse_args().audit_csv)
