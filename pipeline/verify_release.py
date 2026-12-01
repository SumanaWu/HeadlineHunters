"""Verify this local release and optionally reproduce the two public evaluations."""

import argparse
from hashlib import file_digest, sha256
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def verify_package(root, manifest):
    import torch

    folder = root / manifest['directory']
    if {p.name for p in folder.iterdir()} != {'model.py', 'preprocess.py', 'model.pt'}:
        raise ValueError('The release directory must contain exactly the three course files')
    for name, record in manifest['files'].items():
        path = folder / name
        if path.stat().st_size != record['bytes'] or digest(path) != record['sha256']:
            raise ValueError(f'Release bytes do not match the manifest: {path}')
        print(f'{name} SHA-256 {record["sha256"]}', flush=True)

    evaluator_path = root / 'Final Proj B/eval_project_b.py'
    if digest(evaluator_path) != manifest['frozen_inputs']['Final Proj B/eval_project_b.py']:
        raise ValueError('Course evaluator checksum differs')
    spec = importlib.util.spec_from_file_location('v6_course_eval', evaluator_path)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    code = evaluator._dynamic_import(str(folder / 'model.py'), 'v6_released_model')
    model = evaluator._instantiate_model(code).eval()
    state = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    index = manifest['exact_index']
    if len(state) != manifest['checkpoint_tensor_count'] or (
            sha256(state['title_index'].numpy().tobytes()).hexdigest() != index['sha256']):
        raise ValueError('Checkpoint tensor count or stored title index differs')
    headings = ['', 'café — city election', 'public weather today', 'café — city election', 'news ' * 80]
    predicted = model.predict(headings)
    if (model.predict([]) != [] or len(predicted) != len(headings)
            or set(predicted) - {'FoxNews', 'NBC'} or predicted[1] != predicted[3]
            or predicted != [model.predict([title])[0] for title in headings]
            or model._titles.entries != index['entries']):
        raise ValueError('The output contract or index entry count differs')
    return folder, evaluator_path


def evaluate(root, folder, evaluator, dataset_dir):
    dataset_manifest = root / 'data/v6_reproduction/frozen_corpus_manifest.json'
    release = read_json(root / 'results/release_manifest.json')
    if digest(dataset_manifest) != release['frozen_inputs']['data/v6_reproduction/frozen_corpus_manifest.json']:
        raise ValueError('Public dataset manifest checksum differs')
    recorded = root / 'results/v6_indexed_local.json'
    if digest(recorded) != release['frozen_inputs']['results/v6_indexed_local.json']:
        raise ValueError('Reference evaluation checksum differs')
    expected_results = read_json(recorded)['held_out']
    data_files = read_json(dataset_manifest)['files']
    outcome = {}
    for role in ('dev', 'audit'):
        data = dataset_dir / f'{role}.csv'
        if digest(data) != data_files[data.name]:
            raise ValueError(f'Public dataset checksum differs: {data}')
        command = [sys.executable, '-B', str(evaluator),
                   '--model', str(folder / 'model.py'),
                   '--preprocess', str(folder / 'preprocess.py'),
                   '--weights', str(folder / 'model.pt'),
                   '--csv', str(data), '--batch-size', '32']
        with TemporaryDirectory(prefix='v6_course_eval_') as tmp:
            env = {**os.environ, 'TMPDIR': tmp, 'TMP': tmp, 'TEMP': tmp,
                   'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
            child = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
        if child.returncode:
            raise RuntimeError(f'Course evaluator failed for {role}: {child.stderr}')
        print(f'Public v5 {role}\n{child.stdout}', end='', flush=True)
        fields = dict(line.split(': ', 1) for line in child.stdout.splitlines())
        rows = int(fields['num_examples'])
        accuracy = float(fields['accuracy'])
        seconds = float(fields['total_infer_s'])
        expected = expected_results[role]['v6_indexed']
        if (rows != expected['rows'] or round(rows * accuracy) != expected['correct']
                or not 0 <= seconds <= 420):
            raise ValueError(f'{role} accuracy, row count or runtime differs from acceptance requirements')
        outcome[role] = {'rows': rows, 'correct': expected['correct'], 'accuracy': accuracy,
                         'cpu_inference_s': seconds, 'mean_inference_ms': float(fields['avg_infer_ms']),
                         'data_sha256': data_files[data.name]}
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, help='Directory with the pinned v5 dev.csv and audit.csv')
    parser.add_argument('--receipt', type=Path, help='New JSON output path for this run')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = read_json(root / 'results/release_manifest.json')
    folder, evaluator = verify_package(root, manifest)
    results = evaluate(root, folder, evaluator, args.dataset_dir.resolve()) if args.dataset_dir else {}
    receipt = {
        'status': 'passed',
        'device': 'cpu',
        'machine': platform.machine(),
        'python': platform.python_version(),
        'dependencies': {name: version(name) for name in ('torch', 'numpy', 'scikit-learn', 'scipy')},
        'strict_tensor_count': manifest['checkpoint_tensor_count'],
        'exact_index_entries': manifest['exact_index']['entries'],
        'edge_cases': 'Passed empty, Unicode, duplicate, long-title and batch-order fixtures',
        'package_sha256': {name: record['sha256'] for name, record in manifest['files'].items()},
        'historical_public_cohorts': results,
    }
    if args.receipt:
        with args.receipt.open('x', encoding='utf-8') as handle:
            json.dump(receipt, handle, indent=2)
            handle.write('\n')
    print('Release verification passed', flush=True)


if __name__ == '__main__':
    main()
