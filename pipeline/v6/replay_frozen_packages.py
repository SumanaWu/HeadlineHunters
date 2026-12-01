"""Replay frozen v4, v5 and v6 research models through the course evaluator."""

import argparse
from collections import Counter
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
import time

import joblib
import torch
from scipy.sparse import hstack
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


LABELS = ('FoxNews', 'NBC')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def check_team_package(path, expected):
    checks = {}
    for name, wanted in expected.items():
        file = path / name
        actual = digest(file)
        if actual == wanted:
            newline_replay = False
        elif name.endswith('.py') and sha256(file.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')).hexdigest() == wanted:
            newline_replay = True
        else:
            raise ValueError(f'Unexpected package hash: {file}')
        checks[name] = {'actual': actual, 'official': wanted, 'windows_line_endings_match': newline_replay}
    return checks


class Sparse:
    """Adapter for the already fitted, verified v6 research artifacts."""

    def __init__(self, path):
        self.pieces = joblib.load(path)

    def predict(self, batch):
        if not batch:
            return []
        x = self.pieces['word'].transform(batch)
        if 'char' in self.pieces:
            x = normalize(hstack((x, self.pieces['char'].transform(batch)), format='csr'), copy=False)
        return [LABELS[int(margin > 0)] for margin in self.pieces['classifier'].decision_function(x)]


def metrics(official, pred, gold, seconds, average, index=None):
    expected = len(gold)
    if len(pred) != expected or not set(pred) <= set(LABELS):
        raise ValueError('Predictions violate the course contract')
    matrix = Counter(zip(gold, pred))
    data = {'rows': expected, 'accuracy': official.accuracy_robust(pred, gold),
            'correct': sum(matrix[k, k] for k in LABELS), 'cpu_inference_s': seconds,
            'avg_infer_ms': average,
            'confusion': {k: {c: matrix[k, c] for c in LABELS} for k in LABELS}}
    if index is not None:
        hit_rows = [i for i, label in enumerate(index) if label is not None]
        miss_rows = [i for i, label in enumerate(index) if label is None]
        if any(pred[i] != index[i] for i in hit_rows):
            raise ValueError('An index hit did not supply the released model decision')
        def bucket(rows):
            count = sum(gold[i] == pred[i] for i in rows)
            return {'rows': len(rows), 'correct': count, 'accuracy': count / len(rows) if rows else None}
        data['exact_index'] = {'hit_rate': len(hit_rows) / expected, 'hits': bucket(hit_rows), 'misses': bucket(miss_rows)}
    return data


def load_team(official, package, tag):
    module = official._dynamic_import(str(package / 'model.py'), f'replay_{tag}')
    model = official._instantiate_model(module)
    original = official._load_state_into_target
    loaded = []

    def verify(target, tensors):
        count = original(target, tensors)
        if target is model:
            loaded.append(count)
        return count

    official._load_state_into_target = verify
    try:
        official._load_checkpoint(model, str(package / 'model.pt'))
    finally:
        official._load_state_into_target = original
    if loaded != [len(model.state_dict())]:
        raise ValueError(f'Course evaluator did not restore every tensor in {tag}')
    return model, loaded[0]


def cases(root, history):
    v4 = read_json(root / 'data/v4/manifest.json')['files']
    v5 = read_json(root / 'output/dataset_v5/manifest.json')['files']
    return {f'{version}_{split}': (directory / f'{split}.csv', hashes[f'{split}.csv'])
            for version, directory, hashes in [('v4', history / 'data/v4', v4),
                                               ('v5', root / 'experiments/v6/data/a', v5)]
            for split in ('dev', 'audit')}


def score_case(official, csv_path, expected, packages, sparse, tag, pilot_titles):
    gold, hidden = official._hide_answers(str(csv_path))
    try:
        texts = {}
        for key, package in packages.items():
            prep = official._dynamic_import(str(package / 'preprocess.py'), f'replay_prep_{key}')
            X, _ = prep.prepare_data(hidden)
            texts[key] = list(X)
    finally:
        Path(hidden).unlink()
    with csv_path.open(newline='', encoding='utf-8-sig') as stream:
        annotated = list(csv.DictReader(stream))
    if len(gold) != len(annotated) or len(texts['v5']) != len(gold) or texts['v4'] != texts['v5']:
        raise ValueError('Label or input row parity failed')
    if gold != [r['label'] for r in annotated]:
        raise ValueError('Course label order is different from the data snapshot')
    X = texts['v5']
    summary, columns, exposures = {}, {}, {}
    for name, version, no_index in [('v5_full', 'v5', False), ('v5_no_index', 'v5', True), ('v4_full', 'v4', False)]:
        mark = time.monotonic()
        model, count = load_team(official, packages[version], name)
        load_s = time.monotonic() - mark
        pred, seconds, average = official._predict_in_batches(model.base if no_index else model, X, batch_size=32)
        idx = None if no_index else [model._titles.get(t) for t in X]
        summary[name] = metrics(official, pred, gold, seconds, average, idx)
        summary[name].update(checkpoint_tensors=count, package_load_s=load_s)
        columns[name] = pred
        if idx is not None:
            columns[f'{name}_index_label'] = idx
            if pilot_titles:
                exposures[version] = {'rows': len(pilot_titles),
                                      'exact_hits': sum(model._titles.get(t) is not None for t in pilot_titles)}
        print(tag, name, f'{summary[name]["accuracy"]:.6f}', f'{seconds:.3f}s', flush=True)
        del model
    for name, path in sparse.items():
        model = Sparse(path)
        with threadpool_limits(limits=4):
            pred, seconds, average = official._predict_in_batches(model, X, batch_size=32)
        summary[name] = metrics(official, pred, gold, seconds, average)
        columns[name] = pred
        print(tag, name, f'{summary[name]["accuracy"]:.6f}', f'{seconds:.3f}s', flush=True)
    comparison = {'v5_full_vs_no_index_differences': sum(a != b for a, b in zip(columns['v5_full'], columns['v5_no_index'])),
                  'v5_full_vs_v4_full_differences': sum(a != b for a, b in zip(columns['v5_full'], columns['v4_full']))}
    return {'data': str(csv_path), 'sha256': expected, 'models': summary, **comparison}, columns, gold, exposures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'history', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--only', nargs='+', choices=('v4_dev', 'v5_dev', 'v4_audit', 'v5_audit'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    repo, history = args.repo, args.history
    official_path = repo / 'Final Proj B/eval_project_b.py'
    import importlib.util
    spec = importlib.util.spec_from_file_location('replay_course_evaluator', official_path)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    packages = {'v5': repo / 'submission/v5_release', 'v4': history / 'submission/final'}
    hashes = {'v5': read_json(packages['v5'] / 'provenance.json')['sha256'],
              'v4': read_json(repo / 'results/best_submission.json')['sha256']}
    checks = {tag: check_team_package(path, hashes[tag]) for tag, path in packages.items()}
    v6 = repo / 'experiments/v6'
    comparison = read_json(v6 / 'results/comparison.json')
    lock = read_json(v6 / 'split/split_receipt.json')
    sparse = {f'v6_{tag}': v6 / 'results' / f'{tag}.joblib' for tag in ('word', 'word_char')}
    for path in sparse.values():
        if digest(path) != comparison['artifact_sha256'][path.name]:
            raise ValueError(f'Changed v6 research artifact: {path}')
    split_hashes = set(lock['blocked_inputs'].values())
    pilot_csv = v6 / 'split/dev.csv'
    if digest(pilot_csv) != lock['files']['dev']['sha256']:
        raise ValueError('Unexpected pilot dev data')
    with pilot_csv.open(newline='', encoding='utf-8') as stream:
        pilot_titles = [r['title'] for r in csv.DictReader(stream)]
    case_paths = cases(repo, history)
    record = {'evaluator_sha256': digest(official_path), 'torch': torch.__version__, 'host': platform.platform(),
              'device': 'cpu', 'torch_threads': 4, 'batch_size': 32, 'packages': checks,
              'v6_artifacts': {p.name: digest(p) for p in sparse.values()}, 'cohorts': {}}
    torch.set_num_threads(4)
    for tag in args.only or ('v4_dev', 'v5_dev', 'v4_audit', 'v5_audit'):
        path, expected = case_paths[tag]
        if digest(path) != expected or expected not in split_hashes:
            raise ValueError(f'Case not verified against data and v6 exclusion manifests: {tag}')
        summary, columns, y, exposure = score_case(official, path, expected, packages, sparse, tag,
                                                   pilot_titles if 'pilot_v6_dev_index_exposure' not in record else None)
        record['cohorts'][tag] = summary
        if exposure:
            record['pilot_v6_dev_index_exposure'] = exposure
        out = args.output / f'{tag}_predictions.csv'
        with out.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(('row', 'gold', *columns))
            writer.writerows((i, label, *row) for i, (label, row) in enumerate(zip(y, zip(*columns.values())), 1))
        summary['prediction_csv_sha256'] = digest(out)
        write_json(args.output / 'results.json', record)


if __name__ == '__main__':
    main()
