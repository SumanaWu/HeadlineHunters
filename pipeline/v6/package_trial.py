"""Export and validate the v6 control tail as an offline, index-free course trial."""

import argparse
import ast
from contextlib import redirect_stdout
import csv
from hashlib import file_digest
import importlib.util
from io import StringIO
import json
from pathlib import Path
import shutil
import sys

import torch


FILES = ('model.py', 'preprocess.py', 'model.pt')
TAIL_PREFIXES = {
    'layer.': 'neural.bert.encoder.layer.11.',
    'pooler.': 'neural.bert.pooler.',
    'classifier.': 'neural.classifier.',
}


def sha(path):
    with path.open('rb') as source:
        return file_digest(source, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def hashes(folder):
    return {name: sha(folder / name) for name in FILES}


def runtime(path):
    source = path.read_text(encoding='utf-8')
    tree = ast.parse(source)
    base = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'BaseModel')
    lines = source.splitlines()
    if not lines[0].startswith('INDEX_BYTES=') or lines[base.lineno - 1] != 'class BaseModel(nn.Module):':
        raise ValueError('Unexpected v5 runtime structure')
    lines[base.lineno - 1] = 'class Model(nn.Module):'
    return '\n'.join(lines[1:base.end_lineno]) + '\n\n\ndef get_model():\n    return Model()\n'


def pack(repo, out, source, release, reference):
    tail_path = source / 'control_tail.pt'
    tail_sha = read_json(source / 'control_fit.json')['weights_sha256']
    if sha(tail_path) != tail_sha or hashes(release) != reference:
        raise ValueError('The authentic release or control tail has changed')
    original = torch.load(release / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    suffix = torch.load(tail_path, map_location='cpu', weights_only=True)
    state = {key.removeprefix('base.'): value for key, value in original.items() if key.startswith('base.')}
    if set(original) - {f'base.{key}' for key in state} != {'title_index'} or len(suffix) != 20:
        raise ValueError('Unexpected release or trained tail tensor keys')
    replaced = []
    for key, tensor in suffix.items():
        old_prefix = next((prefix for prefix in TAIL_PREFIXES if key.startswith(prefix)), None)
        if old_prefix is None:
            raise ValueError(f'Unexpected control tensor: {key}')
        target = TAIL_PREFIXES[old_prefix] + key.removeprefix(old_prefix)
        if target not in state or tensor.shape != state[target].shape or tensor.dtype != state[target].dtype:
            raise ValueError(f'Incompatible tensor: {target}')
        state[target] = tensor
        replaced.append(target)
    out.mkdir(exist_ok=False, parents=True)
    text = runtime(release / 'model.py')
    if 'CompactTitles' in text or 'title_index' in text:
        raise ValueError('The trial runtime references an index')
    (out / 'model.py').write_text(text, encoding='utf-8')
    shutil.copyfile(release / 'preprocess.py', out / 'preprocess.py')
    torch.save(state, out / 'model.pt')
    return tail_sha, sorted(replaced)


def evaluator(path):
    spec = importlib.util.spec_from_file_location('v6_trial_course_evaluator', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def edge_cases(official, out):
    mod = official._dynamic_import(str(out / 'model.py'), 'v6_trial_edge_model')
    model = official._instantiate_model(mod)
    model.load_state_dict(torch.load(out / 'model.pt', map_location='cpu', weights_only=True, mmap=True), strict=True)
    model.eval()
    head = ['café — evening news', '', 'public weather update', 'café — evening news', ' '.join(['news'] * 80)]
    predictions = model.predict(head)
    if len(predictions) != len(head) or set(predictions) - {'FoxNews', 'NBC'} or predictions[0] != predictions[3]:
        raise ValueError('A Unicode, duplicate, empty or long input broke the contract')
    if model.predict([]) != [] or predictions != [model.predict([t])[0] for t in head]:
        raise ValueError('Predictions differ by batch partition')
    return {'strict_tensor_keys': len(model.state_dict()), 'rows_and_batch_partition': True}


def course_run(official, out, csv_path, archive):
    observed = {}
    infer, hide = official._predict_in_batches, official._hide_answers
    argv = sys.argv[:]
    output = StringIO()

    def capture(*args, **kwargs):
        predictions, seconds, mean_ms = infer(*args, **kwargs)
        observed.update(predictions=predictions, inference_s=seconds, mean_inference_ms=mean_ms)
        return predictions, seconds, mean_ms

    def sanitize(*args, **kwargs):
        labels, file = hide(*args, **kwargs)
        observed.update(labels=labels, temporary=file)
        return labels, file

    official._predict_in_batches, official._hide_answers = capture, sanitize
    sys.argv = ['eval_project_b.py', '--model', str(out / 'model.py'), '--weights', str(out / 'model.pt'),
                '--preprocess', str(out / 'preprocess.py'), '--csv', str(csv_path), '--batch-size', '32']
    try:
        with redirect_stdout(output):
            official.main()
    finally:
        official._predict_in_batches, official._hide_answers = infer, hide
        sys.argv = argv
        if 'temporary' in observed:
            Path(observed['temporary']).unlink()
    print(output.getvalue(), end='', flush=True)
    with archive.open(encoding='utf-8', newline='') as stream:
        cached = list(csv.DictReader(stream))
    actual, labels = observed['predictions'], observed['labels']
    if (len(actual) != len(cached) or labels != [r['label'] for r in cached] or
            set(actual) - {'FoxNews', 'NBC'}):
        raise ValueError('Unexpected class labels or number of evaluation rows')
    changed = [i for i, (p, r) in enumerate(zip(actual, cached), 1) if p != r['control']]
    if changed:
        raise ValueError(f'Packaged trial changed {len(changed)} trained decisions')
    if observed['inference_s'] > 420:
        raise TimeoutError('The local CPU inference exceeds the course limit')
    return {'rows': len(actual), 'accuracy': official.accuracy_robust(actual, labels),
            'correct': sum(p == t for p, t in zip(actual, labels)), 'inference_s': observed['inference_s'],
            'mean_inference_ms': observed['mean_inference_ms'], 'changed_control_predictions': len(changed),
            'official_cli_output': output.getvalue()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--receipt', required=True, type=Path)
    a = ap.parse_args()
    release = a.repo / 'submission/v5_release'
    source = a.repo / 'experiments/v6_a_mix'
    source_report = read_json(source / 'comparison.json')
    if source_report['status'] != 'complete':
        raise ValueError('Control experiment did not complete')
    reference = read_json(release / 'provenance.json')['sha256']
    tail_sha, replaced = pack(a.repo, a.out, source, release, reference)
    runner = evaluator(a.repo / 'Final Proj B/eval_project_b.py')
    state = {'status': 'validating', 'kind': 'local exploratory upload trial, no exact or variant index',
             'torch': torch.__version__, 'scoring_device': 'cpu', 'batch_size': 32,
             'source_control_tail_sha256': tail_sha, 'source_release': reference,
             'overwritten_tensor_keys': replaced, 'package': {n: {'sha256': sha(a.out / n),
             'bytes': (a.out/n).stat().st_size} for n in FILES},
             'edge_cases': edge_cases(runner, a.out), 'evaluation': {}}
    write_json(a.receipt, state)
    source_manifest = read_json(a.repo / 'output/dataset_v5/manifest.json')['files']
    for role in ('dev', 'audit'):
        data = a.repo / 'experiments/v6/data/a' / f'{role}.csv'
        predictions = source / f'{role}_predictions.csv'
        if (sha(data) != source_manifest[f'{role}.csv'] or sha(predictions) !=
                source_report['cohorts'][role]['predictions_sha256']):
            raise ValueError(f'Unexpected data or trained prediction digest: {role}')
        row = course_run(runner, a.out, data, predictions)
        row['data_sha256'] = source_manifest[f'{role}.csv']
        row['frozen_v5_accuracy_on_same_rows'] = source_report['cohorts'][role]['models']['v5']['accuracy']
        state['evaluation'][role] = row
        write_json(a.receipt, state)
    if hashes(release) != reference or set(p.name for p in a.out.iterdir()) != set(FILES):
        raise ValueError('The release or expected three-file layout changed')
    state['status'] = 'tested_locally'
    state['fresh_independent_audit_performed'] = False
    write_json(a.receipt, state)


if __name__ == '__main__':
    main()
