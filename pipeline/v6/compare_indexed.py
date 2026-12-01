"""Compare the frozen v5 index and the adapted v6 fallback locally."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import random
import shutil
import sys

import torch


def read_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def verify(files, digest):
    for path, expected in files.items():
        if digest(path) != expected:
            raise ValueError(f'Unexpected SHA-256: {path}')


def build(release, no_index, output, trial, helper):
    original = torch.load(release / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    adapted = torch.load(no_index / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    if set(original) != {'title_index'} | {f'base.{key}' for key in adapted}:
        raise ValueError('Unexpected original or adapted keys')
    changed = {key for key, tensor in adapted.items() if not torch.equal(tensor, original[f'base.{key}'])}
    if not changed or not changed <= set(trial['overwritten_tensor_keys']):
        raise ValueError(f'Unexpected fallback tensor changes: {sorted(changed)}')
    state = {f'base.{key}': value for key, value in adapted.items()}
    state['title_index'] = original['title_index']
    output.mkdir(exist_ok=False, parents=True)
    for name in ('model.py', 'preprocess.py'):
        shutil.copyfile(release / name, output / name)
    torch.save(state, output / 'model.pt')
    saved = torch.load(output / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    if not all(torch.equal(tensor, saved[key]) for key, tensor in state.items()):
        raise ValueError('Saved tensors differ from the controlled inputs')
    return {'files': helper.hashes(output), 'changed_fallback_tensors': sorted(changed),
            'index_sha256': sha256(saved['title_index'].numpy().tobytes()).hexdigest(),
            'index_matches_original': True}


def mixed_workload(source, training_csv, splits, output, lock, helper):
    selection = source / 'a_mix_selection.csv'
    verify({selection: lock['selection_sha256']}, helper.sha)
    probe = {r['row_id']: r for r in read_rows(selection) if r['membership'] == 'article_probe'}
    records = []
    with training_csv.open(newline='', encoding='utf-8-sig') as stream:
        for r in csv.DictReader(stream):
            key = sha256(f'v6-a-mix:{lock["seed"]}:{r["url"]}'.encode()).hexdigest()
            if key not in probe:
                continue
            old = probe.pop(key)
            if r['label'] != old['label'] or r['text'].replace('-', ' ') != old['title']:
                raise ValueError('Indexed probe row differs from the original selection')
            records.append((r['url'], r['label'], True, 'A Train article probe'))
            if not probe:
                break
    if probe or len(records) != 2000:
        raise ValueError('Could not recover all 2,000 indexed probe URLs')
    prng = random.Random(42)
    for name, path in splits.items():
        rows = read_rows(path)
        for label in ('FoxNews', 'NBC'):
            cases = [r for r in rows if r['label'] == label]
            records.extend((r['url'], label, False, f'v5 {name}') for r in prng.sample(cases, 500))
    prng.shuffle(records)
    with output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['url'])
        writer.writerows([r[0]] for r in records)
    if len({r[0] for r in records}) != len(records):
        raise ValueError('Mixed workload contains exact duplicate URLs')
    return records


def evaluate_mixed(official, package, inputs, labels, hits):
    code = official._dynamic_import(str(package / 'model.py'), 'indexed_comparison_model')
    model = official._instantiate_model(code).eval()
    model.load_state_dict(torch.load(package / 'model.pt', map_location='cpu', weights_only=True, mmap=True), strict=True)
    pred, seconds, _ = official._predict_in_batches(model, inputs, batch_size=32)
    if len(pred) != len(labels) or not set(pred) <= {'FoxNews', 'NBC'} or seconds > 420:
        raise ValueError('The model breached the local course contract')
    if hasattr(model, '_titles'):
        actual = [model._titles.get(t) is not None for t in inputs]
        if actual != hits:
            raise ValueError('Actual index hits differ from expected rows')
        entries = model._titles.entries
    else:
        entries = 0
    groups = {'all': range(len(labels)), 'reference_hit': [i for i, v in enumerate(hits) if v],
              'reference_miss': [i for i, v in enumerate(hits) if not v]}
    result = {'index_entries': entries, 'inference_s': seconds, 'groups': {}}
    for key, ids in groups.items():
        correct = sum(pred[i] == labels[i] for i in ids)
        result['groups'][key] = {'rows': len(ids), 'correct': correct, 'accuracy': correct / len(ids)}
    return pred, result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', required=True, type=Path)
    ap.add_argument('--stage', required=True, type=Path)
    a = ap.parse_args()
    source = a.repo / 'experiments/v6_a_mix'
    sys.path.insert(0, str(source))
    import package_trial as helper

    release = a.repo / 'submission/v5_release'
    no_index = source / 'leaderboard_trial_no_index'
    indexed = a.stage / 'indexed_local'
    reference = helper.read_json(release / 'provenance.json')['sha256']
    trial = helper.read_json(source / 'leaderboard_trial_validation.json')
    verify({release / n: h for n, h in reference.items()}, helper.sha)
    verify({no_index / n: r['sha256'] for n, r in trial['package'].items()}, helper.sha)
    lock = helper.read_json(source / 'selection_lock.json')
    replay_dir = a.repo / 'experiments/v6_next/inputs/replay'
    replay = helper.read_json(replay_dir / 'results.json')
    if {n: row['actual'] for n, row in replay['packages']['v5'].items()} != reference:
        raise ValueError('Frozen baseline does not match the prior evaluator receipt')
    comparison = helper.read_json(source / 'comparison.json')
    snapshot = a.repo / 'experiments/v6/data/a'
    data_sha = helper.read_json(a.repo / 'output/dataset_v5/manifest.json')['files']
    splits = {name: snapshot / f'{name}.csv' for name in ('dev', 'audit')}
    verify({p: data_sha[p.name] for p in (*splits.values(), snapshot / 'train.csv')}, helper.sha)
    combined = build(release, no_index, indexed, trial, helper)
    official = helper.evaluator(a.repo / 'Final Proj B/eval_project_b.py')
    report = {'status': 'validating', 'scope': 'local only', 'frozen_v5_sha256': reference,
              'combined': combined, 'held_out': {}, 'mixed_diagnostic': {}}
    receipt = a.stage / 'indexed_local_comparison.json'
    helper.write_json(receipt, report)
    for name, data in splits.items():
        previous = replay['cohorts'][f'v5_{name}']
        row_file = source / f'{name}_predictions.csv'
        verify({row_file: comparison['cohorts'][name]['predictions_sha256'],
                replay_dir / f'v5_{name}_predictions.csv': previous['prediction_csv_sha256']}, helper.sha)
        if previous['sha256'] != data_sha[data.name] or trial['evaluation'][name]['data_sha256'] != data_sha[data.name]:
            raise ValueError('Prior evaluation was on a different dataset')
        row = helper.course_run(official, indexed, data, row_file)
        report['held_out'][name] = {'data_sha256': data_sha[data.name], 'v5_indexed': previous['models']['v5_full'],
                                    'v6_no_index': trial['evaluation'][name], 'v6_indexed': row,
                                    'v6_vs_v5_fixes_and_harms': comparison['cohorts'][name]['control_vs_v5']}
        helper.write_json(receipt, report)

    workload = a.stage / 'indexed_mixed_workload.csv'
    fixtures = mixed_workload(source, snapshot / 'train.csv', splits, workload, lock, helper)
    labels, hidden = official._hide_answers(str(workload))
    try:
        preprocess = official._dynamic_import(str(release / 'preprocess.py'), 'indexed_mixed_preprocess')
        inputs, _ = preprocess.prepare_data(hidden)
    finally:
        Path(hidden).unlink()
    if labels != [r[1] for r in fixtures] or len(inputs) != len(labels):
        raise ValueError('Course evaluator changed mixed workload labels or rows')
    hits = [r[2] for r in fixtures]
    output = {}
    benchmark = report['mixed_diagnostic']
    for name, package in [('v5_indexed', release), ('v6_no_index', no_index), ('v6_indexed', indexed)]:
        output[name], benchmark[name] = evaluate_mixed(official, package, inputs, labels, hits)
        print('mixed', name, benchmark[name], flush=True)
    report['mixed_provenance'] = {'sha256': helper.sha(workload), 'rows': len(fixtures), 'reference_hits': sum(hits),
                                  'sources': dict(Counter(r[3] for r in fixtures)),
                                  'scope': 'controlled mixed workload with deliberately index-exposed A Train rows'}
    report['mixed_path_parity'] = {
        'indexed_models_disagreements_on_hits': sum(a != b for a, b, h in zip(output['v6_indexed'], output['v5_indexed'], hits) if h),
        'v6_index_on_off_disagreements_on_misses': sum(a != b for a, b, h in zip(output['v6_indexed'], output['v6_no_index'], hits) if not h),
    }
    if any(report['mixed_path_parity'].values()):
        raise ValueError('Fusion or lookup parity failed in the mixed workload')
    verify({release / n: h for n, h in reference.items()}, helper.sha)
    report['status'] = 'validated_locally'
    helper.write_json(receipt, report)


if __name__ == '__main__':
    main()
