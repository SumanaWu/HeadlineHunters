"""Paired, group-aware comparison of frozen three-file submissions."""
import argparse
import csv
import importlib.util
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from v5_policy import approved_cpu_threads

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(data, *, packages, destination, use_local_threads=True):
    torch.set_num_threads(4)
    evaluator = load_module('official_v5', ROOT/'Final Proj B/eval_project_b.py')
    with data.open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    with tempfile.TemporaryDirectory() as temp:
        urls = Path(temp)/'urls.csv'
        with urls.open('w', encoding='utf-8', newline='') as sink:
            writer = csv.writer(sink)
            writer.writerow(['url'])
            writer.writerows([r['url']] for r in rows)
        labels, hidden = evaluator._hide_answers(str(urls))
        try:
            target = np.array(labels)
            if labels != [row['label'] for row in rows]:
                raise ValueError('Course evaluator labels or row order differ from frozen split')
            threads = approved_cpu_threads() if use_local_threads else None
            result, predictions = evaluate(data, rows, target, hidden, packages, threads)
        finally:
            os.unlink(hidden)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding='utf-8')
    with destination.with_suffix('.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['group', 'expected', *predictions])
        writer.writerows(zip((r['group'] for r in rows), target, *predictions.values()))
    return result


def evaluate(data, rows, target, hidden, packages, threads):
    groups, ids = np.unique([row['group'] for row in rows], return_inverse=True)
    ids = ids.ravel()
    lengths = np.array([len(row['text'].split('-')) for row in rows])
    types = np.array([row['sitemap_type'] or 'unspecified' for row in rows])
    result = {'split': str(data), 'rows': len(rows), 'groups': len(groups), 'models': {}}
    predictions = {}
    base_correct = None
    counts = np.bincount(ids)
    for name, folder, use_index in packages:
        pre = load_module('v5_preprocess', folder/'preprocess.py')
        texts, _ = pre.prepare_data(hidden)
        model = load_module('v5_submission', folder/'model.py').Model().eval()
        if threads is not None:
            torch.set_num_threads(threads)
        model.load_state_dict(torch.load(folder/'model.pt', map_location='cpu', weights_only=True), strict=True)
        hit_model = hasattr(model, 'title_index')
        if hit_model:
            model.predict([])
            if any(title in model._titles for title in texts):
                raise ValueError(f'Frozen held-out title present in {name} index')
            if not use_index:
                model = model.base
        if model.predict([]) != []:
            raise ValueError(f'Unexpected empty-batch prediction from {name}')
        start = time.perf_counter()
        pred = np.array([value for i in range(0, len(texts), 32) for value in model.predict(texts[i:i+32])])
        if pred.shape != target.shape or not np.isin(pred, ('FoxNews', 'NBC')).all():
            raise ValueError(f'Invalid prediction contract for {name}')
        correct = pred == target
        metric = {'accuracy': float(correct.mean()), 'inference_s': time.perf_counter()-start}
        metric['confusion'] = {actual: {guess: int(((target == actual) & (pred == guess)).sum())
                                        for guess in ('FoxNews','NBC')} for actual in ('FoxNews','NBC')}
        masks = {'short_at_most_10': lengths <= 10, 'longer': lengths > 10}
        masks.update({str(kind): types == kind for kind in np.unique(types)})
        metric['slices'] = {name: {'rows': int(mask.sum()), 'accuracy': float(correct[mask].mean())}
                            for name, mask in masks.items() if mask.any()}
        if base_correct is None:
            base_correct = correct
        else:
            delta = correct.astype(int) - base_correct
            totals = np.bincount(ids, weights=delta)
            rng = np.random.default_rng(42)
            replicates = []
            for _ in range(2000):
                sample = rng.integers(len(groups), size=len(groups))
                replicates.append(totals[sample].sum()/counts[sample].sum())
            metric['paired_vs_first'] = {
                'delta': float(delta.mean()), 'group_bootstrap_95': np.quantile(replicates,[.025,.975]).tolist(),
                'errors_fixed': int((delta > 0).sum()), 'errors_introduced': int((delta < 0).sum()),
            }
        result['models'][name] = metric
        predictions[name] = pred
        del model
        print(name, metric['accuracy'], flush=True)
    return result, predictions


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('models', nargs='+', metavar='NAME=PATH')
    args = parser.parse_args()
    packages = [(name, Path(folder), True) for name, folder in
                (entry.split('=', 1) for entry in args.models)]
    compare(args.data, packages=packages, destination=args.destination)
