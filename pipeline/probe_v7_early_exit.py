"""Train, validate, and conditionally export a layer-six exit for the single-direction model."""

import argparse
from collections import Counter
import csv
from itertools import product
from math import log
from pathlib import Path
from random import Random
from shutil import copyfile
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from evaluate_v7_recent_stratified import OUTPUT as RECENT
from probe_v7_function_words import DISAGREEMENT, RELEASE, read_cohort
from probe_v7_tail_ensemble import OUTPUT as ENSEMBLE
from train_v7 import ROOT, checked, compare, load_module, save_json
from train_v8 import choose_device
from v7_data import PUBLISHERS, csv_rows
from verify_release import digest, read_json


OUTPUT = ROOT / 'experiments/v7_early_exit'
PACKAGE = ROOT / 'submission/v7_fox_to_nbc_early_exit'
EXIT_LAYER = 6
MIN_SPEEDUP = .10
CONFIDENCE = (.70, .75, .80, .85, .90, .92, .94, .95, .96, .97, .98, .985, .99, .995)
RUNTIME = """

class Model(Model):
    \"\"\"Exit after layer six if the calibrated classifier is sufficiently confident.\"\"\"

    def __init__(self, weights_path=None):
        super().__init__(weights_path=weights_path)
        self.register_buffer('early_mean', torch.empty(768, dtype=torch.float64))
        self.register_buffer('early_scale', torch.empty(768, dtype=torch.float64))
        self.register_buffer('early_coef', torch.empty(768, dtype=torch.float32))
        self.register_buffer('early_bias', torch.empty(1, dtype=torch.float32))
        self.register_buffer('early_cutoffs', torch.empty(2, dtype=torch.float64))

    def _early_exit(self, texts):
        neural = self.base.neural
        ids, mask = neural.tokenize(texts)
        hidden = neural.bert.embeddings(ids)
        for layer in neural.bert.encoder.layer[:6]:
            hidden = layer(hidden, mask)
        features = hidden[:, 0].numpy().copy()
        features -= self.early_mean.numpy()
        features /= self.early_scale.numpy()
        scores = features @ self.early_coef.numpy() + self.early_bias.item()
        fox_cutoff, nbc_cutoff = self.early_cutoffs.tolist()
        fox = scores <= -fox_cutoff
        nbc = scores >= nbc_cutoff
        pending = np.flatnonzero(~(fox | nbc))
        output = ['NBC' if label else 'FoxNews' for label in nbc]
        if not len(pending):
            return output
        if len(pending) < len(texts):
            selected = torch.from_numpy(pending)
            width = int(mask[selected].sum(dim=1).max())
            hidden = hidden[selected, :width]
            mask = mask[selected, :width]
        for layer in neural.bert.encoder.layer[6:]:
            hidden = layer(hidden, mask)
        logits = neural.classifier(neural.bert.pooler(hidden))
        remaining = self._finish([texts[i] for i in pending], logits)
        for index, label in zip(pending, remaining):
            output[index] = label
        return output
"""


@torch.inference_mode()
def extract(neural, titles, device):
    vectors = []
    for start in range(0, len(titles), 64):
        ids, mask = neural.tokenize(titles[start:start + 64])
        hidden = neural.bert.embeddings(ids.to(device))
        mask = mask.to(device)
        for layer in neural.bert.encoder.layer[:EXIT_LAYER]:
            hidden = layer(hidden, mask)
        vectors.append(hidden[:, 0].cpu().numpy())
    return np.concatenate(vectors)


def prepare(records, model, classifier, device):
    rows = [(r['url'], r['text'], r['label'], r.get('group', r.get('pair_id', ''))) for r in records]
    base = np.array([r['single_direction'] == 'NBC' for r in records])
    truth = np.array([r[2] == 'NBC' for r in rows], dtype=int)
    misses = np.array([model._titles.get(r[1]) is None for r in rows])
    margins = np.zeros(len(rows))
    if misses.any():
        vectors = extract(model.base.neural, [r[1] for r, miss in zip(rows, misses) if miss], device)
        margins[misses] = classifier.decision_function(vectors)
    return rows, base, truth, misses, margins


def apply(data, cutoffs):
    _, base, _, misses, margins = data
    fox = misses & (margins <= -cutoffs[0])
    nbc = misses & (margins >= cutoffs[1])
    return np.where(fox, False, np.where(nbc, True, base)), fox | nbc


def select(data):
    _, base, truth, _, _ = data
    options = [float('inf'), *(log(value / (1 - value)) for value in CONFIDENCE)]
    best, chosen = (0, 0), (float('inf'), float('inf'))
    for cutoffs in product(options, repeat=2):
        labels, exited = apply(data, cutoffs)
        gain = (labels == truth).astype(int) - (base == truth)
        by_source = np.bincount(truth, weights=gain, minlength=2)
        rank = (int(exited.sum()), int(by_source.sum()))
        if min(by_source) >= 0 and rank > best:
            best, chosen = rank, cutoffs
    return chosen


def record(name, data, cutoffs, output):
    rows, base, _, misses, margins = data
    labels, exited = apply(data, cutoffs)
    old, new = [[PUBLISHERS[int(v)] for v in values] for values in (base, labels)]
    with (output / f'{name}_predictions.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'group', 'index_miss', 'margin', 'early_exit',
                         'single_direction', 'candidate'))
        for row, miss, margin, early, baseline, candidate in zip(rows, misses, margins, exited, old, new, strict=True):
            writer.writerow((*row, int(miss), margin, int(early), baseline, candidate))
    result = compare(rows, new, old, None)
    print(f'{name}: {exited.sum()}/{misses.sum()} exited; accuracy {result["accuracy"]:.2%}, '
          f'net {result["net_correct"]:+d}; recalls {result["recall"]}', flush=True)
    return {'exited': int(exited.sum()), 'index_misses': int(misses.sum()),
            'baseline': compare(rows, old, old, None), 'candidate': result}


def package_source():
    source = (RELEASE / 'model.py').read_text(encoding='utf-8')
    split_at = '        def _fallback(self, texts):\n'
    replacement = '''        def _fallback(self, texts):
            return self._early_exit(texts)

        def _finish(self, texts, logits):
'''
    original_forward = '''            ids, mask = base.neural.tokenize(texts)
            logits = base.neural(ids, mask)
'''
    if source.count(split_at) != 1 or source.count(original_forward) != 1:
        raise ValueError('Cannot locate frozen single-direction fallback')
    return source.replace(split_at, replacement).replace(original_forward, '') + RUNTIME


def verify_and_package(output, evaluator, state, classifier, cutoffs, results, args, valid):
    scale, head = classifier[0], classifier[-1]
    buffers = {
        'early_mean': torch.from_numpy(scale.mean_.copy()), 'early_scale': torch.from_numpy(scale.scale_.copy()),
        'early_coef': torch.from_numpy(head.coef_[0].copy()), 'early_bias': torch.from_numpy(head.intercept_.copy()),
        'early_cutoffs': torch.tensor(cutoffs, dtype=torch.float64),
    }
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary) / 'package'
        stage.mkdir()
        (stage / 'model.py').write_text(package_source(), encoding='utf-8')
        copyfile(RELEASE / 'preprocess.py', stage / 'preprocess.py')
        code = evaluator._dynamic_import(str(stage / 'model.py'), 'early_exit_runtime')
        candidate = evaluator._instantiate_model(code).eval()
        candidate.load_state_dict({**state, **buffers}, strict=True)
        baseline_code = evaluator._dynamic_import(str(RELEASE / 'model.py'), 'early_exit_speed_baseline')
        baseline = evaluator._instantiate_model(baseline_code).eval()
        baseline.load_state_dict(state, strict=True)
        audit = list(csv_rows(output / 'audit_predictions.csv', {'text', 'single_direction', 'candidate'}))
        sample_ids = sorted(Random(197).sample(range(len(audit)), 768))
        sample = [audit[i] for i in sample_ids]
        texts = [row['text'] for row in sample]
        models = {'baseline': baseline, 'early_exit': candidate}
        timings = {name: [] for name in models}
        for model in models.values():
            model.predict(texts[:32])
        for sequence in (tuple(models), tuple(reversed(models)), tuple(models)):
            for name in sequence:
                predictions, seconds, _ = evaluator._predict_in_batches(models[name], texts)
                key = 'single_direction' if name == 'baseline' else 'candidate'
                if predictions != [row[key] for row in sample]:
                    raise ValueError(f'{name} CPU predictions differ on the timing sample')
                timings[name].append(seconds)
        medians = {name: median(values) for name, values in timings.items()}
        speed = {'sample_rows': len(sample), 'repetitions': timings, 'median_seconds': medians,
                 'median_ms_per_title': {name: seconds * 1000 / len(sample) for name, seconds in medians.items()},
                 'relative_reduction': 1 - medians['early_exit'] / medians['baseline']}
        print(f'CPU benchmark: {speed}', flush=True)
        if not valid or speed['relative_reduction'] < MIN_SPEEDUP:
            return speed, None
        if args.package.exists():
            raise FileExistsError(args.package)
        torch.save({**state, **buffers}, stage / 'model.pt')
        packaged = evaluator._load_checkpoint(evaluator._instantiate_model(code), str(stage / 'model.pt'))
        audit_csv = ROOT / 'data/v5/audit.csv'
        checked(audit_csv, read_json(ROOT / 'data/v6_reproduction/frozen_corpus_manifest.json')['files']['audit.csv'])
        audit_labels, masked = evaluator._hide_answers(str(audit_csv))
        preprocessor = evaluator._dynamic_import(str(stage / 'preprocess.py'), 'early_exit_preprocessing')
        try:
            audit_titles, _ = preprocessor.prepare_data(masked)
        finally:
            Path(masked).unlink()
        receipt = {}
        for split in results:
            rows = list(csv_rows(output / f'{split}_predictions.csv', {'text', 'label', 'candidate'}))
            titles = [row['text'] for row in rows]
            truth = [row['label'] for row in rows]
            if split == 'audit' and (titles != audit_titles or truth != audit_labels):
                raise ValueError('Course preprocessing does not reproduce the Audit inputs')
            values, seconds, average = evaluator._predict_in_batches(packaged, titles)
            differences = sum(a != b for a, b in zip(values, (r['candidate'] for r in rows), strict=True))
            receipt[split] = {'rows': len(rows), 'mismatches': differences, 'cpu_seconds': seconds,
                              'accuracy': evaluator.accuracy_robust(values, truth), 'mean_ms': average}
            print(f'Package verification {split}: {receipt[split]}', flush=True)
            if differences:
                return speed, {'verified': False, 'results': receipt}
        files = {p.name: {'bytes': p.stat().st_size, 'sha256': digest(p)} for p in stage.iterdir()}
        args.package.parent.mkdir(parents=True, exist_ok=True)
        stage.rename(args.package)
        return speed, {'verified': True, 'directory': str(args.package.resolve()), 'files': files, 'results': receipt}


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    receipt = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    for name, item in receipt['files'].items():
        checked(RELEASE / name, item['sha256'])
    cohorts = {}
    reference = read_json(DISAGREEMENT / 'directions_report.json')['cohorts']
    for split in ('threshold_tuning', 'calibration_holdout', 'audit', 'recent'):
        path, records = read_cohort(split)
        checked(path, reference[split]['input_sha256'])
        cohorts[split] = [{**r, 'single_direction': r['candidate'] if r['baseline'] == 'FoxNews' else 'NBC'}
                          for r in records]
    recent_path = RECENT.with_name(RECENT.name + '_near') / 'predictions.csv'
    recent = list(csv_rows(recent_path, {'url', 'text', 'label', 'format', 'pair_id', 'single_direction'}))
    for kind in ('article', 'video'):
        cohorts[f'recent_{kind}'] = [r for r in recent if r['format'] == kind]
    sources = [ENSEMBLE / f'tail_{name}_samples.csv' for name in ('a', 'b')]
    samples = [r for path in sources for r in csv_rows(path, {'text', 'group', 'label'})]
    blocked = {r['text'] for rows in cohorts.values() for r in rows}
    groups = {r.get('group', r.get('pair_id')) for rows in cohorts.values() for r in rows}
    if any(r['text'] in blocked or r['group'] in groups for r in samples):
        raise ValueError('Training data overlap evaluation')
    code = load_module(RELEASE / 'model.py', 'early_exit_reference')
    model = code.Model().eval()
    state = torch.load(RELEASE / 'model.pt', weights_only=True, mmap=True, map_location='cpu')
    model.load_state_dict(state, strict=True)
    model._titles = code.CompactTitles(model.title_index.numpy().tobytes())
    device = choose_device(torch, args.device)
    model.base.neural.requires_grad_(False).to(device)
    print(f'Extracting layer-six embeddings for {len(samples):,} training titles on {device}', flush=True)
    vectors = extract(model.base.neural, [r['text'] for r in samples], device)
    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=500))
    with threadpool_limits(limits=4):
        classifier.fit(vectors, [r['label'] == 'NBC' for r in samples])
    if classifier[-1].n_iter_[0] >= classifier[-1].max_iter:
        raise ValueError('Early classifier did not converge')
    del vectors
    tuning = prepare(cohorts['threshold_tuning'], model, classifier, device)
    cutoffs = select(tuning)
    from math import exp, isfinite
    probabilities = [1 / (1 + exp(-x)) if isfinite(x) else None for x in cutoffs]
    print(f'Locked confidence thresholds: {dict(zip(PUBLISHERS, probabilities))}', flush=True)
    results = {}
    for name, records in cohorts.items():
        data = tuning if name == 'threshold_tuning' else prepare(records, model, classifier, device)
        results[name] = record(name, data, cutoffs, output)
    valid = all(r['candidate']['net_correct'] >= 0 and min(r['candidate']['recall_delta'].values()) >= 0
                for name, r in results.items() if name != 'threshold_tuning')
    model.base.neural.to('cpu')
    del model
    evaluator_path = ROOT / 'eval/eval_project_b.py'
    evaluator = load_module(evaluator_path, 'early_exit_evaluator')
    speed, package = verify_and_package(output, evaluator, state, classifier, cutoffs, results, args, valid)
    save_json(output / 'report.json', {
        'baseline_sha256': receipt['files']['model.pt']['sha256'],
        'training_sample_sha256': {p.name: digest(p) for p in sources},
        'training_labels': dict(Counter(r['label'] for r in samples)),
        'layer': EXIT_LAYER, 'thresholds': dict(zip(PUBLISHERS, probabilities)), 'passes_quality': valid,
        'required_relative_cpu_reduction': MIN_SPEEDUP, 'cpu_benchmark': speed, 'results': results, 'package': package,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--package', type=Path, default=PACKAGE)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    run(parser.parse_args())
