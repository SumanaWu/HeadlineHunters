"""Benchmark, verify, and conditionally package fused QKV and a CLS-only final layer."""

import argparse
from pathlib import Path
from random import Random
from shutil import copyfile
from statistics import median
from struct import unpack_from
from tempfile import TemporaryDirectory

import torch

from evaluate_v7_recent_stratified import OUTPUT as RECENT
from probe_v7_early_exit import MIN_SPEEDUP
from probe_v7_function_words import DISAGREEMENT, RELEASE, read_cohort
from train_v7 import ROOT, checked, load_module, save_json
from v7_data import csv_rows
from verify_release import digest, read_json


OUTPUT = ROOT / 'experiments/v7_fused_cls'
PACKAGE = ROOT / 'submission/v7_fox_to_nbc_fused_cls'

FUSED_ATTENTION = '''class BertSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(768, 3 * 768)

    def forward(self, x, mask, cls_only=False):
        batch, length, _ = x.shape
        query, key, value = (
            part.reshape(batch, length, 12, 64).transpose(1, 2)
            for part in self.qkv(x).split(768, dim=-1)
        )
        if cls_only:
            query = query[:, :, :1]
        context = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask[:, None, None, :].bool(), dropout_p=0.,
        )
        return context.transpose(1, 2).reshape(batch, query.shape[2], 768)


'''

CLS_ATTENTION = '''class BertAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.self = BertSelfAttention()
        self.output = BertResidual(768)

    def forward(self, x, mask, cls_only=False):
        residual = x[:, :1] if cls_only else x
        return self.output(self.self(x, mask, cls_only), residual)


'''

CLS_ENCODER = '''class BertLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = BertAttention()
        self.intermediate = BertIntermediate()
        self.output = BertResidual(3072)

    def forward(self, x, mask, cls_only=False):
        x = self.attention(x, mask, cls_only)
        return self.output(self.intermediate(x), x)


class BertEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.ModuleList(BertLayer() for _ in range(12))

    def forward(self, x, mask):
        for layer in self.layer[:-1]:
            x = layer(x, mask)
        return self.layer[-1](x, mask, cls_only=True)


'''


def optimized_source():
    source = (RELEASE / 'model.py').read_text(encoding='utf-8')
    for left, right, replacement in (
        ('BertSelfAttention', 'BertResidual', FUSED_ATTENTION),
        ('BertAttention', 'BertIntermediate', CLS_ATTENTION),
        ('BertLayer', 'BertPooler', CLS_ENCODER),
    ):
        start = source.index(f'class {left}(')
        stop = source.index(f'class {right}(', start)
        source = source[:start] + replacement + source[stop:]
    return source


def fused_state(state):
    output = state.copy()
    for layer in range(12):
        prefix = f'base.neural.bert.encoder.layer.{layer}.attention.self.'
        for suffix in ('weight', 'bias'):
            source = [output.pop(f'{prefix}{name}.{suffix}') for name in ('query', 'key', 'value')]
            output[f'{prefix}qkv.{suffix}'] = torch.cat(source, dim=0)
    return output


def reference_rows():
    baseline = 'single_direction'
    reference = read_json(DISAGREEMENT / 'directions_report.json')['cohorts']
    data, hashes = {}, {}
    for split in ('audit', 'calibration_holdout', 'recent'):
        path, records = read_cohort(split)
        hashes[split] = checked(path, reference[split]['input_sha256'])
        data[split] = [{**row, baseline: row['candidate'] if row['baseline'] == 'FoxNews' else 'NBC'}
                       for row in records]
    for name, folder in (('recent_strict', RECENT), ('recent_near', RECENT.with_name(RECENT.name + '_near'))):
        path = folder / 'predictions.csv'
        data[name] = list(csv_rows(path, {'text', 'label', baseline}))
        hashes[name] = digest(path)
    return data, hashes


def benchmark(evaluator, models, audit):
    selected = sorted(Random(197).sample(range(len(audit)), 1024))
    sample = [audit[i] for i in selected]
    titles = [row['text'] for row in sample]
    expected = [row['single_direction'] for row in sample]
    for model in models.values():
        model.predict(titles[:32])
    trials = {name: [] for name in models}
    differences = {name: [] for name in models}
    for mode_order in (('baseline', 'optimized'), ('optimized', 'baseline'), ('baseline', 'optimized')):
        for name in mode_order:
            labels, seconds, _ = evaluator._predict_in_batches(models[name], titles)
            mismatch = sum(p != ref for p, ref in zip(labels, expected, strict=True))
            trials[name].append(seconds)
            differences[name].append(mismatch)
            print(f'{name}: {seconds:.3f}s, {mismatch} prediction differences', flush=True)
    medians = {name: median(values) for name, values in trials.items()}
    return {'sample_rows': len(sample), 'batch_size': 32, 'torch_threads': torch.get_num_threads(),
            'seconds_per_trial': trials, 'median_seconds': medians,
            'median_ms_per_title': {name: 1000 * v / len(sample) for name, v in medians.items()},
            'relative_reduction': 1 - medians['optimized'] / medians['baseline'],
            'prediction_mismatches': differences}


def course_audit(evaluator, preprocessing, rows):
    path = ROOT / 'data/v5/audit.csv'
    checked(path, read_json(ROOT / 'data/v6_reproduction/frozen_corpus_manifest.json')['files']['audit.csv'])
    truth, masked = evaluator._hide_answers(str(path))
    try:
        titles, _ = preprocessing.prepare_data(masked)
    finally:
        Path(masked).unlink()
    if titles != [r['text'] for r in rows] or truth != [r['label'] for r in rows]:
        raise ValueError('Audit rows do not match the course preprocessing')


def verify(evaluator, model, data, indexed, output):
    results = {}
    for split, rows in data.items():
        predicted, seconds, average = evaluator._predict_in_batches(model, [r['text'] for r in rows])
        differences = [(i + 1, row['single_direction'], label)
                       for i, (label, row) in enumerate(zip(predicted, rows, strict=True))
                       if label != row['single_direction']]
        results[split] = {'rows': len(rows), 'seconds_cpu': seconds, 'mean_ms': average,
                          'changed_predictions': len(differences), 'accuracy': evaluator.accuracy_robust(
                              predicted, [r['label'] for r in rows],
                          )}
        print(f'{split}: {len(rows):,} titles, {len(differences)} prediction changes', flush=True)
        if differences:
            save_json(output / f'{split}_prediction_differences.json', differences)
    titles = [title for title, _ in indexed]
    expected = [label for _, label in indexed]
    values, _, _ = evaluator._predict_in_batches(model, titles)
    results['index_hits'] = {'rows': len(indexed), 'changed_predictions': sum(
        a != b for a, b in zip(values, expected, strict=True)
    )}
    return results


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    receipt = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    hashes = {name: checked(RELEASE / name, item['sha256']) for name, item in receipt['files'].items()}
    release = read_json(ROOT / 'results/release_manifest.json')
    evaluator_file = ROOT / 'eval/eval_project_b.py'
    checked(evaluator_file, release['frozen_inputs']['eval/eval_project_b.py'])
    evaluator = load_module(evaluator_file, 'fused_cls_course')
    state = torch.load(RELEASE / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    optimized = fused_state(state)
    data, input_hashes = reference_rows()
    with TemporaryDirectory(dir=args.package.parent) as temporary:
        stage = Path(temporary) / 'package'
        stage.mkdir()
        new_code = stage / 'model.py'
        new_code.write_text(optimized_source(), encoding='utf-8')
        preproc = stage / 'preprocess.py'
        copyfile(RELEASE / 'preprocess.py', preproc)
        prec = evaluator._dynamic_import(str(preproc), 'fused_cls_preprocessor')
        course_audit(evaluator, prec, data['audit'])
        base_code = evaluator._dynamic_import(str(RELEASE / 'model.py'), 'fused_cls_baseline')
        next_code = evaluator._dynamic_import(str(new_code), 'fused_cls_optimized')
        models = {name: evaluator._instantiate_model(code).eval()
                  for name, code in (('baseline', base_code), ('optimized', next_code))}
        models['baseline'].load_state_dict(state, strict=True)
        models['optimized'].load_state_dict(optimized, strict=True)
        timing = benchmark(evaluator, models, data['audit'])
        index = models['baseline']._titles
        indexed = []
        for i in Random(722).sample(range(index.entries), 256):
            left, right = unpack_from('<II', index.data, 4 + 4 * i)
            title = index.data[index.keys + left:index.keys + right].decode('utf-8')
            indexed.append((title, index.get(title)))
        assert models['baseline'].predict([t for t, _ in indexed]) == [label for _, label in indexed]
        new_model = models.pop('optimized')
        del models, state

        candidate = timing['relative_reduction'] >= MIN_SPEEDUP and not any(
            count for values in timing['prediction_mismatches'].values() for count in values
        )
        if candidate:
            torch.save(optimized, stage / 'model.pt')
            new_model = evaluator._load_checkpoint(evaluator._instantiate_model(next_code), str(stage / 'model.pt'))
        assert new_model.predict([]) == []
        results = verify(evaluator, new_model, data, indexed, output)
        identical = all(not result['changed_predictions'] for result in results.values())
        package = None
        if candidate and identical:
            if args.package.exists():
                raise FileExistsError(args.package)
            package = {'directory': str(args.package.resolve()), 'files': {
                p.name: {'sha256': digest(p), 'bytes': p.stat().st_size} for p in stage.iterdir()
            }}
            stage.rename(args.package)
        save_json(output / 'report.json', {'baseline_sha256': hashes, 'input_sha256': input_hashes,
                                          'minimum_relative_reduction': MIN_SPEEDUP,
                                          'cpu_benchmark': timing, 'verification': results,
                                          'identical': identical, 'package': package})
        print(f'CPU reduction {timing["relative_reduction"]:.2%}, exact labels: {identical}, '
              f'packaged: {bool(package)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--package', type=Path, default=PACKAGE)
    run(parser.parse_args())
