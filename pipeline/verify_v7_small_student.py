"""Benchmark the distilled student and export a candidate only after quality checks."""

import argparse
from math import log
from pathlib import Path
from random import Random
from shutil import copyfile
from statistics import median
from tempfile import TemporaryDirectory

import torch

from probe_v7_early_exit import MIN_SPEEDUP
from probe_v7_function_words import DISAGREEMENT, RELEASE
from train_v7 import ROOT, checked, load_module, save_json
from train_v7_small_student import METHODS, OUTPUT
from v7_data import PUBLISHERS, csv_rows
from verify_release import digest, read_json


STUDENT = '''

class Model(nn.Module):
    tokenize = TokenizerBase.tokenize
    predict = Model.predict

    def __init__(self, weights_path=None):
        super().__init__()
        torch.set_num_threads(4)
        self.student = Student()
        self.register_buffer('vocabulary', torch.empty(VOCABULARY_BYTES, dtype=torch.uint8))
        self.register_buffer('title_index', torch.empty(INDEX_BYTES, dtype=torch.uint8))
        self._vocab = None
        self._titles = None

    def _fallback(self, texts):
        ids, mask = self.tokenize(texts)
        return ['NBC' if value else 'FoxNews' for value in (self.student(ids, mask) > 0).tolist()]
'''

CASCADE = '''

class Model(Model):
    def __init__(self, weights_path=None):
        super().__init__(weights_path=weights_path)
        self.student = Student()
        self.register_buffer('student_cutoffs', torch.empty(2, dtype=torch.float64))

    def _fallback(self, texts):
        ids, mask = self.base.neural.tokenize(texts)
        scores = self.student(ids, mask).numpy()
        fox, nbc = self.student_cutoffs.tolist()
        pending = np.flatnonzero((scores >= -fox) & (scores <= nbc))
        output = ['NBC' if value else 'FoxNews' for value in (scores > 0)]
        if len(pending):
            selected = torch.from_numpy(pending)
            width = int(mask[selected].sum(dim=1).max())
            tokenized = ids[selected, :width], mask[selected, :width]
            fallback = self._teacher_fallback([texts[i] for i in pending], tokenized)
            for i, label in zip(pending, fallback):
                output[i] = label
        return output
'''


def source_for(mode):
    source = (RELEASE / 'model.py').read_text(encoding='utf-8')
    student = Path(__file__).with_name('v7_student_runtime.py').read_text(encoding='utf-8')
    if mode == 'cascade':
        signature = '        def _fallback(self, texts):'
        tokenization = '            ids, mask = base.neural.tokenize(texts)'
        if source.count(signature) != 1 or source.count(tokenization) != 1:
            raise ValueError('Cannot locate the teacher fallback')
        source = source.replace(signature, '        def _teacher_fallback(self, texts, tokenized):')
        source = source.replace(tokenization, '            ids, mask = tokenized')
    return source + '\n\n' + student + (CASCADE if mode == 'cascade' else STUDENT)


def verify(evaluator, model, mode, splits, output, stage):
    audit = ROOT / 'data/v5/audit.csv'
    checked(audit, read_json(ROOT / 'data/v6_reproduction/frozen_corpus_manifest.json')['files']['audit.csv'])
    expected_truth, masked = evaluator._hide_answers(str(audit))
    preprocess = evaluator._dynamic_import(str(stage / 'preprocess.py'), 'student_course_preprocess')
    try:
        expected_titles, _ = preprocess.prepare_data(masked)
    finally:
        Path(masked).unlink()
    receipt = {}
    for split in splits:
        rows = list(csv_rows(output / f'{split}_predictions.csv', {'text', 'label', mode}))
        titles, truth = [[row[k] for row in rows] for k in ('text', 'label')]
        if split == 'audit' and (titles != expected_titles or truth != expected_truth):
            raise ValueError('Audit inputs differ from course preprocessing')
        labels, seconds, average = evaluator._predict_in_batches(model, titles)
        mismatch = sum(p != r[mode] for p, r in zip(labels, rows, strict=True))
        print('Full CPU verification', split, mismatch, flush=True)
        receipt[split] = {'rows': len(rows), 'accuracy': evaluator.accuracy_robust(labels, truth),
                          'cpu_seconds': seconds, 'mean_ms': average, 'prediction_mismatches': mismatch}
        if mismatch:
            return False, receipt
    return True, receipt


def run(output):
    scores_path = output / 'scores.json'
    report = read_json(scores_path)
    base_receipt = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    for name, meta in base_receipt['files'].items():
        checked(RELEASE / name, meta['sha256'])
    checked(RELEASE / 'model.pt', report['training']['teacher_sha256'])
    evaluator = load_module(ROOT / 'eval/eval_project_b.py', 'student_benchmark_evaluator')
    states = {'baseline': torch.load(RELEASE / 'model.pt', map_location='cpu', weights_only=True, mmap=True)}
    student_path = output / 'student.pt'
    student = {f'student.{key}': value for key, value in
               torch.load(student_path, map_location='cpu', weights_only=True, mmap=True).items()}
    teacher = states['baseline']
    cutoffs = [report['confidence'][name] for name in PUBLISHERS]
    states['student'] = {**student, 'vocabulary': teacher['base.neural.vocabulary'],
                         'title_index': teacher['title_index']}
    states['cascade'] = {**teacher, **student, 'student_cutoffs': torch.tensor([
        float('inf') if cutoff is None else log(cutoff / (1 - cutoff)) for cutoff in cutoffs
    ], dtype=torch.float64)}
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        modules = {'baseline': evaluator._dynamic_import(str(RELEASE / 'model.py'), 'small_teacher_for_cpu')}
        for mode in METHODS[1:]:
            path = stage / f'{mode}.py'
            path.write_text(source_for(mode), encoding='utf-8')
            modules[mode] = evaluator._dynamic_import(str(path), f'{mode}_for_cpu')
        models = {mode: evaluator._instantiate_model(code).eval() for mode, code in modules.items()}
        for mode, model in models.items():
            model.load_state_dict(states[mode], strict=True)
            assert model.predict([]) == []
        rows = list(csv_rows(output / 'audit_predictions.csv', {'text', *METHODS}))
        indices = sorted(Random(197).sample(range(len(rows)), 768))
        sample = [rows[i] for i in indices]
        texts = [r['text'] for r in sample]
        for model in models.values():
            model.predict(texts[:32])
        trials = {name: [] for name in models}
        differences = {}
        for shift in range(len(METHODS)):
            for mode in METHODS[shift:] + METHODS[:shift]:
                predicted, seconds, _ = evaluator._predict_in_batches(models[mode], texts)
                mismatch = sum(p != r[mode] for p, r in zip(predicted, sample, strict=True))
                differences[mode] = max(mismatch, differences.get(mode, 0))
                trials[mode].append(seconds)
                print(f'CPU {mode}: {seconds:.3f}s, {mismatch} prediction differences', flush=True)
        medians = {mode: median(values) for mode, values in trials.items()}
        splits = [split for split in report['results'] if split != 'threshold_tuning']
        passes = {
            mode: all(report['results'][split]['metrics'][mode]['net_correct'] >= 0
                      and min(report['results'][split]['metrics'][mode]['recall_delta'].values()) >= 0
                      for split in splits)
            for mode in METHODS[1:]
        }
        drops = {mode: 1 - elapsed / medians['baseline'] for mode, elapsed in medians.items()}
        valid = [mode for mode in METHODS[1:] if passes[mode] and drops[mode] >= MIN_SPEEDUP
                 and not differences[mode] and not differences['baseline']]
        benchmark = {'sample_rows': len(sample), 'times_seconds': trials, 'median_seconds': medians,
                     'median_ms_per_title': {mode: value * 1000 / len(sample) for mode, value in medians.items()},
                     'relative_reduction': drops, 'prediction_mismatches_vs_scores': differences}
        package = None
        if valid:
            mode = min(valid, key=medians.get)
            publish = ROOT / f'submission/v7_distilled_{mode}'
            if publish.exists():
                raise FileExistsError(publish)
            work = stage / 'publish'
            work.mkdir()
            copyfile(stage / f'{mode}.py', work / 'model.py')
            copyfile(RELEASE / 'preprocess.py', work / 'preprocess.py')
            torch.save(states[mode], work / 'model.pt')
            loaded = evaluator._load_checkpoint(evaluator._instantiate_model(modules[mode]), str(work / 'model.pt'))
            verified, validation = verify(evaluator, loaded, mode, splits, output, work)
            package = {'mode': mode, 'verified': verified, 'validation': validation}
            if verified:
                package['files'] = {file.name: {'sha256': digest(file), 'bytes': file.stat().st_size}
                                    for file in work.iterdir()}
                work.rename(publish)
                package['directory'] = str(publish)
        save_json(output / 'report.json', {**report, 'student_checkpoint_sha256': digest(student_path),
                                          'cpu_benchmark': benchmark, 'passes_quality': passes,
                                          'minimum_relative_speed_reduction': MIN_SPEEDUP, 'package': package})
        print(f'Quality gates: {passes}; package: {package is not None and package["verified"]}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args().output)
