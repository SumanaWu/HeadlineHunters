"""Run cold CPU workloads through the official evaluator in child processes."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time

import torch

from evaluate_v5 import load_module
from prepare_v5 import digest, read

ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = ROOT/'Final Proj B/eval_project_b.py'
FILES = ('model.py', 'preprocess.py', 'model.pt')
WORKLOADS = (('all_hit', 100), ('all_miss', 0), ('90pct_hit', 90))


def peak_bytes():
    if os.name != 'nt':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in
            ('peak', 'current', 'peak_paged', 'paged', 'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile')
        ]

    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = wintypes.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    if not query(process(), ctypes.byref(counters), counters.size):
        raise OSError('Could not measure process memory')
    return counters.peak


def worker(package, csv_path, threads):
    evaluator = load_module('benchmark_evaluator', EVALUATOR)
    model = evaluator._instantiate_model(load_module('benchmark_model', package/'model.py'))
    state = torch.load(package/'model.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.eval()
    torch.set_num_threads(threads)
    labels, hidden = evaluator._hide_answers(str(csv_path))
    try:
        inputs, _ = load_module('benchmark_preprocess', package/'preprocess.py').prepare_data(hidden)
    finally:
        os.unlink(hidden)
    if len(inputs) != len(labels):
        raise ValueError('Preprocessor changed row count')
    predictions, inference, average = evaluator._predict_in_batches(model, inputs, batch_size=32)
    index = getattr(model, '_titles', None) or {}
    print(json.dumps({'rows':len(labels), 'hits':sum(title in index for title in inputs),
                      'prediction_sha256':hashlib.sha256(json.dumps(predictions).encode()).hexdigest(),
                      'inference_s':inference, 'avg_ms':average, 'peak_ram_bytes':peak_bytes(),
                      'accuracy':evaluator.accuracy_robust(predictions, labels)}))


def build_cases(data, temp, measurements):
    # Use the exact intersection of the v4 and v5 training-title indexes for speed comparisons.
    def sort_key(row):
        return hashlib.sha256(row['text'].encode()).digest()

    dev = sorted(read(data/'dev.csv'), key=sort_key)
    largest = max(size for _, size, _ in measurements)
    hits = []
    dev_keys = {row['text'] for row in dev}
    new_keys = {row['text'] for row in read(data/'index.csv')}
    for row in read(ROOT/'data/v4/train.csv'):
        if row['text'] not in dev_keys and row['text'] in new_keys:
            hits.append(row)
            if len(hits) == largest:
                break
    if len(hits) < largest or not dev:
        raise ValueError('Incomplete benchmark source')
    cases = []
    for case, size, n_hits in measurements:
        path = temp/f'{case}.csv'
        rows = hits[:n_hits] + [dev[i%len(dev)] for i in range(size-n_hits)]
        random.Random(42).shuffle(rows)
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['url'])
            writer.writerows([row['url']] for row in rows)
        cases.append((n_hits, path))
    return cases


def benchmark(package, data, output, threads, repeats, sizes, indexed):
    if torch.__version__ != '2.9.1+cpu' or torch.cuda.is_available():
        raise RuntimeError('Run acceptance using the CPU-only PyTorch 2.9.1 environment')
    checks = {}
    for name in FILES:
        checks[name] = {'sha256': digest(package/name), 'size_bytes': (package/name).stat().st_size}
    metadata = {'platform':platform.platform(), 'torch':torch.__version__, 'threads':threads,
                'package':str(package), 'files':checks}
    report = {**metadata, 'groups':{}}
    if output.exists():
        saved = json.loads(output.read_text(encoding='utf-8'))
        if any(saved.get(key) != value for key, value in metadata.items()):
            raise ValueError(f'Benchmark inputs changed. Use a new report path: {output}')
        report = saved
    pending = []
    for size in sizes:
        for kind, hit_percent in WORKLOADS:
            case = f'{kind}_{size}'
            n_hits = size*hit_percent//100
            saved_runs = report['groups'].get(case, {}).get('trials', [])
            if len(saved_runs) == repeats and all(
                trial['rows'] == size and trial['hits'] == (n_hits if indexed else 0)
                for trial in saved_runs
            ):
                continue
            pending.append((case, size, n_hits))
    if not pending:
        print(f'Reused completed benchmark: {output}', flush=True)
        return
    partial = report.setdefault('trial_progress', {})
    output.parent.mkdir(parents=True, exist_ok=True)
    def save_report():
        temporary_report = output.with_suffix('.tmp')
        temporary_report.write_text(json.dumps(report, indent=2), encoding='utf-8')
        temporary_report.replace(output)
    with tempfile.TemporaryDirectory() as temporary:
        cases = build_cases(data, Path(temporary), pending)
        for n_hits, path in cases:
            runs = partial.get(path.stem, [])
            runs = [run for run in runs[:repeats] if run['rows']==int(path.stem.rsplit('_',1)[1])
                    and run['hits']==(n_hits if indexed else 0)]
            partial[path.stem] = runs
            for trial in range(len(runs),repeats):
                start = time.perf_counter()
                env = dict(os.environ, PYTHONUTF8='1', HR_V5_BENCH_CSV=str(path))
                command = [sys.executable, __file__, str(package), str(data), str(output),
                           '--threads', str(threads), '--child']
                result = subprocess.run(command, capture_output=True, text=True, env=env, timeout=420)
                if result.returncode:
                    raise RuntimeError(f'{path.stem}, trial {trial+1}: {result.stderr.strip() or result.stdout.strip()}')
                run = json.loads(result.stdout.strip().splitlines()[-1])
                run['cold_s'] = time.perf_counter()-start
                if indexed and run['hits'] != n_hits:
                    raise ValueError(f'{path.stem}: expected {n_hits} hits, got {run["hits"]}')
                runs.append(run)
                print(path.stem, trial+1, run, flush=True)
                save_report()
            report['groups'][path.stem] = {
                'trials':runs, 'median_cold_s':statistics.median(r['cold_s'] for r in runs),
                'worst_cold_s':max(r['cold_s'] for r in runs),
                'median_inference_s':statistics.median(r['inference_s'] for r in runs),
            }
            partial.pop(path.stem,None)
            save_report()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('package', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--sizes', type=int, nargs='+', default=[8000,16000])
    parser.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--no-index', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.threads <= (os.cpu_count() or 4):
        parser.error('Thread count must be positive and available on this host')
    if args.child:
        worker(args.package, Path(os.environ['HR_V5_BENCH_CSV']), args.threads)
    else:
        benchmark(args.package, args.data, args.output, args.threads, args.repeats, args.sizes, not args.no_index)
