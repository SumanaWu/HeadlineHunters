"""Compare two matched sparse classifiers without opening calibration or audit."""

import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from prepare import LABELS, check_budget, digest, read, receipt


def measure(y, prediction):
    import numpy as np

    n = len(y)
    hits = int((y == prediction).sum())
    a = hits / n
    z = 1.959963984540054
    center = (a + z * z / (2 * n)) / (1 + z * z / n)
    span = z * math.sqrt(a * (1 - a) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    result = {'rows': n, 'correct': hits, 'errors': n - hits, 'accuracy': a,
              'accuracy_wilson95': [max(0., center - span), min(1., center + span)], 'labels': {}}
    for i, label in enumerate(LABELS):
        actual = y == i
        guessed = prediction == i
        tp = int((actual & guessed).sum())
        support, total_guessed = int(actual.sum()), int(guessed.sum())
        result['labels'][label] = {
            'support': support, 'recall': tp / support if support else None,
            'precision': tp / total_guessed if total_guessed else None,
            'f1': 2 * tp / (support + total_guessed) if support + total_guessed else None,
            'predicted': {label: tp, LABELS[1 - i]: support - tp},
        }
    return result


def paired(y, a, b, groups):
    import numpy as np
    from scipy.stats import binomtest

    delta = (b == y).astype(np.int8) - (a == y).astype(np.int8)
    _, inverse = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inverse)
    sums = np.bincount(inverse, weights=delta)
    sample = np.random.default_rng(42)
    draws = np.concatenate([
        ((sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)))
        for idx in (sample.integers(len(sizes), size=(min(100, 5000 - start), len(sizes)))
                    for start in range(0, 5000, 100))
    ])
    fixed, harmed = int((delta > 0).sum()), int((delta < 0).sum())
    return {'fixed': fixed, 'new_errors': harmed, 'net_correct': fixed - harmed,
            'delta_pp': 100 * float(delta.mean()), 'group_bootstrap95_pp': (100 * np.quantile(draws, [.025, .975])).tolist(),
            'mcnemar_exact_p': binomtest(fixed, fixed + harmed).pvalue if fixed + harmed else 1.}


def worker(args):
    import json
    import resource
    import warnings

    import joblib
    import numpy as np
    from scipy.sparse import hstack
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    from sklearn.svm import LinearSVC
    from threadpoolctl import threadpool_limits

    split = args.split
    lock_path = split / 'split_receipt.json'
    lock = json.loads(lock_path.read_text())
    if lock['status'] != 'ready':
        raise ValueError('Preparation did not produce an eligible exploratory split')
    for role in ('train', 'dev'):
        if digest(split / f'{role}.csv') != lock['files'][role]['sha256']:
            raise ValueError(f'Changed split {role}')
    train = list(read(split / 'train.csv'))
    dev = list(read(split / 'dev.csv'))
    if args.preflight:
        train, dev = train[:2000], dev[:512]

    def columns(rows):
        return [row['title'] for row in rows], np.array([LABELS.index(row['label']) for row in rows])

    train_titles, y_train = columns(train)
    titles, y = columns(dev)
    if set(y_train) != {0, 1} or np.bincount(y_train)[0] != np.bincount(y_train)[1]:
        raise ValueError('Training rows must be balanced')
    start = time.monotonic()
    settings = dict(dtype=np.float32, max_features=200000, min_df=2, sublinear_tf=True)
    word = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), **settings)
    char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), **settings)
    timings, classifiers, predictions, margins = {}, {}, {}, {}

    def classify(name, x_train, vectorize):
        check_budget(args.deadline)
        mark = time.monotonic()
        classifier = LinearSVC(C=1.0, dual='auto', random_state=42, max_iter=3000)
        with warnings.catch_warnings():
            warnings.filterwarnings('error', category=ConvergenceWarning)
            classifier.fit(x_train, y_train)
        timings[f'{name}_fit_s'] = time.monotonic() - mark
        classifiers[name] = classifier
        check_budget(args.deadline)
        mark = time.monotonic()
        scores = np.asarray(classifier.decision_function(vectorize(titles)))
        timings[f'{name}_dev_infer_s'] = time.monotonic() - mark
        if not np.isfinite(scores).all():
            raise ValueError(f'Non-finite scores in {name}')
        margins[name] = scores
        predictions[name] = (scores > 0).astype(np.int8)

    def join(w, c):
        return normalize(hstack((w, c), format='csr'), copy=False)

    with threadpool_limits(limits=4):
        w_train = word.fit_transform(train_titles)
        timings['word_vectorizer_fit_s'] = time.monotonic() - start
        classify('word', w_train, word.transform)
        mark = time.monotonic()
        c_train = char.fit_transform(train_titles)
        j_train = join(w_train, c_train)
        timings['character_vectorizer_and_join_fit_s'] = time.monotonic() - mark
        del w_train, c_train
        classify('word_char', j_train, lambda text: join(word.transform(text), char.transform(text)))
        del j_train

    result = {'status': 'complete', 'train_rows': len(train), 'dev_rows': len(dev), 'threads': 4,
              'snapshot': lock['source'], 'split_sha256': digest(lock_path), 'seed': 42,
              'strict_date_matching': lock['used_strict_date_matching'], 'audit_scored': False,
              'feature_count': {'word': len(word.vocabulary_), 'char': len(char.vocabulary_)},
              'parameters': {'word': [1, 2], 'char_wb': [3, 5], 'min_df': 2, 'max_features_per_channel': 200000,
                             'norm': 'l2', 'sublinear_tf': True, 'dtype': 'float32', 'C': 1., 'max_iter': 3000},
              'timings': timings, 'modeling_seconds': time.monotonic() - start}
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result['peak_rss_bytes'] = ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        receipt(args.output / 'preflight.json', result)
        return

    result['models'] = {key: measure(y, value) for key, value in predictions.items()}
    result['paired'] = paired(y, predictions['word'], predictions['word_char'], [row['group'] for row in dev])
    result['length_slices'] = {}
    lengths = np.array([row['length'] for row in dev])
    for length in sorted(set(lengths)):
        mask = lengths == length
        result['length_slices'][length] = {key: measure(y[mask], value[mask]) for key, value in predictions.items()}
    result['date_coverage'] = {label: sum(bool(row['published_year']) and row['label'] == label for row in dev)
                               for label in LABELS}
    result['recall_delta_pp'] = {
        label: 100 * (result['models']['word_char']['labels'][label]['recall'] - result['models']['word']['labels'][label]['recall'])
        for label in LABELS}
    result['guards'] = {
        'date_matched_development': result['strict_date_matching'],
        'minimum_accuracy_gain': result['paired']['delta_pp'] >= .5,
        'positive_lower_confidence_bound': result['paired']['group_bootstrap95_pp'][0] > 0,
        'publisher_recall_floor': min(result['recall_delta_pp'].values()) >= -.5 - 1e-9,
    }
    result['advance_to_full_training'] = all(result['guards'].values())
    pred_path = args.output / 'dev_predictions.csv'
    with pred_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('row_id', 'group', 'expected', 'word', 'word_char', 'word_margin', 'word_char_margin', 'length'))
        writer.writerows((row['row_id'], row['group'], row['label'], LABELS[a], LABELS[b], float(ma), float(mb), row['length'])
                         for row, a, b, ma, mb in zip(dev, predictions['word'], predictions['word_char'],
                                                       margins['word'], margins['word_char']))
    wpath, jpath = args.output / 'word.joblib', args.output / 'word_char.joblib'
    joblib.dump({'word': word, 'classifier': classifiers['word']}, wpath, compress=3)
    joblib.dump({'word': word, 'char': char, 'classifier': classifiers['word_char']}, jpath, compress=3)
    result['artifact_sha256'] = {p.name: digest(p) for p in (pred_path, wpath, jpath)}
    receipt(args.output / 'comparison.json', result)
    print(json.dumps({k: result[k] for k in ('paired', 'guards', 'recall_delta_pp', 'advance_to_full_training')}), flush=True)


def supervise(args):
    import json

    args.output.mkdir(parents=True, exist_ok=True)
    decision_path = args.output / 'run.json'
    if decision_path.exists():
        raise FileExistsError(f'Preserve the previous run: {decision_path}')
    base = [sys.executable, '-Bu', str(Path(__file__).resolve()), '--worker', '--split', str(args.split),
            '--output', str(args.output), '--deadline', str(args.deadline)]
    env = {**os.environ, 'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'VECLIB_MAXIMUM_THREADS': '4'}
    start = time.monotonic()
    status = {'status': 'incomplete'}
    try:
        if args.deadline - time.time() < 40:
            status['status'] = 'insufficient_time_for_preflight'
            return
        subprocess.run([*base, '--preflight'], check=True, timeout=min(60, args.deadline - time.time() - 5), env=env)
        profile = json.loads((args.output / 'preflight.json').read_text())
        predicted = profile['modeling_seconds'] * 15 + 15
        status['projected_full_seconds'] = predicted
        if predicted > args.deadline - time.time() - 5 or profile['peak_rss_bytes'] >= 2 * (1 << 30):
            status['status'] = 'preflight_budget_stop'
            return
        subprocess.run(base, check=True, timeout=args.deadline - time.time() - 3, env=env)
        status['status'] = 'complete'
    except subprocess.TimeoutExpired as error:
        status.update(status='timeout', timeout=error.timeout)
    except subprocess.CalledProcessError as error:
        status.update(status='failed', child_exit_code=error.returncode)
        raise
    finally:
        status['seconds'] = time.monotonic() - start
        receipt(decision_path, status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deadline', type=float, default=time.time() + 540)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parsed = parser.parse_args()
    (worker if parsed.worker else supervise)(parsed)
