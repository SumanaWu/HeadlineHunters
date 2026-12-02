"""Mine v7 hard examples, fine-tune once, and compare three tail updates."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import json
from pathlib import Path
from random import Random

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import torch

from evaluate_v8 import DEFAULT_V7, load_v7, read_frozen
from train_v7 import ROOT, BATCH_SIZE, checked, compare, inputs, load_module, save_json, train_arm
from train_v8 import DEFAULT_DATA, choose_device
from v7_data import PUBLISHERS, csv_rows, news_format
from verify_release import digest, read_json

GROUPS = (('FoxNews', 'article'), ('NBC', 'article'), ('NBC', 'video'))
FRACTIONS = {'25%': 0.25, '50%': 0.5, '100%': 1.0}
DEFAULT_RUN = ROOT / 'experiments/v7_hard'
DEFAULT_EXCLUDE = ROOT / 'experiments/v7/control_samples.csv'
DEFAULT_PROBE = ROOT / 'experiments/v7/recent_probe_predictions.csv'


def sample_pool(path, excluded_path, per_nbc_format, seed, *, include_year=False):
    rng = Random(seed)
    excluded = {row['group'] for row in csv_rows(excluded_path, {'group'})}
    pools = defaultdict(list)
    counts = Counter()
    quotas = {group: per_nbc_format * (4 if group[0] == 'FoxNews' else 2) for group in GROUPS}
    fields = {'url', 'text', 'group', 'label', 'split', 'sitemap_type'}
    for row in csv_rows(path, fields | {'lastmod'} if include_year else fields):
        if row['split'] != 'train' or not row['text'] or not row['group'] or row['group'] in excluded:
            continue
        label = row['label']
        fmt = news_format(row['url'], row['sitemap_type'])
        group = label, fmt
        if group not in quotas:
            continue
        counts[group] += 1
        sample = (row['url'], row['text'].replace('-', ' '), label, fmt, row['group'])
        if include_year:
            year = row['lastmod'][:4]
            sample += (year if year.isdecimal() else '',)
        limit = 2 * quotas[group]
        pool = pools[group]
        if len(pool) < limit:
            pool.append(sample)
        else:
            position = rng.randrange(counts[group])
            if position < limit:
                pool[position] = sample
    selected = []
    used = set()
    for group, quota in quotas.items():
        pool = pools[group]
        rng.shuffle(pool)
        total = 0
        for sample in pool:
            if sample[4] in used:
                continue
            used.add(sample[4])
            selected.append(sample)
            total += 1
            if total == quota:
                break
        if total != quota:
            raise ValueError(f'Insufficient unique groups for {group}: {total}/{quota}')
    rng.shuffle(selected)
    return selected


def pick_training(pool, margins, per_nbc_format, seed):
    rng = Random(seed + 1)
    result = []
    for label, fmt in GROUPS:
        indices = [i for i, row in enumerate(pool) if row[2:4] == (label, fmt)]
        quota = per_nbc_format * (2 if label == 'FoxNews' else 1)
        # Mistakes and near-boundary items are selected separately to keep each represented.
        errors = [i for i in indices if (margins[i] > 0) != (label == 'NBC')]
        rng.shuffle(errors)
        errors = errors[:quota // 5]
        used = set(errors)
        uncertain = sorted((i for i in indices if i not in used), key=lambda i: abs(margins[i]))
        uncertain = uncertain[:2 * quota // 5]
        used.update(uncertain)
        random_rows = [i for i in indices if i not in used]
        rng.shuffle(random_rows)
        random_rows = random_rows[:quota - len(used)]
        for category, chosen in (('error', errors), ('near_boundary', uncertain), ('random', random_rows)):
            result.extend((*pool[i], float(margins[i]), category) for i in chosen)
    rng.shuffle(result)
    return result


def tail_candidates(initial, trained):
    return {name: trained if fraction == 1 else
            {key: torch.lerp(initial[key], value, fraction) for key, value in trained.items()}
            for name, fraction in FRACTIONS.items()}


class SharedScorer:
    def __init__(self, baseline, device, candidates=()):
        self.baseline = baseline
        self.base = baseline.base
        self.device = device
        neural = self.base.neural
        self.neural = neural.eval()
        self.bert = neural.bert
        self.branches = {'v7': (self.bert.encoder.layer[-1], self.bert.pooler, neural.classifier)}
        for name, state in dict(candidates).items():
            modules = []
            for prefix, module in zip(
                ('base.neural.bert.encoder.layer.11.', 'base.neural.bert.pooler.', 'base.neural.classifier.'),
                self.branches['v7'],
            ):
                duplicate = deepcopy(module)
                duplicate.load_state_dict({
                    key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)
                }, strict=True)
                modules.append(duplicate.to(device).eval())
            self.branches[name] = modules
        self.neural.to(device)
        metadata = json.loads(self.base.linear_metadata.numpy().tobytes())
        self.vectorizer = TfidfVectorizer(vocabulary=metadata['vocabulary'], **metadata['config'])
        self.vectorizer.idf_ = self.base.linear_idf.numpy()

    @torch.inference_mode()
    def score(self, titles, *, use_index, batch_size=BATCH_SIZE, v7_components=False):
        scores = {name: np.zeros(len(titles)) for name in self.branches}
        if v7_components:
            scores.update(bert=np.zeros(len(titles)), svm=np.zeros(len(titles)))
            scores.update({f'{name}_bert': np.zeros(len(titles)) for name in self.branches if name != 'v7'})
        hits = [self.baseline._titles.get(text) if use_index else None for text in titles]
        missing = [i for i, hit in enumerate(hits) if hit is None]
        for offset in range(0, len(missing), batch_size):
            indices = missing[offset:offset + batch_size]
            texts = [titles[i] for i in indices]
            base = self.base
            linear = np.asarray(self.vectorizer.transform(texts) @ base.linear_coef.numpy()).ravel()
            linear += base.linear_intercept.item()
            weighted_linear = linear * base.mix_weight[1].item()
            ids, mask = self.neural.tokenize(texts)
            ids, mask = ids.to(self.device), mask.to(self.device)
            hidden = self.bert.embeddings(ids)
            for layer in self.bert.encoder.layer[:-1]:
                hidden = layer(hidden, mask)
            for name, (tail, pooler, classifier) in self.branches.items():
                logits = classifier(pooler(tail(hidden, mask)))
                neural = (logits[:, 1] - logits[:, 0]).cpu().numpy()
                weighted_neural = neural * base.mix_weight[0].item()
                scores[name][indices] = weighted_neural + weighted_linear + base.mix_intercept.item()
                if v7_components:
                    scores['bert' if name == 'v7' else f'{name}_bert'][indices] = weighted_neural
            if v7_components:
                scores['svm'][indices] = weighted_linear
            if not use_index and offset and (offset // batch_size) % 128 == 0:
                print(f'Mined {offset:,}/{len(missing):,} margins', flush=True)
        return scores, hits


def write_evaluation(path, rows, scores, hits):
    predictions = {name: [hit or PUBLISHERS[int(score > 0)] for hit, score in zip(hits, values)]
                   for name, values in scores.items()}
    methods = list(predictions)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'group', 'index_hit', *methods))
        for i, row in enumerate(rows):
            writer.writerow((*row, hits[i] or '', *(predictions[name][i] for name in methods)))
    output = {}
    for name, labels in predictions.items():
        result = compare(rows, labels, predictions['v7'], None)
        result.pop('inference_seconds')
        output[name] = result
        print(f'{path.stem} {name}: {result["accuracy"]:.2%} '
              f'Fox={result["recall"]["FoxNews"]:.2%} net={result["net_correct"]:+}', flush=True)
    return output


def choose_candidate(calibration):
    # Prefer the smallest update on a tie, so v7 wins if accuracy does not improve.
    eligible = [name for name, result in calibration.items() if result['recall_delta']['FoxNews'] >= 0]
    return max(eligible, key=lambda name: calibration[name]['correct'])


def run(args):
    if args.per_nbc_format < 8 or args.per_nbc_format % 8:
        raise ValueError('--per-nbc-format must be a positive multiple of 8')
    hashes, release = inputs(args.dataset_dir, ['train.csv', 'calibration.csv', 'audit.csv'])
    model, baseline_hash = load_v7(args.v7)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    evaluator_path = ROOT / 'eval/eval_project_b.py'
    checked(evaluator_path, release['frozen_inputs']['eval/eval_project_b.py'])
    evaluator = load_module(evaluator_path, 'v7_hard_evaluator')
    initial = torch.load(args.v7 / 'model.pt', weights_only=True, map_location='cpu', mmap=True)
    device = choose_device(torch, args.device)
    steps = 4 * args.per_nbc_format // BATCH_SIZE
    keys = release['changed_tensors_vs_team_v5']
    manifest = {'baseline_sha256': baseline_hash, 'dataset_sha256': hashes,
                'excluded_supervised_samples_sha256': digest(args.exclude_samples),
                'seed': args.seed, 'per_nbc_format': args.per_nbc_format,
                'learning_rate': args.learning_rate, 'steps': steps, 'mining_and_training_device': device}
    manifest_path = args.run_dir / 'training.json'
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError(f'Configuration changed. Use a new run directory: {args.run_dir}')
    save_json(manifest_path, manifest)
    tail_path = args.run_dir / 'tail.pt'
    if not tail_path.is_file():
        print(f'Mining v7 BERT and SVM scores on {device} from the frozen training snapshot', flush=True)
        pool = sample_pool(args.dataset_dir / 'train.csv', args.exclude_samples, args.per_nbc_format, args.seed)
        scorer = SharedScorer(model, device)
        margins, _ = scorer.score([row[1] for row in pool], use_index=False, batch_size=64)
        samples = pick_training(pool, margins['v7'], args.per_nbc_format, args.seed)
        del scorer
        with (args.run_dir / 'training_samples.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(('url', 'text', 'label', 'format', 'group', 'v7_margin', 'selection'))
            writer.writerows(samples)
        print(f'Training {len(samples):,} titles, {steps} updates', flush=True)
        args.steps = steps
        trained = train_arm(torch, model, initial, keys, samples, args, device)
        temporary = tail_path.with_suffix('.tmp')
        torch.save(trained, temporary)
        temporary.replace(tail_path)
    else:
        trained = torch.load(tail_path, weights_only=True, map_location='cpu')
    if trained.keys() != set(keys):
        raise ValueError('Unexpected trainable tensors')
    candidates = tail_candidates(initial, trained)
    for name, tail in candidates.items():
        path = args.run_dir / f'tail_{name[:-1]}.pt'
        temporary = path.with_suffix('.tmp')
        torch.save(tail, temporary)
        temporary.replace(path)
    model.base.neural.to('cpu')
    model.load_state_dict(initial, strict=True)
    evaluation_device = choose_device(torch, args.evaluation_device)
    scorer = SharedScorer(model, evaluation_device, candidates)
    report = {'training': manifest, 'weight_fractions': FRACTIONS, 'evaluation_device': evaluation_device,
              'train_sample_counts': dict(Counter(
                  f'{row["label"]}:{row["format"]}:{row["selection"]}'
                  for row in csv_rows(args.run_dir / 'training_samples.csv', {'label', 'format', 'selection'})
              ))}
    def evaluate(name, rows):
        scores, hits = scorer.score([row[1] for row in rows], use_index=True)
        return write_evaluation(args.run_dir / f'{name}_predictions.csv', rows, scores, hits)

    report['calibration'] = evaluate('calibration', read_frozen(args.dataset_dir / 'calibration.csv', evaluator))
    report['selected'] = choose_candidate(report['calibration'])
    save_json(args.run_dir / 'selection.json', {'selected': report['selected'], 'calibration': report['calibration']})
    report['audit'] = evaluate('audit', read_frozen(args.dataset_dir / 'audit.csv', evaluator))
    if args.probe.is_file():
        rows = [(row['url'], row['text'], row['label'], row['published_day'])
                for row in csv_rows(args.probe, {'url', 'text', 'label', 'published_day'})]
        report['recent'] = evaluate('recent', rows)
    save_json(args.run_dir / 'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v7', type=Path, default=DEFAULT_V7)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--exclude-samples', type=Path, default=DEFAULT_EXCLUDE)
    parser.add_argument('--probe', type=Path, default=DEFAULT_PROBE)
    parser.add_argument('--per-nbc-format', type=int, default=4096)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--seed', type=int, default=73)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--evaluation-device', choices=('auto', 'cpu', 'mps', 'cuda'), default='cpu')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
