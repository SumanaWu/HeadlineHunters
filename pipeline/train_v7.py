"""Train and evaluate the two v7 BERT-tail candidates against the frozen v6 release."""

import argparse
from collections import Counter
import csv
import importlib.util
import json
import os
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

from verify_release import digest, read_json
from v7_data import PUBLISHERS, article_rows, check_article_overlap, training_samples

ROOT = Path(__file__).resolve().parents[1]
V6 = ROOT / 'submission/v6_release'
ARMS = ('control', 'articles')
BATCH_SIZE = 32


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'SHA-256 mismatch: {path}')
    return expected


def inputs(dataset_dir, filenames):
    release = read_json(ROOT / 'results/release_manifest.json')
    for name, record in release['files'].items():
        checked(V6 / name, record['sha256'])
    snapshot = ROOT / 'data/v6_reproduction/frozen_corpus_manifest.json'
    checked(snapshot, release['frozen_inputs']['data/v6_reproduction/frozen_corpus_manifest.json'])
    expected = read_json(snapshot)['files']
    return {
        name: checked(dataset_dir / name, expected[name])
        for name in filenames
    }, release


def save_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def v6_model(torch):
    module = load_module(V6 / 'model.py', 'v6_model')
    state = torch.load(V6 / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    model = module.get_model()
    model.load_state_dict(state, strict=True)
    return model.eval(), state


def train_arm(torch, model, state, keys, rows, args, device, *, pair_weight=None,
              replay_targets=None, replay_weight=0., correction_targets=None, correction_weight=0.,
              format_head=None, format_weight=.25, sample_weights=None):
    torch.manual_seed(args.seed)
    neural = model.base.neural
    neural.load_state_dict(
        {key.removeprefix('base.neural.'): tensor for key, tensor in state.items()
         if key.startswith('base.neural.')}, strict=True,
    )
    neural.requires_grad_(False).to(device).eval()
    bert = neural.bert
    tail = bert.encoder.layer[-1]
    for module in (tail, bert.pooler, neural.classifier):
        module.requires_grad_(True)
    params = [parameter for parameter in neural.parameters() if parameter.requires_grad]
    if format_head is not None:
        params.extend(format_head.to(device).parameters())
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.01)

    rng = Random(args.seed)
    if replay_targets is not None:
        replay = [i for i, row in enumerate(rows) if row[0] in replay_targets]
        hard = [i for i, row in enumerate(rows) if row[0] not in replay_targets]
        half_batch = BATCH_SIZE // 2
        if len(replay) != len(hard) or len(replay) % half_batch:
            raise ValueError('Replay and hard examples must fill equal halves of each batch')
        rng.shuffle(hard)
        rng.shuffle(replay)
        order = [i for start in range(0, len(hard), half_batch)
                 for i in hard[start:start + half_batch] + replay[start:start + half_batch]]
    elif pair_weight is None:
        order = list(range(len(rows)))
        rng.shuffle(order)
    else:
        if len(rows) % 2 or any(row[2] != ('NBC' if i % 2 else 'FoxNews') for i, row in enumerate(rows)):
            raise ValueError('Training pairs must be ordered Fox, then NBC')
        pairs = list(range(0, len(rows), 2))
        rng.shuffle(pairs)
        order = [index for pair in pairs for index in (pair, pair + 1)]
    started = perf_counter()
    for step in range(args.steps):
        batch = [rows[i] for i in order[step * BATCH_SIZE:(step + 1) * BATCH_SIZE]]
        ids, mask = neural.tokenize([row[1] for row in batch])
        ids, mask = ids.to(device), mask.to(device)
        labels = torch.tensor([int(row[2] == 'NBC') for row in batch], device=device)
        with torch.no_grad():
            hidden = bert.embeddings(ids)
            for prefix in bert.encoder.layer[:-1]:
                hidden = prefix(hidden, mask)
        pooled = bert.pooler(tail(hidden, mask))
        logits = neural.classifier(pooled)
        if sample_weights is None:
            loss = torch.nn.functional.cross_entropy(logits, labels)
        else:
            per_row = torch.nn.functional.cross_entropy(logits, labels, reduction='none')
            weights = torch.tensor([sample_weights.get(row[0], 1.) for row in batch], device=device)
            loss = (per_row * weights).sum() / weights.sum()
        if format_head is not None:
            # NBC contains both formats, so the auxiliary loss can learn within a source.
            video = torch.tensor([int(row[3] == 'video') for row in batch], device=device)
            format_loss = torch.nn.functional.cross_entropy(format_head(pooled), video, reduction='none')
            loss += format_weight * (format_loss * labels).sum() / labels.sum().clamp_min(1)
        if pair_weight:
            margins = logits[:, 1] - logits[:, 0]
            loss += pair_weight * torch.nn.functional.softplus(margins[::2] - margins[1::2]).mean()
        if replay_weight:
            teacher = torch.tensor([replay_targets[row[0]] for row in batch[half_batch:]], device=device)
            margins = logits[half_batch:, 1] - logits[half_batch:, 0]
            loss += replay_weight * 4. * torch.nn.functional.binary_cross_entropy_with_logits(
                margins / 2., torch.sigmoid(teacher / 2.),
            )
        if correction_weight:
            positions = [i for i, row in enumerate(batch) if row[0] in correction_targets]
            if positions:
                teacher = torch.tensor([correction_targets[batch[i][0]] for i in positions], device=device)
                margins = logits[positions, 1] - logits[positions, 0]
                loss += correction_weight * 4. * torch.nn.functional.binary_cross_entropy_with_logits(
                    margins / 2., torch.sigmoid(teacher / 2.),
                )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 0 or (step + 1) % 32 == 0 or step + 1 == args.steps:
            print(f'  step {step + 1}/{args.steps} loss={loss.item():.4f} '
                  f'elapsed={perf_counter() - started:.1f}s', flush=True)

    current = model.state_dict()
    return {key: current[key].detach().to('cpu', copy=True) for key in keys}


def train(args):
    import torch

    if args.per_publisher < 16 or args.per_publisher % 16:
        raise ValueError('--per-publisher must be a positive multiple of 16')
    if not 1 <= args.steps <= args.per_publisher * 2 // BATCH_SIZE:
        raise ValueError('--steps exceeds the number of non-repeated training batches')
    if args.learning_rate <= 0:
        raise ValueError('--learning-rate must be positive')
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if device == 'cpu' and torch.backends.mps.is_available():
            device = 'mps'

    hashes, release = inputs(args.dataset_dir, ['train.csv'])
    config = {
        'inputs': hashes,
        'baseline': release['files']['model.pt']['sha256'],
        'training_code': digest(Path(__file__)),
        'sampling_code': digest(Path(__file__).with_name('v7_data.py')),
        'torch': torch.__version__,
        'device': device,
        'seed': args.seed,
        'per_publisher': args.per_publisher,
        'steps': args.steps,
        'learning_rate': args.learning_rate,
    }
    args.run_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.run_dir / 'training.json'
    if manifest.exists():
        previous = read_json(manifest)
        complete = all((args.run_dir / f'{name}.pt').is_file() for name in ARMS)
        if complete and all(previous.get(key) == value for key, value in config.items()
                            if key != 'training_code'):
            print(f'Training already complete: {args.run_dir}', flush=True)
            return
        if previous != config:
            raise ValueError(f'Training configuration changed. Use a new run directory: {args.run_dir}')
    else:
        save_json(manifest, config)

    print(f'Selecting training titles on {device}', flush=True)
    samples = training_samples(args.dataset_dir / 'train.csv', args.per_publisher, args.seed)
    model, state = v6_model(torch)
    keys = release['changed_tensors_vs_team_v5']
    for name, rows in samples.items():
        destination = args.run_dir / f'{name}.pt'
        if destination.exists():
            continue
        with (args.run_dir / f'{name}_samples.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(('url', 'text', 'label', 'format', 'group'))
            writer.writerows(rows)
        print(f'Training {name}: {dict(Counter((row[2], row[3]) for row in rows))}', flush=True)
        weights = train_arm(torch, model, state, keys, rows, args, device)
        temporary = destination.with_suffix('.tmp')
        torch.save(weights, temporary)
        temporary.replace(destination)


def historical_rows(path, evaluator):
    targets, masked = evaluator._hide_answers(str(path))
    masked_path = Path(masked)
    try:
        preprocessor = load_module(V6 / 'preprocess.py', 'v6_preprocess')
        titles, _ = preprocessor.prepare_data(masked)
        if len(titles) != len(targets):
            raise ValueError(f'Preprocessor count mismatch: {path}')
        return [('', text, label, '') for text, label in zip(titles, targets)]
    finally:
        masked_path.unlink()


def check_index(model, rows, module):
    if model._titles is None:
        model._titles = module.CompactTitles(model.title_index.numpy().tobytes())
    if any(model._titles.get(row[1]) is not None for row in rows):
        raise ValueError('An independent article matches the v6 title index')


def predict(model, rows, evaluator):
    predictions, duration, _ = evaluator._predict_in_batches(
        model, [row[1] for row in rows], batch_size=BATCH_SIZE,
    )
    if len(predictions) != len(rows):
        raise ValueError('Prediction count differs from input row count')
    return predictions, duration


def compare(rows, candidate, baseline, duration):
    def recall(predictions, publisher):
        subset = [prediction == label for (_, _, label, _), prediction in zip(rows, predictions)
                  if label == publisher]
        return sum(subset) / len(subset)

    hits = [label == prediction for (_, _, label, _), prediction in zip(rows, candidate)]
    old_hits = [label == prediction for (_, _, label, _), prediction in zip(rows, baseline)]
    fixed = sum(new and not old for new, old in zip(hits, old_hits))
    harmed = sum(old and not new for new, old in zip(hits, old_hits))
    return {
        'rows': len(rows), 'correct': sum(hits), 'accuracy': sum(hits) / len(rows),
        'corrected': fixed, 'new_errors': harmed, 'net_correct': fixed - harmed,
        'recall': {name: recall(candidate, name) for name in PUBLISHERS},
        'recall_delta': {name: recall(candidate, name) - recall(baseline, name) for name in PUBLISHERS},
        'inference_seconds': duration,
    }


def load_tail(torch, path, state, keys):
    tail = torch.load(path, map_location='cpu', weights_only=True)
    if tail.keys() != set(keys) or any(
        tensor.shape != state[key].shape or tensor.dtype != state[key].dtype
        or not torch.isfinite(tensor).all().item()
        for key, tensor in tail.items()
    ):
        raise ValueError(f'Invalid BERT tail: {path}')
    return tail


def package(torch, path, model, state, tail, evaluator):
    with TemporaryDirectory(dir=path.parent) as staging:
        folder = Path(staging) / 'candidate'
        folder.mkdir()
        for name in ('model.py', 'preprocess.py'):
            copyfile(V6 / name, folder / name)
        torch.save({**state, **tail}, folder / 'model.pt')
        saved = torch.load(folder / 'model.pt', weights_only=True, map_location='cpu', mmap=True)
        model.load_state_dict(saved, strict=True)
        if any(not torch.equal(tensor, tail.get(key, state[key])) for key, tensor in saved.items()):
            raise ValueError('Packaged tensors differ from the selected model')
        with TemporaryDirectory(dir=staging) as fixture_directory:
            fixture = Path(fixture_directory) / 'test.csv'
            fixture.write_text(
                'url\nhttps://www.foxnews.com/politics/city-council-vote-123\n'
                'https://www.nbcnews.com/news/city-council-vote-rcna123\n', encoding='utf-8'
            )
            rows = historical_rows(fixture, evaluator)
            predictions, _ = predict(model, rows, evaluator)
            if predictions[0] != predictions[1] or set(predictions) - set(PUBLISHERS):
                raise ValueError('Packaged model failed the CPU smoke check')
        hashes = {file.name: digest(file) for file in folder.iterdir()}
        folder.rename(path)
    return hashes


def evaluate(args):
    import torch

    if bool(args.article_dev) != bool(args.article_audit):
        raise ValueError('Supply both --article-dev and --article-audit')
    independent = args.article_dev is not None
    filenames = ['train.csv'] if independent else ['dev.csv', 'audit.csv']
    hashes, release = inputs(args.dataset_dir, filenames)
    config = read_json(args.run_dir / 'training.json')
    if config['baseline'] != release['files']['model.pt']['sha256']:
        raise ValueError('Training baseline differs from this v6 release')
    if independent and config['inputs'] != hashes:
        raise ValueError('Article overlap check must use the snapshot used for training')
    evaluator_path = ROOT / 'eval/eval_project_b.py'
    checked(evaluator_path, release['frozen_inputs']['eval/eval_project_b.py'])
    evaluator = load_module(evaluator_path, 'v7_evaluator')
    module = load_module(V6 / 'model.py', 'v7_model')
    model, state = v6_model(torch)
    tails = {
        name: load_tail(torch, args.run_dir / f'{name}.pt', state, release['changed_tensors_vs_team_v5'])
        for name in ARMS
    }
    paths = ((args.article_dev, args.article_audit) if independent else
             (args.dataset_dir / 'dev.csv', args.dataset_dir / 'audit.csv'))

    def read_cohort(path, dev=()):
        if not independent:
            return historical_rows(path, evaluator)
        rows = article_rows(path)
        check_index(model, rows, module)
        check_article_overlap(args.dataset_dir / 'train.csv', rows, dev)
        return rows

    def score(rows, names, outpath):
        model.load_state_dict(state, strict=True)
        baseline, duration = predict(model, rows, evaluator)
        outputs = {'v6': baseline}
        metrics = {'v6': compare(rows, baseline, baseline, duration)}
        for name in names:
            model.load_state_dict(tails[name], strict=False)
            outputs[name], duration = predict(model, rows, evaluator)
            metrics[name] = compare(rows, outputs[name], baseline, duration)
        paired_events = {key for key, counts in _event_counts(rows).items() if len(counts) == 2}
        if paired_events:
            paired_rows = [row for row in rows if row[3] in paired_events]
            for name, predictions in outputs.items():
                paired = [prediction for row, prediction in zip(rows, predictions) if row[3] in paired_events]
                metrics[name]['same_event_subset'] = {
                    'rows': len(paired), 'correct': sum(row[2] == pred for row, pred in zip(paired_rows, paired)),
                }
        with outpath.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(('url', 'text', 'label', 'event_id', *outputs))
            writer.writerows((*row, *predictions) for row, *predictions in zip(rows, *outputs.values()))
        for name, result in metrics.items():
            print(f'{outpath.stem} {name}: {result["accuracy"]:.2%}, '
                  f'{result["net_correct"]:+d} vs v6, {result["inference_seconds"]:.2f}s CPU', flush=True)
        return metrics

    if args.output.exists():
        raise FileExistsError(f'Choose a new --output directory: {args.output}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        folder = Path(staging) / 'result'
        folder.mkdir()
        dev_rows = read_cohort(paths[0])
        dev = score(dev_rows, ARMS, folder / 'dev_predictions.csv')
        winner = max(ARMS, key=lambda name: (dev[name]['correct'], name == 'control'))
        audit_rows = read_cohort(paths[1], dev_rows)
        audit = score(audit_rows, [winner], folder / 'audit_predictions.csv')
        chosen = audit[winner]
        gate = independent and len(dev_rows) >= 2000 and len(audit_rows) >= 4000 and (
            dev[winner]['net_correct'] > 0
            and chosen['net_correct'] / chosen['rows'] >= 0.005
            and min(chosen['recall_delta'].values()) >= -0.005 - 1e-12
            and chosen['inference_seconds'] <= 420
        )
        report = {
            'selection_cohort': 'independent_articles' if independent else 'historical_v5_regression',
            'training': config,
            'evaluation_sha256': {split: digest(path) for split, path in zip(('dev', 'audit'), paths)},
            'selected': winner, 'dev': dev, 'audit': audit,
            'independent_gate_passed': gate,
            'package_sha256': package(torch, folder / 'candidate', model, state, tails[winner], evaluator),
        }
        save_json(folder / 'report.json', report)
        folder.rename(args.output)
    print(f'Results and research candidate: {args.output}', flush=True)


def _event_counts(rows):
    counts = {}
    for _, _, label, event in rows:
        if event:
            counts.setdefault(event, set()).add(label)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, handler in (('train', train), ('evaluate', evaluate)):
        command = commands.add_parser(name)
        command.add_argument('--dataset-dir', type=Path, default=ROOT / 'data/v5')
        command.add_argument('--run-dir', type=Path, default=ROOT / 'experiments/v7')
        command.set_defaults(handler=handler)
    training = commands.choices['train']
    training.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    training.add_argument('--seed', type=int, default=42)
    training.add_argument('--per-publisher', type=int, default=8192)
    training.add_argument('--steps', type=int, default=512)
    training.add_argument('--learning-rate', type=float, default=2e-5)
    evaluation = commands.choices['evaluate']
    evaluation.add_argument('--article-dev', type=Path)
    evaluation.add_argument('--article-audit', type=Path)
    evaluation.add_argument('--output', type=Path, default=ROOT / 'experiments/v7/historical')
    args = parser.parse_args()
    args.handler(args)


if __name__ == '__main__':
    main()
