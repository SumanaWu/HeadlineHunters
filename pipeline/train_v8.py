"""Fine-tune the DeBERTa branch for HeadlineHunters v8."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import random
import time

from train_v7 import ROOT, digest, inputs, save_json
from v7_data import PUBLISHERS, csv_rows, news_format

DEFAULT_DATA = ROOT / 'data/v5'
DEFAULT_MODEL = ROOT / 'data/v8/deberta-v3-small'
DEFAULT_RUN = ROOT / 'experiments/v8'
SEED = 42


def sample_articles(path, per_publisher, seed, *, nbc_video_percent=0, exclude=()):
    """Balance both labels at each title-length band and use one title per v5 group."""
    pools = defaultdict(list)
    counts = Counter()
    rng = random.Random(seed)
    excluded_groups = {row['group'] for source in exclude for row in csv_rows(source, {'group'})}
    for row in csv_rows(path, {'url', 'text', 'group', 'label', 'split', 'sitemap_type'}):
        label = row['label']
        if (label not in PUBLISHERS or row['split'] != 'train' or not row['group']
                or row['group'] in excluded_groups or not row['text']):
            continue
        kind = news_format(row['url'], row['sitemap_type'])
        if kind != 'article' and not (nbc_video_percent and label == 'NBC' and kind == 'video'):
            continue
        text = row['text'].replace('-', ' ')
        length = len(text.split())
        band = 0 if length <= 6 else 1 if length <= 10 else 2
        key = label, band, kind
        counts[key] += 1
        item = (row['url'], text, label, row['group'], band, kind)
        pool = pools[key]
        if len(pool) < per_publisher * 2:
            pool.append(item)
        else:
            slot = rng.randrange(counts[key])
            if slot < len(pool):
                pool[slot] = item
    for key in sorted(pools):
        rng.shuffle(pools[key])

    groups = set()
    training = []
    short_quota = per_publisher // 4
    medium_quota = per_publisher // 2
    for band, quota in enumerate((short_quota, medium_quota, per_publisher - short_quota - medium_quota)):
        videos = quota * nbc_video_percent // 100
        for label, kind, target in (
            ('FoxNews', 'article', quota), ('NBC', 'article', quota - videos), ('NBC', 'video', videos),
        ):
            pool = pools[label, band, kind]
            added = 0
            while pool and added < target:
                item = pool.pop()
                if item[3] in groups:
                    continue
                groups.add(item[3])
                training.append(item)
                added += 1
            if added < target:
                raise ValueError(f'Insufficient {label} {kind} groups in band {band}: {added}/{target}')
    rng.shuffle(training)
    return training


def choose_device(torch, requested):
    if requested != 'auto':
        return requested
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def train(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    if args.per_publisher < 4 or args.batch_size < 1 or args.epochs < 1 or args.threads < 1:
        raise ValueError('Supply positive training counts and at least four articles per publisher')
    data_hashes, _ = inputs(args.dataset_dir, ['train.csv'])
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError(f'Use an empty run directory: {args.run_dir}')
    revision_path = args.model_dir / 'revision.txt'
    if revision_path.is_file():
        revision = revision_path.read_text(encoding='utf-8').strip()
        initial = args.model_dir / 'pytorch_model.bin'
    else:
        from train_v7 import read_json
        revision = read_json(args.model_dir.parent / 'training.json')['revision']
        initial = args.model_dir / 'model.safetensors'
    if not 0 <= args.nbc_video_percent <= 100:
        raise ValueError('--nbc-video-percent must be between 0 and 100')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(torch, args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    rows = sample_articles(args.dataset_dir / 'train.csv', args.per_publisher, args.seed,
                           nbc_video_percent=args.nbc_video_percent, exclude=args.exclude_samples)
    counts = Counter((row[2], row[4], row[5]) for row in rows)
    with (args.run_dir / 'train_samples.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'group', 'length_band', 'format'))
        writer.writerows(rows)
    manifest = {
        'model': 'microsoft/deberta-v3-small',
        'revision': revision,
        'initial_checkpoint_sha256': digest(initial),
        'excluded_samples_sha256': {str(path): digest(path) for path in args.exclude_samples},
        'dataset_sha256': data_hashes,
        'device': device,
        'torch': torch.__version__,
        'seed': args.seed,
        'rows': len(rows),
        'sample_counts': {f'{name}:{band}:{kind}': n for (name, band, kind), n in sorted(counts.items())},
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'max_length': args.max_length,
        'learning_rate': args.learning_rate,
        'train_embeddings': args.train_embeddings,
    }
    save_json(args.run_dir / 'training.json', manifest)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_dir, local_files_only=True, num_labels=2, id2label=dict(enumerate(PUBLISHERS)),
        label2id={label: i for i, label in enumerate(PUBLISHERS)},
    ).to(device).train()
    if not args.train_embeddings:
        model.deberta.embeddings.word_embeddings.requires_grad_(False)
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.01)
    total_steps = ((len(rows) + args.batch_size - 1) // args.batch_size) * args.epochs
    schedule = get_linear_schedule_with_warmup(optimizer, total_steps // 10, total_steps)
    step = 0
    started = time.monotonic()
    print(f'Training {len(rows)} DeBERTa titles on {device} for {total_steps} updates', flush=True)
    order = random.Random(args.seed)
    for epoch in range(args.epochs):
        order.shuffle(rows)
        for offset in range(0, len(rows), args.batch_size):
            batch = rows[offset:offset + args.batch_size]
            features = tokenizer([row[1] for row in batch], padding=True, truncation=True,
                                 max_length=args.max_length, return_tensors='pt').to(device)
            labels = torch.tensor([int(row[2] == 'NBC') for row in batch], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(**features, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            step += 1
            if step == 1 or step % 32 == 0 or step == total_steps:
                print(f'Step {step}/{total_steps} loss={loss.item():.4f} '
                      f'elapsed={time.monotonic() - started:.1f}s', flush=True)

    checkpoint = args.run_dir / 'deberta'
    staged = checkpoint.with_suffix('.tmp')
    model.save_pretrained(staged)
    tokenizer.save_pretrained(staged)
    staged.rename(checkpoint)
    manifest['steps_completed'] = step
    manifest['training_seconds'] = time.monotonic() - started
    save_json(args.run_dir / 'training.json', manifest)
    print(f'Saved {checkpoint}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--model-dir', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--per-publisher', type=int, default=8192)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-length', type=int, default=48)
    parser.add_argument('--learning-rate', type=float, default=3e-5)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--train-embeddings', action='store_true')
    parser.add_argument('--nbc-video-percent', type=int, default=0)
    parser.add_argument('--exclude-samples', action='append', type=Path, default=[])
    train(parser.parse_args())


if __name__ == '__main__':
    main()
