"""Build a stratified recent holdout and compare the single-direction and targeted tails."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, datetime
from pathlib import Path
from random import Random
from zoneinfo import ZoneInfo

import numpy as np
import torch

from fetch_event_sitemap_dates import read_xml
from fetch_public_video_titles import read_videos
from finetune_v7_hard import SharedScorer
from probe_v7_function_words import DISAGREEMENT, RELEASE
from probe_v7_tail_ensemble import predict
from probe_v7_targeted_data import OUTPUT as TARGETED, TOPIC_RULES
from train_v7 import ROOT, checked, compare, inputs, load_module, load_tail, save_json
from train_v7_fox_video import PUBLISHER_NAMES, normalize_title
from train_v8 import DEFAULT_DATA, choose_device
from v7_data import PUBLISHERS, clean_title, csv_rows, news_format, publisher, signatures
from verify_release import digest, read_json


OUTPUT = ROOT / 'experiments/v7_recent_stratified'
FOX_ARTICLES = 'https://www.foxnews.com/sitemap.xml?type=articles'
FOX_VIDEOS = 'https://www.foxnews.com/sitemap.xml?type=videos'
NBC_MONTH = 'https://www.nbcnews.com/sitemap/nbcnews/sitemap-{month}-{kind}.xml'
ET = ZoneInfo('America/New_York')
SEED = 167
FIELDS = ('date', 'format', 'topic', 'label', 'url', 'text', 'sitemap', 'date_field')
METHODS = ('single_direction', 'targeted')


def local_day(value):
    timestamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return (timestamp.astimezone(ET) if timestamp.tzinfo else timestamp).date()


def read_articles(sitemap):
    rows = []
    for item in read_xml(sitemap).findall('{*}url'):
        url = item.findtext('{*}loc', '').strip()
        label = publisher(url)
        stamp = item.findtext('{*}lastmod', '').strip()
        if label and stamp and news_format(url) == 'article':
            rows.append((label, url, clean_title(url), stamp, sitemap, 'lastmod', 'article'))
    return rows


def gather(start, end):
    months = sorted({f'{start:%Y-%m}', f'{end:%Y-%m}'})
    article_sources = [FOX_ARTICLES, *(NBC_MONTH.format(month=m, kind='article') for m in months)]
    video_sources = [FOX_VIDEOS, *(NBC_MONTH.format(month=m, kind='video') for m in months)]
    candidates = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        articles = list(pool.map(read_articles, article_sources))
        videos = list(pool.map(read_videos, video_sources))
    rows = [row for source in articles for row in source]
    rows.extend((label, url, normalize_title(title), stamp, sitemap, 'publication_date', 'video')
                for source in videos for label, url, title, stamp, seconds, sitemap in source
                if 25 <= seconds <= 900)
    for label, url, title, stamp, sitemap, date_field, kind in rows:
        day = local_day(stamp)
        if not start <= day <= end or len(title.split()) < 4 or PUBLISHER_NAMES.search(title):
            continue
        topic = next((name for name, regex in TOPIC_RULES if regex.search(title)), 'other')
        candidates[url] = (day.isoformat(), kind, topic, label, url, title, sitemap, date_field)
    return sorted(candidates.values()), article_sources + video_sources


def exclude_overlaps(candidates, index, dataset, duplicate_policy):
    prior = [
        DISAGREEMENT / 'recent_predictions.csv',
        ROOT / 'experiments/v7_fox_video/title_samples.csv',
        ROOT / 'experiments/v7_fox_video/post_snapshot_videos_predictions.csv',
        TARGETED / 'random_samples.csv', TARGETED / 'targeted_samples.csv',
    ]
    candidate_keys = {key for row in candidates for key in signatures(row[5])}
    candidate_urls = {row[4] for row in candidates}
    blocked, blocked_urls = set(), set()
    possible_duplicates = defaultdict(list)
    if duplicate_policy == 'near':
        for row in candidates:
            words = set(row[5].split())
            for key in signatures(row[5]):
                possible_duplicates[key].append((row[4], words))
    sources = prior + [dataset / f'{name}.csv' for name in ('train', 'dev', 'calibration', 'audit')]
    for path in sources:
        frozen = path.parent == dataset
        for row in csv_rows(path, {'url', 'text'}):
            if row['url'] in candidate_urls:
                blocked_urls.add(row['url'])
            text = row['text'].replace('-', ' ') if frozen else row['text']
            common = {key for key in signatures(text) if key in candidate_keys}
            if duplicate_policy == 'strict':
                blocked.update(common)
            elif common:
                words = set(text.split())
                for key in common:
                    for url, candidate_words in possible_duplicates[key]:
                        if key[0] == 'bag' or 5 * len(words & candidate_words) >= 4 * len(words | candidate_words):
                            blocked_urls.add(url)
    usable = [row for row in candidates if row[4] not in blocked_urls and index.get(row[5]) is None
              and not blocked.intersection(signatures(row[5]))]
    return usable, [str(path.resolve()) for path in sources]


def matched_rows(candidates):
    bins = defaultdict(lambda: defaultdict(list))
    for row in candidates:
        bins[row[:3]][row[3]].append(row)
    rng = Random(SEED)
    used = set()
    pairs = []
    # Spread the selection over all date/topic/format cells before taking more from any cell.
    cells = list(sorted(bins))
    rng.shuffle(cells)
    for cell in cells:
        for rows in bins[cell].values():
            rng.shuffle(rows)

    def take(rows, extra=()):
        while rows:
            row = rows.pop()
            keys = set(signatures(row[5]))
            if not (keys & used or keys.intersection(extra)):
                return row, keys
        return None

    while cells:
        active = []
        for cell in cells:
            fox, nbc = (bins[cell][name] for name in PUBLISHERS)
            if not fox or not nbc:
                continue
            left = take(fox)
            right = take(nbc, left[1]) if left else None
            if right:
                pairs.append((left[0], right[0]))
                used.update(left[1] | right[1])
                active.append(cell)
        cells = active
    return pairs


def save_cohort(path, pairs, predictions=None):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('pair_id', *FIELDS, *(METHODS if predictions else ())))
        index = 0
        for number, pair in enumerate(pairs, 1):
            for row in pair:
                output = (predictions[name][index] for name in METHODS) if predictions else ()
                writer.writerow((number, *row, *output))
                index += 1


def metrics(pairs, labels, selection):
    selected = [(i, pair) for i, pair in enumerate(pairs) if selection(pair[0])]
    if not selected:
        return None
    rows = [(row[4], row[5], row[3], str(i)) for i, pair in selected for row in pair]
    indices = [2 * i + j for i, _ in selected for j in range(2)]
    old, new = [[labels[name][i] for i in indices] for name in METHODS]
    truth = [row[2] for row in rows]
    delta = ((np.array(new) == truth).astype(int) - (np.array(old) == truth)).reshape(-1, 2)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(selected), size=(4000, len(selected)))
    effects = delta[draws].mean(axis=1)
    intervals = np.quantile(np.column_stack((effects.mean(axis=1), effects)), (.025, .975), axis=0).T
    return {
        METHODS[0]: compare(rows, old, old, None), METHODS[1]: compare(rows, new, old, None),
        'paired_bootstrap_95pct_delta': {key: values.tolist()
                                        for key, values in zip(('accuracy', *PUBLISHERS), intervals, strict=True)},
    }


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if args.start > args.end or (args.end - args.start).days > 27:
        raise ValueError('Use a recent window of at most 28 days')
    receipt = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    package_hashes = {name: checked(RELEASE / name, info['sha256']) for name, info in receipt['files'].items()}
    target_report = read_json(TARGETED / 'report.json')
    if package_hashes['model.pt'] != target_report['training']['baseline_sha256']:
        raise ValueError('Targeted tail was trained from a different checkpoint')
    filenames = [f'{split}.csv' for split in ('train', 'dev', 'calibration', 'audit')]
    dataset_hashes, release = inputs(args.dataset_dir, filenames)
    runtime = load_module(RELEASE / 'model.py', 'recent_stratified_model')
    state = torch.load(RELEASE / 'model.pt', weights_only=True, mmap=True, map_location='cpu')
    model = runtime.Model().eval()
    model.load_state_dict(state, strict=True)
    model._titles = runtime.CompactTitles(model.title_index.numpy().tobytes())

    candidates, sources = gather(args.start, args.end)
    print(f'Collected {len(candidates):,} candidate titles from {len(sources)} public sitemaps', flush=True)
    usable, exclusions = exclude_overlaps(candidates, model._titles, args.dataset_dir, args.duplicate_policy)
    pairs = matched_rows(usable)
    if not pairs:
        raise ValueError('No same-date, same-topic, same-format pairs remained after exclusions')
    save_cohort(args.output / 'cohort.csv', pairs)
    strata = Counter(pair[0][:3] for pair in pairs)
    print(f'Matched {len(pairs):,} pairs across {len(strata)} date/format/topic cells', flush=True)

    # Article input is reproduced through the course evaluator before either model is scored.
    evaluator = load_module(ROOT / 'eval/eval_project_b.py', 'recent_course_evaluator')
    preprocess = load_module(RELEASE / 'preprocess.py', 'recent_course_preprocess')
    article_rows = [r for pair in pairs for r in pair if r[1] == 'article']
    if article_rows:
        article_path = args.output / 'article_urls.csv'
        with article_path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(('url',))
            writer.writerows((r[4],) for r in article_rows)
        expected, masked = evaluator._hide_answers(str(article_path))
        try:
            actual, _ = preprocess.prepare_data(masked)
        finally:
            Path(masked).unlink()
        if list(actual) != [r[5] for r in article_rows] or expected != [r[3] for r in article_rows]:
            raise ValueError('Article rows differ from official-style preprocessing')
    device = choose_device(torch, args.device)
    tail_path = TARGETED / 'targeted.pt'
    tail = load_tail(torch, tail_path, state, release['changed_tensors_vs_team_v5'])
    scorer = SharedScorer(model, device, [('targeted', tail)])
    def predict_both(titles):
        margins, hits = scorer.score(titles, use_index=True, batch_size=64, v7_components=True)
        style = model._format_scores(titles)
        intercept = model.base.mix_intercept.item()
        settings = model.disagreement_settings[0].numpy()
        transform = model.disagreement_transforms[0].numpy()
        return {
            name: [PUBLISHERS[int(label)] for label in predict(
                margins['bert' if name == METHODS[0] else 'targeted_bert'],
                margins['svm'], style, hits, intercept, receipt['policy'], transform, settings,
                standard=margins['v7'] if name == METHODS[0] else None,
            )]
            for name in METHODS
        }, hits

    # Verify reconstructed model scores on the full earlier recent cohort.
    prior = list(csv_rows(TARGETED / 'recent_predictions.csv', {'text', *METHODS}))
    prior_predictions, _ = predict_both([r['text'] for r in prior])
    if any(prior_predictions[name] != [r[name] for r in prior] for name in METHODS):
        raise ValueError('Reconstructed models differ from the earlier recent predictions')
    labels, hits = predict_both([r[5] for pair in pairs for r in pair])
    if any(hit is not None for hit in hits):
        raise ValueError('An evaluated row hits the exact title index')
    save_cohort(args.output / 'predictions.csv', pairs, labels)
    report = {
        'window': [args.start.isoformat(), args.end.isoformat()], 'timezone': str(ET), 'sources': sources,
        'duplicate_policy': args.duplicate_policy,
        'date_fields': {'article': 'sitemap lastmod', 'video': 'sitemap publication_date'},
        'inputs': {'article': 'course URL slug preprocessing', 'video': 'same normalization of public video titles for both publishers'},
        'overlap_sources': exclusions, 'snapshot_sha256': dataset_hashes, 'baseline_sha256': package_hashes['model.pt'],
        'targeted_sha256': digest(tail_path), 'excluded_candidate_rows': len(candidates) - len(usable),
        'candidate_counts': dict(Counter(f'{r[1]}:{r[3]}' for r in candidates)),
        'eligible_counts': dict(Counter(f'{r[1]}:{r[3]}' for r in usable)),
        'strata': [{'date': day, 'format': kind, 'topic': topic, 'pairs': n}
                   for (day, kind, topic), n in sorted(strata.items())],
        'overall': metrics(pairs, labels, lambda row: True),
        'by_format': {kind: metrics(pairs, labels, lambda row: row[1] == kind) for kind in ('article', 'video')},
        'by_date': {day: metrics(pairs, labels, lambda row: row[0] == day)
                    for day in sorted({pair[0][0] for pair in pairs})},
        'by_topic': {topic: metrics(pairs, labels, lambda row: row[2] == topic)
                     for topic in sorted({pair[0][2] for pair in pairs})},
        'after_nov26_snapshot': metrics(pairs, labels, lambda row: row[0] > '2026-11-26'),
    }
    save_json(args.output / 'report.json', report)
    print(f'Completed evaluation of {2 * len(pairs):,} titles. Baseline and targeted matched the earlier cohort.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=date.fromisoformat, default=date(2026, 11, 16))
    parser.add_argument('--end', type=date.fromisoformat, default=date(2026, 12, 1))
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--duplicate-policy', choices=('strict', 'near'), default='strict')
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    run(parser.parse_args())
