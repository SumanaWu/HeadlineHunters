"""Test format-only routing from the single-direction package to the targeted tail."""

from collections import Counter
import csv

import numpy as np
import torch

from evaluate_v7_recent_stratified import OUTPUT as RECENT
from probe_v7_function_words import DISAGREEMENT, RELEASE, MATCHED
from probe_v7_targeted_data import OUTPUT as TARGETED
from train_v7 import ROOT, checked, compare, load_module, save_json
from v7_data import PUBLISHERS, clean_title, csv_rows
from verify_release import digest, read_json


OUTPUT = ROOT / 'experiments/v7_article_routing'
VIDEOS = ROOT / 'experiments/v7_fox_video'
MAX_VIDEO_MISROUTE = .05
BASELINE = 'single_direction'
CANDIDATE = 'targeted'
REQUIRED = {'url', 'text', 'label', BASELINE, CANDIDATE}


def calibrate(style):
    video_path = VIDEOS / 'video_calibration_predictions.csv'
    heldout_path = VIDEOS / 'video_heldout_predictions.csv'
    video = list(csv_rows(video_path, {'text', 'label', 'format_score'}))
    heldout = list(csv_rows(heldout_path, {'text', 'label', 'format_score'}))
    articles = [r for r in csv_rows(MATCHED, {'url', 'label', 'split'}) if r['split'] == 'tune']
    # Score is higher for video. With a strict inequality, the selected order statistic
    # limits the proportion of videos sent to the article specialist in each source.
    stored = np.array([float(r['format_score']) for r in video])
    measured = style([r['text'] for r in video])
    np.testing.assert_allclose(measured, stored, atol=1e-10, rtol=1e-10)
    cutoffs = {}
    for name in PUBLISHERS:
        scores = np.sort(measured[[r['label'] == name for r in video]])
        cutoffs[name] = float(scores[int(len(scores) * MAX_VIDEO_MISROUTE)])
    threshold = min(cutoffs.values())
    calibration = {
        'maximum_video_misroute': MAX_VIDEO_MISROUTE,
        'source_cutoffs': cutoffs,
        'threshold': threshold,
        'input_sha256': {path.name: digest(path) for path in (video_path, heldout_path, MATCHED)},
    }
    for key, rows, scores in (
        ('video_calibration', video, measured),
        ('video_heldout', heldout, style([r['text'] for r in heldout])),
        ('article_format_reference', articles, style([clean_title(r['url']) for r in articles])),
    ):
        counts = {}
        for name in PUBLISHERS:
            subset = scores[[r['label'] == name for r in rows]]
            counts[name] = {'rows': len(subset), 'score_below_threshold': int((subset < threshold).sum())}
        calibration[key] = counts
    return threshold, calibration


def evaluate(split, path, rows, style, index, threshold):
    titles = [r['text'] for r in rows]
    scores = style(titles)
    hits = [index.get(title) for title in titles]
    old = [r[BASELINE] for r in rows]
    target = [r[CANDIDATE] for r in rows]
    selected = [bool(score < threshold) and hit is None
                for score, hit in zip(scores, hits, strict=True)]
    new = [t if enabled else b for t, b, enabled in zip(target, old, selected, strict=True)]
    if any(hit is not None and (hit != b or hit != t)
           for hit, b, t in zip(hits, old, target, strict=True)):
        raise ValueError(f'{split}: model predictions disagree with exact title hits')
    labels = [(r['url'], r['text'], r['label'], r.get('group', r.get('pair_id', ''))) for r in rows]
    counts = Counter()
    with (OUTPUT / f'{split}_predictions.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'group', 'format', 'format_score', 'index_hit',
                         'routed', BASELINE, CANDIDATE, 'routed_model'))
        for i, row in enumerate(rows):
            fmt = row['format'] or 'other'
            key = f'{fmt}:{row["label"]}'
            counts[key, 'rows'] += 1
            counts[key, 'routed'] += selected[i]
            counts[key, 'baseline_correct'] += old[i] == row['label']
            counts[key, 'routed_correct'] += new[i] == row['label']
            writer.writerow((*labels[i], fmt, scores[i], hits[i] or '', int(selected[i]), old[i], target[i], new[i]))
    result = compare(labels, new, old, None)
    print(f'{split}: {sum(selected):,}/{len(rows):,} routed, {result["accuracy"]:.2%}, '
          f'{result["net_correct"]:+d} net', flush=True)
    return {
        'input_sha256': digest(path), 'routed': int(sum(selected)),
        BASELINE: compare(labels, old, old, None),
        CANDIDATE: compare(labels, target, old, None),
        'routed_model': result,
        'by_format_and_publisher': {key: {metric: counts[key, metric] for metric in (
            'rows', 'routed', 'baseline_correct', 'routed_correct',
        )} for key in sorted({key for key, _ in counts})},
    }


def main():
    OUTPUT.mkdir(exist_ok=True)
    receipt = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    for name, info in receipt['files'].items():
        checked(RELEASE / name, info['sha256'])
    runtime = load_module(RELEASE / 'model.py', 'article_routing_reference')
    model = runtime.Model().eval()
    state = torch.load(RELEASE / 'model.pt', weights_only=True, mmap=True, map_location='cpu')
    model.load_state_dict(state, strict=True)
    index = runtime.CompactTitles(model.title_index.numpy().tobytes())
    del state
    threshold, calibration = calibrate(model._format_scores)
    report = {'baseline_sha256': receipt['files']['model.pt']['sha256'],
              'calibration': calibration, 'results': {}}
    print(f'Locked article threshold: score < {threshold:.6f}', flush=True)

    tiered = ROOT / 'experiments/v7_format_tiered'
    for split in ('calibration_holdout', 'audit', 'recent'):
        path = TARGETED / f'{split}_predictions.csv'
        metadata = {tuple(r[k] for k in ('url', 'text', 'label', 'group')): r['format']
                    for r in csv_rows(tiered / path.name, {'url', 'text', 'label', 'group', 'format'})}
        rows = list(csv_rows(path, REQUIRED | {'group'}))
        for r in rows:
            key = tuple(r[k] for k in ('url', 'text', 'label', 'group'))
            r['format'] = metadata[key]
        report['results'][split] = evaluate(split, path, rows, model._format_scores, index, threshold)
    for split, folder in (('recent_strict', RECENT), ('recent_near', RECENT.with_name(RECENT.name + '_near'))):
        path = folder / 'predictions.csv'
        rows = list(csv_rows(path, REQUIRED | {'format', 'pair_id'}))
        report['results'][split] = evaluate(split, path, rows, model._format_scores, index, threshold)
    save_json(OUTPUT / 'report.json', report)


if __name__ == '__main__':
    main()
