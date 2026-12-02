"""Test a topic-masked headline classifier alongside the Fox-to-NBC package."""

from collections import Counter
import csv
from itertools import product
import re

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
import torch

from train_v7 import ROOT, checked, compare, load_module, save_json
from v7_data import PUBLISHERS, clean_title, csv_rows
from verify_release import digest, read_json


DISAGREEMENT = ROOT / 'experiments/v7_disagreement'
RELEASE = ROOT / 'submission/v7_fox_to_nbc'
MATCHED = ROOT / 'experiments/v7_article_svm/matched_examples.csv'
OUTPUT = ROOT / 'experiments/v7_function_words'
SPLITS = ('threshold_tuning', 'calibration_holdout', 'audit', 'recent')
WORDS = re.compile(r"[a-z]+(?:'[a-z]+)?")
FUNCTION_WORDS = frozenset("""
a an the this that these those some any all both each every either neither no another such
i me my we us our you your he him his she her it its they them their who whom whose which
what when where why how there here
am is are was were be been being do does did has have had can could may might must
shall should will would need not never yes
and or but nor yet so for if then than though although while because unless whether
as at by from in into of on onto off out over under near with without after before
between among across along through around about to until during against upon within
only just even also still too again already once very more most less least much many few
other same own don doesn didn isn aren wasn weren hasn haven hadn wouldn couldn shouldn won t s
""".split())


def mask_title(title):
    # Keep function words and their order, replacing all other words by a single marker.
    return ' '.join(word if word in FUNCTION_WORDS else '<content>' for word in WORDS.findall(title))


def read_cohort(split):
    path = DISAGREEMENT / f'{split}_predictions.csv'
    return path, list(csv_rows(path, {
        'url', 'text', 'label', 'group', 'bert', 'svm', 'abs_tiered_margin', 'baseline', 'candidate',
    }))


def prepare(records, index, classifier):
    rows = [tuple(row[k] for k in ('url', 'text', 'label', 'group')) for row in records]
    current = np.array([(r['candidate'] if r['baseline'] == 'FoxNews' else 'NBC') == 'NBC'
                        for r in records])
    truth = np.array([row[2] == 'NBC' for row in rows])
    misses = np.array([index.get(row[1]) is None for row in rows])
    scores = classifier.decision_function([mask_title(row[1]) for row in rows])
    margins = np.array([float(r['abs_tiered_margin']) for r in records])
    agreeing = np.array([(float(r['bert']) > 0) == (float(r['svm']) > 0) for r in records])
    return rows, current, truth, misses, scores, margins, agreeing


def select_policy(current, truth, misses, scores, margins):
    options = [None, *product((.10, .25, .50, .75, 1., 1.5, 2.), (.15, .30, .50, .75, 1., 1.5))]
    choices = []
    for source in (False, True):
        pool = misses & (current == source)
        support = -scores if source else scores
        choices.append([])
        for option in options:
            flips = pool & (margins <= option[0]) & (support >= option[1]) if option else np.zeros_like(pool)
            gains = np.bincount(truth[flips], weights=np.where(current[flips] == truth[flips], -1, 1),
                                minlength=2)
            choices[-1].append((option, gains, int(flips.sum())))
    best, selected = (0, 0), (None, None)
    for (left, gain_left, count_left), (right, gain_right, count_right) in product(*choices):
        gains = gain_left + gain_right
        rank = (int(gains.sum()), -(count_left + count_right))
        if gains.min() >= 0 and rank > best:
            best, selected = rank, (left, right)
    return selected


def evaluate(path, cohort, policy):
    rows, current, truth, misses, scores, margins, agreeing = cohort
    flips = np.zeros_like(current)
    for source, option in enumerate(policy):
        if option is not None:
            support = scores if source == 0 else -scores
            flips |= misses & (current == source) & (margins <= option[0]) & (support >= option[1])
    candidate = current ^ flips
    current_labels = [PUBLISHERS[int(p)] for p in current]
    candidate_labels = [PUBLISHERS[int(p)] for p in candidate]
    baseline_result = compare(rows, current_labels, current_labels, None)
    candidate_result = compare(rows, candidate_labels, current_labels, None)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'group', 'masked', 'function_word_margin',
                         'tiered_abs_margin', 'index_hit', 'bert_svm_agree', 'baseline', 'candidate'))
        for row, score, margin, miss, agree, before, after in zip(
            rows, scores, margins, misses, agreeing, current_labels, candidate_labels, strict=True,
        ):
            writer.writerow((*row, mask_title(row[1]), score, margin, int(not miss), int(agree), before, after))
    print(f'{path.stem}: {baseline_result["accuracy"]:.2%} -> {candidate_result["accuracy"]:.2%}; '
          f'net {candidate_result["net_correct"]:+d}', flush=True)
    return {
        'baseline': baseline_result, 'candidate': candidate_result,
        'function_word_accuracy_on_index_misses': float(np.mean((scores[misses] > 0) == truth[misses])),
        'fixed_where_bert_and_svm_agreed': int(np.count_nonzero(flips & agreeing & (candidate == truth))),
        'new_errors_where_bert_and_svm_agreed': int(np.count_nonzero(flips & agreeing & (candidate != truth))),
    }


def main():
    OUTPUT.mkdir(exist_ok=True)
    reference = read_json(DISAGREEMENT / 'directions_report.json')['cohorts']
    verification = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    for name, info in verification['files'].items():
        checked(RELEASE / name, info['sha256'])
    runtime = load_module(RELEASE / 'model.py', 'fox_to_nbc_runtime')
    state = torch.load(RELEASE / 'model.pt', weights_only=True, mmap=True, map_location='cpu')
    index = runtime.CompactTitles(state['title_index'].numpy().tobytes())
    del state

    cohorts = {split: read_cohort(split) for split in SPLITS}
    blocked_groups = {row['group'] for _, records in cohorts.values() for row in records}
    blocked_titles = {row['text'] for _, records in cohorts.values() for row in records}
    matched = [(row['split'], row['label'], clean_title(row['url']), row['group'])
               for row in csv_rows(MATCHED, {'split', 'url', 'label', 'group'})]
    # Drop a whole training pair if either side overlaps evaluation.
    training = [(label, title, group) for split, label, title, group in matched if split == 'train']
    clean_pairs = []
    for first, second in zip(training[::2], training[1::2], strict=True):
        if {first[0], second[0]} != set(PUBLISHERS):
            raise ValueError('Expected one article per publisher in each matched pair')
        if all(title and title not in blocked_titles and group not in blocked_groups
               for _, title, group in (first, second)):
            clean_pairs.extend((first, second))
    classifier = make_pipeline(
        TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                        ngram_range=(1, 4), min_df=4, sublinear_tf=True),
        LinearSVC(C=.5, random_state=0),
    )
    classifier.fit([mask_title(title) for _, title, _ in clean_pairs],
                   [label == 'NBC' for label, _, _ in clean_pairs])
    joblib.dump(classifier, OUTPUT / 'function_words.joblib')
    matched_check = [(title, label == 'NBC') for split, label, title, _ in matched if split == 'matched_holdout']
    if not matched_check:
        raise ValueError('Missing matched holdout')
    report = {
        'training_rows': dict(Counter(label for label, _, _ in clean_pairs)),
        'matched_input_sha256': digest(MATCHED),
        'matched_holdout_rows': len(matched_check),
        'matched_holdout_accuracy': classifier.score(
            [mask_title(title) for title, _ in matched_check], [label for _, label in matched_check],
        ),
        'results': {},
    }
    tuning = prepare(cohorts['threshold_tuning'][1], index, classifier)
    policy = select_policy(*tuning[1:6])
    report['policy'] = dict(zip(PUBLISHERS, policy, strict=True))
    print(f'Frozen policy (max tiered margin, min function-word margin): {policy}', flush=True)
    for split, (path, records) in cohorts.items():
        result = evaluate(OUTPUT / path.name,
                          tuning if split == 'threshold_tuning' else prepare(records, index, classifier),
                          policy)
        if result['baseline']['correct'] != reference[split]['fox_to_nbc']['correct']:
            raise ValueError(f'{split}: accuracy differs from the verified single-direction reference')
        report['results'][split] = {'input_sha256': digest(path), **result}
    save_json(OUTPUT / 'report.json', report)


if __name__ == '__main__':
    main()
