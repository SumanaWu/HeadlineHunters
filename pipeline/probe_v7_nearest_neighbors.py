"""Evaluate class-balanced title retrieval on the Fox-to-NBC submission."""

from collections import Counter
import csv
from itertools import product

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import torch

from probe_v7_function_words import DISAGREEMENT, MATCHED, RELEASE, SPLITS, read_cohort
from train_v7 import ROOT, checked, compare, load_module, save_json
from v7_data import PUBLISHERS, clean_title, csv_rows
from verify_release import digest, read_json


OUTPUT = ROOT / 'experiments/v7_nearest_neighbors'
NEIGHBORS = 3
BATCH_SIZE = 64
MAX_BASE_MARGIN = 1.5


def near_duplicate(left, right):
    common = len(left & right)
    return common >= .8 * len(left | right) or (
        common >= 5 and common == min(len(left), len(right)) and abs(len(left) - len(right)) <= 2
    )


class TitleNeighbors:
    def __init__(self, titles, publishers):
        self.titles = titles
        self.tokens = [set(title.split()) for title in titles]
        self.vectorizers = (
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32),
            TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3,
                            sublinear_tf=True, dtype=np.float32),
        )
        self.matrices = [vectorizer.fit_transform(titles) for vectorizer in self.vectorizers]
        self.by_publisher = [np.flatnonzero(np.array(publishers) == publisher) for publisher in PUBLISHERS]

    def find(self, titles):
        """Return up to three nonduplicate neighbors per publisher, in score order."""
        output = []
        for offset in range(0, len(titles), BATCH_SIZE):
            batch = titles[offset:offset + BATCH_SIZE]
            word, char = [vectorizer.transform(batch) @ matrix.T
                          for vectorizer, matrix in zip(self.vectorizers, self.matrices, strict=True)]
            similarities = (.65 * word + .35 * char).toarray()
            for title, scores in zip(batch, similarities, strict=True):
                query = set(title.split())
                result = []
                for indices in self.by_publisher:
                    class_scores = scores[indices]
                    available = np.flatnonzero(class_scores > 0)
                    order = available[np.argsort(-class_scores[available], kind='stable')]
                    selected = []
                    for index in indices[order]:
                        tokens = self.tokens[index]
                        if near_duplicate(query, tokens) or any(
                            near_duplicate(tokens, self.tokens[previous]) for previous, _ in selected
                        ):
                            continue
                        selected.append((index, float(scores[index])))
                        if len(selected) == NEIGHBORS:
                            break
                    result.append(selected)
                output.append(result)
        return output


def prepare(records, index, retriever):
    rows = [tuple(r[key] for key in ('url', 'text', 'label', 'group')) for r in records]
    current = np.array([r['baseline'] == 'NBC' or r['candidate'] == 'NBC' for r in records])
    truth = np.array([row[2] == 'NBC' for row in rows])
    margins = np.array([float(r['abs_tiered_margin']) for r in records])
    indices = [i for i, row in enumerate(rows)
               if row[1] and margins[i] <= MAX_BASE_MARGIN and index.get(row[1]) is None]
    retrieved = dict(zip(indices, retriever.find([rows[i][1] for i in indices]), strict=True))
    means = np.zeros((len(rows), 2))
    minimums = np.zeros_like(means)
    for i, sides in retrieved.items():
        for source, hits in enumerate(sides):
            scores = [score for _, score in hits]
            means[i, source] = sum(scores) / NEIGHBORS
            if len(scores) == NEIGHBORS:
                minimums[i, source] = scores[-1]
    return rows, current, truth, margins, means, minimums, retrieved


def flips_for(source, rule, current, margins, means, minimums):
    if rule is None:
        return np.zeros_like(current)
    maximum_margin, minimum_support, minimum_gap = rule
    other = 1 - source
    return ((current == source) & (margins <= maximum_margin)
            & (minimums[:, other] >= minimum_support)
            & (means[:, other] - means[:, source] >= minimum_gap))


def tune(current, truth, margins, means, minimums):
    options = [None, *product((.15, .35, .65, 1., MAX_BASE_MARGIN),
                              (.08, .15, .22, .30), (.025, .05, .10, .15))]
    choices = []
    for source in range(2):
        directional = []
        for rule in options:
            flips = flips_for(source, rule, current, margins, means, minimums)
            gain = np.where(current[flips] == truth[flips], -1, 1)
            by_class = np.bincount(truth[flips], weights=gain, minlength=2)
            directional.append((rule, by_class, int(flips.sum())))
        choices.append(directional)
    best, policy = (0, 0), (None, None)
    for (left, left_gain, left_count), (right, right_gain, right_count) in product(*choices):
        gains = left_gain + right_gain
        rank = (int(gains.sum()), -(left_count + right_count))
        if gains.min() >= 0 and rank > best:
            best, policy = rank, (left, right)
    return policy


def evaluate(path, cohort, policy, retriever):
    rows, current, truth, margins, means, minimums, retrieved = cohort
    flips = (flips_for(0, policy[0], current, margins, means, minimums)
             | flips_for(1, policy[1], current, margins, means, minimums))
    candidate = current ^ flips
    old_labels = [PUBLISHERS[int(value)] for value in current]
    new_labels = [PUBLISHERS[int(value)] for value in candidate]
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'label', 'group', 'abs_tiered_margin',
                         'fox_mean', 'nbc_mean', 'fox_third', 'nbc_third', 'baseline',
                         'candidate', 'fox_neighbors', 'nbc_neighbors'))
        for i, row in enumerate(rows):
            evidence = [' | '.join(retriever.titles[index] for index, _ in side)
                        for side in retrieved.get(i, ([], []))]
            writer.writerow((*row, margins[i], *means[i], *minimums[i],
                             old_labels[i], new_labels[i], *evidence))
    covered = (minimums > 0).all(axis=1) & (means[:, 0] != means[:, 1])
    neighbor_prediction = means[:, 1] > means[:, 0]
    baseline = compare(rows, old_labels, old_labels, None)
    result = compare(rows, new_labels, old_labels, None)
    print(f'{path.stem}: {baseline["accuracy"]:.2%} -> {result["accuracy"]:.2%}; '
          f'net {result["net_correct"]:+d}, retrieved {len(retrieved):,}', flush=True)
    return {
        'baseline': baseline,
        'candidate': result,
        'retrieved': len(retrieved),
        'three_per_class': int(covered.sum()),
        'neighbor_accuracy_on_covered': float(np.mean(neighbor_prediction[covered] == truth[covered])),
        'base_accuracy_on_covered': float(np.mean(current[covered] == truth[covered])),
    }


def main():
    OUTPUT.mkdir(exist_ok=True)
    receipt = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    reference = read_json(DISAGREEMENT / 'directions_report.json')['cohorts']
    for name, info in receipt['files'].items():
        checked(RELEASE / name, info['sha256'])
    runtime = load_module(RELEASE / 'model.py', 'nearest_neighbors_reference')
    state = torch.load(RELEASE / 'model.pt', weights_only=True, mmap=True, map_location='cpu')
    index = runtime.CompactTitles(state['title_index'].numpy().tobytes())
    del state
    cohorts = {split: read_cohort(split) for split in SPLITS}
    for split, (path, _) in cohorts.items():
        checked(path, reference[split]['input_sha256'])
    blocked_groups = {r['group'] for _, rows in cohorts.values() for r in rows}
    blocked_titles = {r['text'] for _, rows in cohorts.values() for r in rows}
    pool = [(clean_title(r['url']), r['label'], r['group'])
            for r in csv_rows(MATCHED, {'url', 'label', 'group'})]
    training = []
    seen = set(blocked_titles)
    for left, right in zip(pool[::2], pool[1::2], strict=True):
        if {left[1], right[1]} != set(PUBLISHERS):
            raise ValueError('Expected one article per publisher in each matched pair')
        if left[0] != right[0] and all(
            title and title not in seen and group not in blocked_groups
            for title, _, group in (left, right)
        ):
            training.extend((left, right))
            seen.update((left[0], right[0]))
    titles, labels, _ = zip(*training, strict=True)
    retriever = TitleNeighbors(titles, labels)
    print(f'Indexed {len(titles):,} matched training titles', flush=True)
    tuning = prepare(cohorts['threshold_tuning'][1], index, retriever)
    policy = tune(*tuning[1:6])
    keys = ('max_tiered_margin', 'min_third_similarity', 'min_mean_similarity_gap')
    report = {
        'index_rows': dict(Counter(labels)), 'index_source_sha256': digest(MATCHED),
        'policy': {name: dict(zip(keys, rule, strict=True)) if rule else None
                   for name, rule in zip(PUBLISHERS, policy, strict=True)},
        'results': {},
    }
    print(f'Frozen policy: {report["policy"]}', flush=True)
    for split, (path, records) in cohorts.items():
        result = evaluate(OUTPUT / path.name,
                          tuning if split == 'threshold_tuning' else prepare(records, index, retriever),
                          policy, retriever)
        if result['baseline']['correct'] != reference[split]['fox_to_nbc']['correct']:
            raise ValueError(f'{split}: baseline differs from the verified single-direction reference')
        report['results'][split] = result
    save_json(OUTPUT / 'report.json', report)


if __name__ == '__main__':
    main()
