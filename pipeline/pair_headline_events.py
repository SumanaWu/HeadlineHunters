"""Produce cross-publisher same-event candidates from the frozen public train snapshot."""

from collections import Counter, defaultdict
import argparse
import csv
from datetime import date
from hashlib import sha256
from math import log
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from v7_data import csv_rows, news_format

STOP = ENGLISH_STOP_WORDS | {'news', 'just', 'say', 'says', 'said', 'new', 'today', 'reports', 'report',
                            'watch', 'video', 'latest', 'update', 'updates', 'people', 'time', 'day',
                            'after', 'calls', 'first', 'donald', 'president', 'trump'}


def content_words(title):
    return frozenset(word for word in title.split() if len(word) >= 3 and word not in STOP)


def read_articles(source, excluded, dates):
    articles = []
    frequency = Counter()
    for row in csv_rows(source, {'url', 'text', 'label', 'group', 'split', 'sitemap_type', 'lastmod'}):
        updated = row['lastmod'] or dates.get(row['url'], '')
        if (row['split'] != 'train' or row['group'] in excluded or not row['group']
                or row['label'] not in ('FoxNews', 'NBC') or updated[:4] < '2015'):
            continue
        if news_format(row['url'], row['sitemap_type']) != 'article':
            continue
        try:
            day = date.fromisoformat(updated[:10]).toordinal()
        except ValueError:
            continue
        title = row['text'].replace('-', ' ')
        words = content_words(title)
        if len(words) >= 3:
            articles.append((row['url'], title, row['label'], row['group'], day, words))
            frequency.update(words)
    return articles, frequency


def candidate_events(source, excluded, dates):
    articles, frequency = read_articles(source, excluded, dates)
    weight = {word: log(len(articles) / count) for word, count in frequency.items() if 2 <= count}
    postings = defaultdict(list)
    for index, row in enumerate(articles):
        if row[2] == 'NBC':
            for word in row[5]:
                if weight.get(word, 99.) >= 4.5:
                    postings[row[4], word].append(index)

    parent = {}

    def root(index):
        while index in parent:
            next_index = parent[index]
            if next_index in parent:
                parent[index] = parent[next_index]
            index = next_index
        return index

    def union(a, b):
        left, right = root(a), root(b)
        if left != right:
            parent[max(left, right)] = min(left, right)

    edges = []
    by_group = {}
    for fox, row in enumerate(articles):
        if row[2] != 'FoxNews':
            continue
        words = row[5]
        possible = Counter(index for word in words if weight.get(word, 99.) >= 4.5
                           for day in range(row[4] - 1, row[4] + 2)
                           for index in postings.get((day, word), ()))
        for nbc, rare_overlap in possible.items():
            if rare_overlap < 2:
                continue
            other = articles[nbc]
            if row[1] == other[1]:
                continue
            shared = words & other[5]
            if len(shared) < 3 or max(weight.get(word, 0.) for word in shared) < 6:
                continue
            overlap = sum(weight.get(word, 0.) for word in sorted(shared))
            total = sum(weight.get(word, 0.) for word in sorted(words | other[5]))
            similarity = overlap / total if total else 0.
            if similarity < .40:
                continue
            union(fox, nbc)
            for index in (fox, nbc):
                group = articles[index][3]
                union(index, by_group.setdefault(group, index))
            edges.append((similarity, fox, nbc))

    events = {}
    for value, fox, nbc in sorted(edges, reverse=True):
        events.setdefault(root(fox), (value, fox, nbc))
    # The hash uses the connected component's stable first row, rather than the selected edge.
    results = []
    for event, (similarity, fox, nbc) in events.items():
        group = sha256(('pair-event:' + articles[event][3]).encode()).hexdigest()
        bucket = int(group[:8], 16) % 10
        split = 'train' if bucket < 7 else 'calibration' if bucket == 7 else 'heldout'
        results.append((split, group, similarity, *[articles[i][:5] for i in (fox, nbc)]))
    return sorted(results, key=lambda row: (row[0], row[1])), len(articles), len(edges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=Path('data/v5/train.csv'))
    parser.add_argument('--dates', type=Path, default=Path('data/v7_events/nbc_sitemap_dates.csv'))
    parser.add_argument('--exclude', type=Path, default=Path('experiments/v7/control_samples.csv'))
    parser.add_argument('--output', type=Path, default=Path('experiments/v7_event_pairs/pairs.csv'))
    args = parser.parse_args()
    dates = {row['url']: row['lastmod'] for row in csv_rows(args.dates, {'url', 'lastmod'})}
    excluded = {row['group'] for row in csv_rows(args.exclude, {'group'})}
    rows, articles, edges = candidate_events(args.train, excluded, dates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('split', 'event', 'similarity', 'fox_url', 'fox_title', 'fox_label', 'fox_group',
                         'fox_day', 'nbc_url', 'nbc_title', 'nbc_label', 'nbc_group', 'nbc_day'))
        writer.writerows((*row[:3], *row[3], *row[4]) for row in rows)
    print('Dated source titles:', articles, 'matching edges:', edges,
          'event pairs:', dict(Counter(row[0] for row in rows)), flush=True)


if __name__ == '__main__':
    main()
