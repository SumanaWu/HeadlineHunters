from collections import Counter
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from evaluate_v8 import fit_fusion, predictions
from evaluate_v9 import choose_guard, guarded_predictions
from train_v8 import sample_articles


class V8Tests(unittest.TestCase):
    def test_article_sampling_balances_length_and_publisher(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'train.csv'
            with path.open('w', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(('url', 'text', 'group', 'label', 'split', 'sitemap_type'))
                for label, prefix in (
                    ('FoxNews', 'https://www.foxnews.com/world/article-'),
                    ('NBC', 'https://www.nbcnews.com/news/article-rcna'),
                ):
                    for n in range(60):
                        text = '-'.join(['headline'] * (5 + 4 * (n % 3)))
                        writer.writerow((prefix + str(n), text, f'{label}{n}', label, 'train', 'articles'))
            rows = sample_articles(path, 8, 42)
            self.assertEqual(rows, sample_articles(path, 8, 42))
        counts = Counter((row[2], row[4]) for row in rows)
        self.assertEqual(len({row[3] for row in rows}), 16)
        for label in ('FoxNews', 'NBC'):
            self.assertEqual([counts[label, i] for i in range(3)], [2, 4, 2])

    def test_fusion_preserves_index_and_v7_predictions(self):
        rows = [('', 'title here', label, str(i)) for i, label in enumerate(
            ('FoxNews', 'NBC', 'FoxNews', 'NBC', 'NBC'))]
        scores = np.array([[-4., -1.], [4., 1.], [-3., -2.], [3., 2.], [-5., -5.]])
        indexed = [None, None, None, None, 'NBC']
        fusion = fit_fusion(rows, scores, indexed, list(range(len(rows))))
        self.assertEqual(fusion['rows'], 4)
        for values in predictions(rows, scores, indexed, fusion).values():
            self.assertEqual(values, [row[2] for row in rows])


class V9Tests(unittest.TestCase):
    def test_guard_selects_only_class_preserving_improvements(self):
        labels = ('FoxNews', 'FoxNews', 'NBC', 'NBC')
        rows = [('', 'title', label, str(i)) for i, label in enumerate(labels)]
        baseline = [False, True, False, True]
        scores = np.array([2., -2., 2., 2.])
        hits = [None] * 4
        policy = choose_guard(rows, baseline, scores, hits, list(range(4)))
        self.assertIsNone(policy['fox_to_nbc'])
        self.assertEqual(guarded_predictions(baseline, scores, hits, **policy).tolist(),
                         [False, False, False, True])

    def test_guard_preserves_exact_match_at_both_extremes(self):
        actual = guarded_predictions([False, True, False, True], np.array([3., -3., 3., -3.]),
                                     ['FoxNews', 'NBC', None, None], 1., 1.)
        self.assertEqual(actual.tolist(), [False, True, True, False])
