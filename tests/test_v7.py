import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from train_v7 import compare, historical_rows, load_module, ROOT
from v7_data import article_rows, check_article_overlap, clean_title, training_samples


class V7Tests(unittest.TestCase):
    def test_matched_arms_share_rows_and_replace_only_nbc_videos(self):
        with TemporaryDirectory() as directory:
            train = Path(directory) / 'train.csv'
            with train.open('w', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(('url', 'text', 'label', 'split', 'group', 'sitemap_type'))
                for i in range(40):
                    writer.writerow((f'https://www.foxnews.com/world/story-{i}',
                                     'fox-story', 'FoxNews', 'train', f'fox{i}', 'articles'))
                    writer.writerow((f'https://www.nbcnews.com/news/story-rcna{i}',
                                     'nbc-story', 'NBC', 'train', f'nbc{i}', 'articles'))
                    writer.writerow((f'https://www.nbcnews.com/video/story-{i}',
                                     'nbc-video', 'NBC', 'train', f'video{i}', 'video'))
            arms = training_samples(train, 16, 42)
            self.assertEqual(arms, training_samples(train, 16, 42))
            self.assertEqual(len({row[4] for row in arms['articles']}), 32)
            replacements = [(old, new) for old, new in zip(arms['control'], arms['articles']) if old != new]
            self.assertEqual(len(replacements), 12)
            for old, new in replacements:
                self.assertEqual(old[2:4], ('NBC', 'video'))
                self.assertEqual(new[2:4], ('NBC', 'article'))
                self.assertEqual(len(old[1].split()), len(new[1].split()))

    def test_independent_articles_follow_evaluator_and_reject_event_overlap(self):
        with TemporaryDirectory() as directory:
            article_file = Path(directory) / 'articles.csv'
            article_file.write_text(
                'url,event_id\n'
                'https://www.foxnews.com/world/caf%C3%A9-residents-hear-news-2026.html,event\n'
                'https://www.nbcnews.com/news/city-votes-on-bus-routes-rcna249,event\n', encoding='utf-8',
            )
            rows = article_rows(article_file)
            self.assertEqual([row[1] for row in rows], [clean_title(row[0]) for row in rows])
            evaluator = load_module(ROOT / 'eval/eval_project_b.py', 'test_v7_evaluator')
            self.assertEqual([row[1:3] for row in rows],
                             [row[1:3] for row in historical_rows(article_file, evaluator)])
            with self.assertRaisesRegex(ValueError, 'share a title signature or event_id'):
                check_article_overlap(article_file, rows, rows)

    def test_paired_counts_expose_errors_in_both_directions(self):
        rows = [('', 'fox', 'FoxNews', ''), ('', 'nbc', 'NBC', '')]
        result = compare(rows, ['FoxNews', 'FoxNews'], ['NBC', 'NBC'], 1.0)
        self.assertEqual((result['corrected'], result['new_errors'], result['net_correct']), (1, 1, 0))
        self.assertEqual(result['recall_delta'], {'FoxNews': 1.0, 'NBC': -1.0})
