from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from finetune_v7_hard import GROUPS, choose_candidate, pick_training, tail_candidates
from probe_v7_format_fusion import apply_policy
from probe_v7_article_svm import apply as apply_article_policy
from probe_fox_video_routing import choose as choose_video_route
from distill_v7_tiered import select_samples as choose_distillation_examples
from refine_v7_format import decision
from train_v7_fox_video import normalize_title, partition
from datetime import date


class V7HardTests(unittest.TestCase):
    def test_distillation_keeps_equal_replay_and_correction_batch_halves(self):
        pool = [(f'{label}-{fmt}-{i}', 'headline', label, fmt, str(i))
                for label, fmt in GROUPS for i in range(20)]
        sign = np.array([1. if row[2] == 'NBC' else -1. for row in pool])
        baseline = np.array([value if i % 2 else -value for i, value in enumerate(sign)])
        rows = choose_distillation_examples(pool, baseline, baseline, np.array([sign, -sign]), 8, 31)
        self.assertEqual(Counter(row[5] for row in rows), {'preserve': 8, 'correction': 8})
        for row in rows:
            if row[5] == 'correction':
                self.assertEqual(row[-1] > 0, row[2] == 'NBC')

    def test_mining_preserves_quotas_and_disjoint_examples(self):
        pool = [(str(i), 'title', label, fmt, f'{label}:{fmt}:{i}')
                for label, fmt in GROUPS for i in range(40)]
        margins = np.zeros(len(pool))
        sampled = pick_training(pool, margins, 8, 1)
        self.assertEqual(Counter(row[2:4] for row in sampled), dict(zip(GROUPS, (16, 8, 8))))
        self.assertEqual(len({row[4] for row in sampled}), len(sampled))
        self.assertEqual(sampled, pick_training(pool, margins, 8, 1))

    def test_all_fractions_use_one_update_from_v7(self):
        initial, trained = {'weight': torch.tensor([2.])}, {'weight': torch.tensor([10.])}
        results = tail_candidates(initial, trained)
        self.assertEqual([item['weight'].item() for item in results.values()], [4., 6., 10.])
        self.assertEqual(initial['weight'].item(), 2.)

    def test_selection_protects_fox_and_prefers_v7_on_tie(self):
        def stats(correct, fox_delta):
            return {'correct': correct, 'recall_delta': {'FoxNews': fox_delta}}

        scores = {'v7': stats(50, 0), '25%': stats(51, 0),
                  '50%': stats(50, .01), '100%': stats(60, -.01)}
        self.assertEqual(choose_candidate(scores), '25%')
        scores['25%'] = stats(50, 0)
        self.assertEqual(choose_candidate(scores), 'v7')

    def test_format_gate_changes_only_high_confidence_unmatched_titles(self):
        scores = {'v7': np.array([-1., -1., -1.]), 'bert': np.ones(3), 'svm': np.full(3, -2.)}
        policy = {'threshold': .5, 'svm_scale': 0., 'bias_delta': -.1}
        prediction, routed = apply_policy(scores, np.array([True, False, True]), np.array([.7, .8, .5]), 0., policy)
        self.assertEqual(routed.tolist(), [True, False, False])
        self.assertEqual(prediction.tolist(), [True, False, False])

    def test_second_tier_preserves_index_and_requires_a_small_margin(self):
        scores = {'v7': np.full(4, -1.), 'bert': np.array([1., 1., 1., 1.]),
                  'svm': np.array([-2.2, -2.2, -4., -2.2])}
        policy = {'threshold': .5, 'svm_scale': .5, 'bias_delta': 0., 'refinement':
                  {'threshold': .8, 'svm_scale': 0., 'bias_delta': 0., 'max_margin': .5}}
        labels, refined = decision(scores, [None, 'FoxNews', None, None],
                                   np.array([.9, .9, .9, .7]), 0., policy)
        self.assertEqual(refined.tolist(), [True, False, False, False])
        self.assertEqual(labels.tolist(), [True, False, False, False])

    def test_directional_gate_uses_separate_margins(self):
        scores = {'v7': np.array([-1., 1., -1.]), 'bert': np.array([1., -1., 1.]),
                  'svm': np.array([-2.4, 2.4, -2.4])}
        fox_to_nbc = {'threshold': .8, 'svm_scale': 0., 'bias_delta': 0., 'max_margin': .3,
                      'require_disagreement': True}
        nbc_to_fox = {**fox_to_nbc, 'max_margin': .1}
        policy = {'threshold': .5, 'svm_scale': .5, 'bias_delta': 0., 'directional':
                  {'fox_to_nbc': fox_to_nbc, 'nbc_to_fox': nbc_to_fox}}
        labels, flips = decision(scores, [None, None, 'FoxNews'], np.full(3, .9), 0., policy)
        self.assertEqual(labels.tolist(), [True, True, False])
        self.assertEqual(flips.tolist(), [True, False, False])

    def test_article_replacement_preserves_index_and_video_route(self):
        scores = {'v7': np.full(3, -.5), 'bert': np.zeros(3), 'svm': np.full(3, -.5)}
        policy = {'max_style': .5, 'max_margin': 1., 'new_weight': 1., 'bias': 0.}
        predictions, changed = apply_article_policy({'threshold': .5}, scores, [None, 'FoxNews', None],
                                                    np.array([0., 0., 1.]), 0., np.ones(3), policy,
                                                    np.zeros(3, dtype=bool))
        self.assertEqual(changed.tolist(), [True, False, False])
        self.assertEqual(predictions.tolist(), [True, False, False])

    def test_video_metadata_normalization_and_date_cutoffs(self):
        self.assertEqual(normalize_title('Café—News 2026, 3rd update'), 'café news update')
        self.assertEqual(partition(date(2026, 9, 30)), 'video_train')
        self.assertEqual(partition(date(2026, 10, 1)), 'video_calibration')
        self.assertEqual(partition(date(2026, 11, 16)), 'video_heldout')

    def test_video_route_rejects_accuracy_gain_with_nbc_recall_loss(self):
        rows = []
        for label, candidate in zip(('FoxNews', 'FoxNews', 'NBC', 'NBC'),
                                    ('FoxNews', 'FoxNews', 'FoxNews', 'NBC')):
            rows.append({'label': label, 'tiered': 'NBC', 'index_hit': '',
                         **{f'both_video_{rate}': candidate for rate in (25, 50, 100)}})
        guarded, exploratory, _ = choose_video_route(rows, {'format': np.ones(4)}, {'format': .9},
                                                      np.ones(4, dtype=bool))
        self.assertIsNone(guarded)
        self.assertIsNotNone(exploratory)
