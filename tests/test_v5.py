import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))

import run_v5


class V5EvaluationTests(unittest.TestCase):
    def test_dev_queue_passes_packages_and_destination_by_keyword(self):
        with patch('evaluate_v5.compare', autospec=True) as compare:
            run_v5.dev()

        self.assertEqual(compare.call_args.args, (run_v5.DATA / 'dev.csv',))
        self.assertEqual(compare.call_args.kwargs['destination'], run_v5.RESULTS / 'v5_dev_comparison.json')
        self.assertEqual(
            [entry[0] for entry in compare.call_args.kwargs['packages']],
            ['v4_official', 'v5_bert', 'v5_distil', 'v5_fusion'],
        )

    def test_compact_lookup_requires_full_unicode_key(self):
        import zlib
        from profile_v5_compact import COMPACT_RUNTIME, pack

        runtime = {'zlib':zlib}
        exec(COMPACT_RUNTIME, runtime)
        lookup = runtime['CompactTitles'](pack({'headline':'NBC','headline plus':'FoxNews','café':'NBC'}))
        self.assertEqual(lookup.get('headline'),'NBC')
        self.assertEqual(lookup.get('headline plus'),'FoxNews')
        self.assertEqual(lookup.get('café'),'NBC')
        self.assertNotIn('headline pl',lookup)
        self.assertNotIn('cafe',lookup)

    def test_accuracy_first_acceptance_is_inclusive(self):
        from v5_policy import close_local_accuracy, missing_correct, officially_met, required_correct

        self.assertTrue(officially_met(0.9988))
        self.assertFalse(officially_met(0.99875))
        self.assertEqual(required_correct(8000),7991)
        self.assertEqual(missing_correct(0.984875,8000),112)
        self.assertTrue(close_local_accuracy(0.810,0.808))
        self.assertFalse(close_local_accuracy(0.810,0.8079))
