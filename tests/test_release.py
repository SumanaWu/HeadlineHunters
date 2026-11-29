"""V6 package and preprocessing regression checks."""

import csv
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pipeline.verify_release import digest, read_json, verify_package


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = read_json(ROOT / 'results/release_manifest.json')


class V6ReleaseTests(unittest.TestCase):
    def test_release_loads_strictly_on_cpu(self):
        folder, _ = verify_package(ROOT, MANIFEST)
        self.assertEqual(folder, ROOT / 'submission/v6_release')
        self.assertEqual(MANIFEST['checkpoint_tensor_count'], 209)

    def test_preprocess_retains_cleaned_headlines_in_order(self):
        path = ROOT / 'submission/v6_release/preprocess.py'
        spec = importlib.util.spec_from_file_location('verified_v6_preprocess', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / 'urls.csv'
            with source.open('w', newline='', encoding='utf-8-sig') as handle:
                writer = csv.writer(handle)
                writer.writerows([
                    ['url'],
                    ['https://foxnews.example/local/Caf%C3%A9-new-item-2026.HTML'],
                    ['https://nbcnews.example/section/City_10th-UPDATE.shtml'],
                    [''],
                    ['/headline-9-headline'],
                ])
            texts, labels = module.prepare_data(source)
        self.assertEqual(texts, ['café new item', 'city update', '', 'headline headline'])
        self.assertEqual(labels, [])

    def test_release_receipts_match_recorded_artifacts(self):
        for path, sha in MANIFEST['frozen_inputs'].items():
            self.assertEqual(digest(ROOT / path), sha, path)
        evaluation = read_json(ROOT / 'results/v6_eval_reproduction.json')
        self.assertEqual(evaluation['package_sha256'],
                         {file: info['sha256'] for file, info in MANIFEST['files'].items()})
        course = read_json(ROOT / 'results/v6_official.json')
        winner = max(course['results'], key=lambda name: course['results'][name]['accuracy'])
        self.assertEqual(winner, course['best_by_official_accuracy'])
        self.assertEqual(course['results'][winner]['correct'], 7882)


if __name__ == '__main__':
    unittest.main()
