"""File and path helpers used by the v7 pipeline."""

from hashlib import file_digest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / 'data/frozen_corpus'
TRAINING_MANIFEST = ROOT / 'data/v7_training_manifest.json'
RELEASE_MANIFEST = ROOT / 'results/v7_release_manifest.json'
V6 = ROOT / 'data/v6_release_reference'
EVALUATOR = ROOT / 'eval/eval_project_b.py'


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'SHA-256 mismatch: {path}')
    return expected


def training_manifest():
    checked(TRAINING_MANIFEST, read_json(RELEASE_MANIFEST)['training_manifest_sha256'])
    return read_json(TRAINING_MANIFEST)


def verified_evaluator():
    checked(EVALUATOR, read_json(RELEASE_MANIFEST)['evaluator_sha256'])
    return EVALUATOR
