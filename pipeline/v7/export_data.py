"""Reconstruct the v7 data selections from the already published training CSV."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from .paths import DEFAULT_DATA, checked, digest, training_manifest
from .probe_v7_format_fusion import format_samples
from .v7_data import training_samples


FIELDS = ('url', 'text', 'label', 'format', 'group')


def write_csv(path, header, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.dataset_dir / 'train.csv'
    corpus = training_manifest()['corpus']
    repository, revision = corpus['repository'], corpus['revision']
    source_hash = checked(source, corpus['files']['train.csv'])
    if args.output.exists():
        parser.error('--output must be a new directory')

    arms = training_samples(source, per_publisher=8192, seed=42)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in arms.items():
        write_csv(args.output / f'{name}_samples.csv', FIELDS, rows)
    fit, validation = format_samples(source, args.output / 'control_samples.csv', seed=79)
    write_csv(args.output / 'format_gate_samples.csv', ('role', *FIELDS),
              ((role, *row) for role, rows in (('fit', fit), ('validation', validation)) for row in rows))
    files = sorted(args.output.glob('*.csv'))
    manifest = {
        'scope': 'Deterministic reconstruction from the published training procedures and frozen corpus',
        'source': {'repository': repository, 'revision': revision, 'file': 'train.csv', 'sha256': source_hash},
        'bert_seed': 42,
        'released_arm': 'control',
        'format_gate_seed': 79,
        'bert_rows': {name: dict(Counter(f'{row[2]}/{row[3]}' for row in rows)) for name, rows in arms.items()},
        'format_gate_rows': {'fit': len(fit), 'validation': len(validation)},
        'files': {file.name: digest(file) for file in files},
    }
    (args.output / 'selection_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n',
                                                          encoding='utf-8', newline='\n')
    (args.output / 'README.md').write_text(
        '# HeadlineHunters v7 training selections\n\n'
        'These files reconstruct the deterministic v7 selections from the existing frozen train split.\n\n'
        '- `control_samples.csv` contains the 16,384 titles for the selected BERT adaptation.\n'
        '- `articles_samples.csv` contains the matched article-heavy comparison arm.\n'
        '- `format_gate_samples.csv` contains the NBC titles for format fitting and validation.\n'
        '- `selection_manifest.json` records the source hash, seeds, sample counts, and CSV hashes.\n\n'
        f'[Frozen source corpus](https://huggingface.co/datasets/{repository}/tree/{revision})\n',
        encoding='utf-8', newline='\n')
    print('Wrote v7 training selections to', args.output)


if __name__ == '__main__':
    main()
