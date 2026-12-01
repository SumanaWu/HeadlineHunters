"""Verify the frozen inputs and reproduce the indexed V6 training workflow locally."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from verify_release import digest, read_json


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'pipeline/v6'
DATA = ROOT / 'data/v5'
V5 = ROOT / 'data/v5_release_reference'
ASSETS = ROOT / 'data/v6_reproduction'
SELECTED = ASSETS / 'selected_run'
DATA_MANIFEST = ROOT / 'output/dataset_v5/manifest.json'
FILES = ('model.py', 'preprocess.py', 'model.pt')
SPLITS = ('train', 'calibration', 'dev', 'audit')


def check_inputs():
    """Check actual files against the original release and experiment receipts."""
    release = read_json(ROOT / 'results/release_manifest.json')
    dataset = read_json(DATA_MANIFEST)
    lock = read_json(SELECTED / 'selection_lock.json')
    earlier = read_json(ASSETS / 'earlier_split/split_receipt.json')['files']
    replay = read_json(ASSETS / 'baseline_replay/results.json')
    comparison = read_json(SELECTED / 'comparison.json')
    fits = {arm: read_json(SELECTED / f'{arm}_fit.json') for arm in ('control', 'treatment')}
    reference = read_json(V5 / 'provenance.json')['sha256']
    if reference != release['team_v5_sha256'] or reference != {
            k: v['sha256'] for k, v in lock['release_sha256'].items()}:
        raise ValueError('The archived V5 provenance differs from the V6 training lock')
    if comparison['status'] != 'complete' or any(fit['steps'] != 512 for fit in fits.values()):
        raise ValueError('The selected archive lacks a completed 512-step control run')

    checks = {
        **{V5 / name: sha for name, sha in reference.items()},
        **{ROOT / 'submission/v6_release' / name: release['files'][name]['sha256'] for name in FILES},
        **{SELECTED / f'{arm}_tail.pt': fit['weights_sha256'] for arm, fit in fits.items()},
        SELECTED / 'a_mix_selection.csv': lock['selection_sha256'],
        SELECTED / 'a_eval_groups.json': lock['a_eval_groups_sha256'],
    }
    for stage in SPLITS:
        name = stage + '.csv'
        if dataset['files'][name] != lock['source_data'][name]['sha256']:
            raise ValueError(f'Dataset receipts disagree for {name}')
        if earlier[stage]['sha256'] != lock['prevent_overlap_with_previous_v6_splits'][stage]['sha256']:
            raise ValueError(f'Earlier V6 split receipts disagree for {name}')
        checks[DATA / name] = dataset['files'][name]
        checks[ASSETS / 'earlier_split' / name] = earlier[stage]['sha256']
    for stage in ('dev', 'audit'):
        prior = replay['cohorts'][f'v5_{stage}']
        if prior['sha256'] != dataset['files'][f'{stage}.csv']:
            raise ValueError(f'Archived predictions used a different {stage} dataset')
        checks[ASSETS / 'baseline_replay' / f'v5_{stage}_predictions.csv'] = prior['prediction_csv_sha256']
    for stage in ('dev', 'audit', 'article_probe'):
        checks[SELECTED / f'{stage}_predictions.csv'] = comparison['cohorts'][stage]['predictions_sha256']
    for path, expected in checks.items():
        if digest(path) != expected:
            raise ValueError(f'SHA-256 mismatch for {path.relative_to(ROOT)}')
    print(f'Verified {len(checks)} frozen inputs and release files.', flush=True)
    return release, lock


@contextmanager
def original_layout():
    """Expose its input layout to the original trainer inside a temporary directory."""
    with TemporaryDirectory(prefix='headlinehunters-v6-') as directory:
        work = Path(directory)
        links = {
            'submission/v5_release': V5,
            'output/dataset_v5/manifest.json': DATA_MANIFEST,
            'Final Proj B/eval_project_b.py': ROOT / 'Final Proj B/eval_project_b.py',
            'pipeline/common.py': ROOT / 'pipeline/common.py',
            'experiments/v6/data/a': DATA,
            'experiments/v6/split': ASSETS / 'earlier_split',
            'experiments/v6/prepare.py': SCRIPTS / 'prepare.py',
            'experiments/v6/fit_sparse.py': SCRIPTS / 'fit_sparse.py',
            'experiments/v6_next/inputs/replay': ASSETS / 'baseline_replay',
        }
        for rel, source in links.items():
            dest = work / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(source, target_is_directory=source.is_dir())
        yield work


def prepare_or_train(args, lock):
    deadline = time.time() + args.minutes * 60
    with original_layout() as work:
        if args.action == 'train':
            subprocess.run(
                [sys.executable, '-B', str(SCRIPTS / 'train_mix.py'), '--repo', str(work),
                 '--output', str(args.output), '--deadline', str(deadline)], check=True)
        else:
            sys.path.insert(0, str(SCRIPTS))
            from prepare_mix import register, stage

            prep = register(work)
            args.repo = work
            args.deadline = deadline
            args.output.mkdir(parents=True, exist_ok=False)
            stage(args, prep, read_json, lock['release_sha256'])
        for filename, key in (('a_mix_selection.csv', 'selection_sha256'),
                              ('a_eval_groups.json', 'a_eval_groups_sha256')):
            if digest(args.output / filename) != lock[key]:
                raise ValueError(f'Regenerated split differs from the original V6 lock: {filename}')
    print('Grouping and matched sample selection match the original V6 experiment byte for byte.')


def export(args, release):
    """Use the historical packers and keep their intermediate output in temporary storage."""
    sys.path.insert(0, str(SCRIPTS))
    import compare_indexed
    import package_trial

    source = args.training_run or SELECTED
    with TemporaryDirectory(prefix='headlinehunters-v6-pack-') as directory:
        interim = Path(directory) / 'without_index'
        tail_sha, keys = package_trial.pack(ROOT, interim, source, V5, release['team_v5_sha256'])
        result = compare_indexed.build(V5, interim, args.output, {'overwritten_tensor_keys': keys}, package_trial)
    if result['index_sha256'] != release['exact_index']['sha256']:
        raise ValueError('The frozen V5 title index changed')
    if set(result['changed_fallback_tensors']) != {
            key.removeprefix('base.') for key in release['changed_tensors_vs_team_v5']}:
        raise ValueError('The exported BERT tail replaces an unexpected set of parameters')
    print('Selected BERT tail SHA-256:', tail_sha)
    if args.training_run is None:
        expected = {name: release['files'][name]['sha256'] for name in FILES}
        if result['files'] != expected:
            # Equal tensors may be serialized differently across PyTorch builds.
            import torch
            baseline = torch.load(ROOT / 'submission/v6_release/model.pt', weights_only=True,
                                  map_location='cpu', mmap=True)
            state = torch.load(args.output / 'model.pt', weights_only=True, map_location='cpu', mmap=True)
            if set(state) != set(baseline) or any(not torch.equal(v, baseline[k]) for k, v in state.items()):
                raise ValueError('Archived export differs from the official V6 tensors')
            if any(result['files'][name] != expected[name] for name in ('model.py', 'preprocess.py')):
                raise ValueError('Archived export runtime or preprocessing changed')
            print('Export matches all official V6 tensors. This backend serialized the state differently.')
        else:
            print('All three exported files match the official V6 SHA-256 hashes.')
    print('Three-file output:', args.output)


def write_report(args):
    with original_layout() as work:
        source = work / 'experiments/v6_a_mix'
        source.symlink_to((args.training_run or SELECTED).resolve(), target_is_directory=True)
        subprocess.run(
            [sys.executable, '-B', str(SCRIPTS / 'report_mix.py'), '--input', str(source),
             '--output', str(args.output)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('check', help='Verify frozen data, baseline, tail and published files')
    for name, description in (
            ('prepare', 'Regenerate the selected groups without training'),
            ('train', 'Rerun the original matched training and paired evaluation')):
        command = actions.add_parser(name, help=description)
        command.add_argument('--output', required=True, type=Path)
        command.add_argument('--minutes', type=float, default=30)
    for name, description in (
            ('export', 'Assemble the selected indexed V6 checkpoint'),
            ('report', 'Validate the two saved tails and regenerate the paired analysis')):
        command = actions.add_parser(name, help=description)
        command.add_argument('--output', required=True, type=Path)
        command.add_argument('--training-run', type=Path, help='Use a fresh run instead of the archived run')
    args = parser.parse_args()
    if args.action != 'check':
        args.output = args.output.resolve()
        if args.output.exists():
            parser.error('--output must be a new path')
    if args.action in ('prepare', 'train') and not args.minutes > 0:
        parser.error('--minutes must be positive')
    release, lock = check_inputs()
    if args.action in ('prepare', 'train'):
        prepare_or_train(args, lock)
    elif args.action == 'export':
        export(args, release)
    elif args.action == 'report':
        write_report(args)


if __name__ == '__main__':
    main()
