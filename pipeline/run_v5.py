"""Resume the local v5 experiment queue without contacting the leaderboard."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import zipfile

from prepare_v5 import digest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results'
DATA = ROOT/'data/v5/a'
SUBMISSION = ROOT/'submission'
STATUS = RESULTS/'v5_progress.json'


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def write_json(path, record):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2), encoding='utf-8')
    temporary.replace(path)


def python(script, *args):
    subprocess.run([sys.executable, '-u', str(ROOT/'pipeline'/script), *map(str, args)],
                   cwd=ROOT, check=True)


def archive():
    best = json.loads((RESULTS/'best_submission.json').read_text(encoding='utf-8'))
    frozen = SUBMISSION/'submitted_versions/v4_20261124T015040Z'
    frozen.mkdir(parents=True, exist_ok=True)
    for filename, expected in best['sha256'].items():
        source = SUBMISSION/'final'/filename
        if digest(source) != expected:
            raise ValueError(f'v4 baseline SHA-256 mismatch: {filename}')
        if not (frozen/filename).exists():
            temporary = frozen/(filename + '.tmp')
            shutil.copyfile(source, temporary)
            temporary.replace(frozen/filename)
        if digest(frozen/filename) != expected:
            raise ValueError(f'Corrupt v4 archive member: {filename}')
    write_json(frozen/'official.json', best)
    return {'path': str(frozen), 'sha256': best['sha256']}


def collect(wait_pid):
    if wait_pid:
        subprocess.run(['powershell.exe', '-NoProfile', '-Command',
                        f'$p = Get-Process -Id {int(wait_pid)} -ErrorAction SilentlyContinue; '
                        'if ($p) { $p | Wait-Process }'], check=True)
    python('collect_v5.py')
    return {p.parent.name: json.loads(p.read_text(encoding='utf-8'))
            for p in sorted((ROOT/'data/v5/raw').glob('*/status.json'))}


def freeze():
    if not DATA.exists():
        python('prepare_v5.py', '--destination', DATA)
    manifest = json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['files'].items():
        if digest(DATA/name) != expected:
            raise ValueError(f'v5 frozen data changed: {name}')
    return {k: v for k, v in manifest.items() if k != 'sources'}


def launch_model(model, lr, max_train, epochs, seed=42, teacher=None, anchor_weight=1, *,
                 trainer_options=()):
    name = model['id']
    initial = RESULTS/model['initialize']/'best.pt'
    args = ['--device', 'cuda', '--explicit-splits', '--balanced', '--strict-balance',
            '--bf16', '--initialize', initial, '--name', name, '--lr', lr,
            '--batch-size', 16, '--grad-accum', 4, '--max-length', 64, '--dev-limit', 10000,
            '--max-train', max_train, '--epochs', epochs, '--seed', seed, '--patience', 2,
            '--anchor-weight', anchor_weight]
    if teacher:
        args.extend(['--teacher', RESULTS/teacher/'best.pt'])
    python('train_distilbert.py', *args, *trainer_options, DATA/'train.csv', DATA/'dev.csv')
    output = RESULTS/name
    records = [json.loads(line) for line in (output/'metrics.jsonl').read_text().splitlines()]
    return {'lr': lr, 'seed': seed, 'max_train': max_train, 'epochs': records,
            'dev_accuracy': max(row['dev_accuracy'] for row in records),
            'checkpoint_sha256': digest(output/'best.pt'), 'teacher': teacher, 'anchor_weight': anchor_weight,
            'metrics_path': (output/'metrics.jsonl').relative_to(ROOT).as_posix()}


def select_models(settings, run, stage):
    models = settings['models']
    for model in models:
        if model['stage'] != stage:
            continue
        if stage == 'pilot':
            run(model['id'], lambda: launch_model(model, model['lr'], 100000, 1))
        else:
            eligible = [trial for trial in models if trial['stage']=='pilot'
                        and trial['family']==model['select_lr_from']]
            best = max(eligible, key=lambda trial:run(trial['id'])['dev_accuracy'])
            configuration = {**model, 'initialize': best['initialize']}
            run(model['id'], lambda: launch_model(configuration, best['lr'], 200000, 3,
                                                  teacher=model.get('teacher')))


def fusion(run):
    variants = ('v5_bert_supervised', 'v5_bert_distilled')
    winner = max(variants, key=lambda name:run(name)['dev_accuracy'])
    neural = SUBMISSION/'v5_neural'
    distil = SUBMISSION/'v5_distil'
    output = RESULTS/'v5_fusion'
    package = SUBMISSION/'v5_fusion'
    pilot = 'v5_distil_lr2e5'
    python('export_distilbert.py', RESULTS/winner, neural)
    python('export_distilbert.py', RESULTS/pilot, distil)
    python('fit_v4_fusion.py', neural, '--data', DATA, '--output', output)
    python('export_neural_fusion.py', '--neural-source', neural, '--artifact', output/'fusion.joblib',
           '--destination', package)
    metrics = json.loads((output/'metrics.json').read_text(encoding='utf-8'))
    return {'neural_checkpoint': winner, 'distil_checkpoint': pilot, **metrics}


def dev():
    from evaluate_v5 import compare

    packages = [
        ('v4_official', SUBMISSION/'final', False),
        ('v5_bert', SUBMISSION/'v5_neural', False),
        ('v5_distil', SUBMISSION/'v5_distil', False),
        ('v5_fusion', SUBMISSION/'v5_fusion', False),
    ]
    return compare(DATA/'dev.csv', packages=packages, destination=RESULTS/'v5_dev_comparison.json')


def lock_and_audit(results):
    from evaluate_v5 import compare

    old = SUBMISSION/'final'
    unwrapped = SUBMISSION/'v5_v4_fallback'
    choices = {'v4_official': unwrapped, 'v5_bert': SUBMISSION/'v5_neural',
               'v5_distil': SUBMISSION/'v5_distil', 'v5_fusion': SUBMISSION/'v5_fusion'}
    selected = max(choices, key=lambda name: (results['models'][name]['accuracy'],
                                               -results['models'][name]['inference_s']))
    lock_path = RESULTS/'v5_audit_lock.json'
    data_hash = digest(DATA/'manifest.json')
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding='utf-8'))
        if lock['dev_winner'] != selected or lock['data_sha256'] != data_hash:
            raise ValueError('Audit already locked to a different model or data snapshot')
        for entry in lock['candidates']:
            for filename, expected in entry['sha256'].items():
                if digest(Path(entry['path'])/filename) != expected:
                    raise ValueError(f'Locked package has changed: {entry["name"]}/{filename}')
    else:
        lock = export_locked_candidates(old, unwrapped, choices[selected], selected, data_hash)
        write_json(lock_path, lock)
    packages = [
        ('v4_official', old, True),
        *((entry['name'], Path(entry['path']), True) for entry in lock['candidates'])
    ]
    audit = compare(DATA/'audit.csv', packages=packages, destination=RESULTS/'v5_audit_comparison.json')
    return {'lock': lock, 'audit': audit}


def export_locked_candidates(old, unwrapped, selected_package, selected, data_hash):
    unwrapped.mkdir(exist_ok=True)
    # Extract the fallback from the exact archived v4 package.
    import torch
    code = (old/'model.py').read_text(encoding='utf-8')
    code = code.split('class Model(nn.Module):')[-1]
    if 'self.base = BaseModel()' not in code:
        raise ValueError('v4 wrapper differs from the verified layout')
    raw = (old/'model.py').read_text(encoding='utf-8')
    module = raw[raw.index('\n')+1:raw.rindex('class Model(nn.Module):')]
    module = module.replace('class BaseModel(nn.Module):','class Model(nn.Module):')
    (unwrapped/'model.py').write_text(module, encoding='utf-8')
    shutil.copyfile(old/'preprocess.py', unwrapped/'preprocess.py')
    state = torch.load(old/'model.pt', weights_only=True, map_location='cpu')
    torch.save({key.removeprefix('base.'): value for key, value in state.items()
                if key.startswith('base.')}, unwrapped/'model.pt')
    del state

    candidates = {'v5_coverage_package': unwrapped, 'v5_combined_package': selected_package}
    indexed = {}
    for name, base in candidates.items():
        if base in indexed:
            continue
        target = SUBMISSION/name
        python('export_lookup.py', base, target, DATA/'index.csv')
        indexed[base] = {'name': name, 'path': str(target),
                         'sha256': {p.name: digest(p) for p in sorted(target.iterdir())
                                    if p.name in {'model.py', 'model.pt', 'preprocess.py'}}}
    return {'dev_winner': selected, 'data_sha256': data_hash, 'candidates': list(indexed.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-collector', type=int)
    parser.add_argument('--data-only', action='store_true')
    args = parser.parse_args()
    os.environ['PYTHONUTF8'] = '1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    settings = json.loads((RESULTS/'v5_experiments.json').read_text(encoding='utf-8'))
    status = json.loads(STATUS.read_text(encoding='utf-8')) if STATUS.exists() else {
        'goal': settings['goal'], 'created_at': now(), 'stages': {
            entry['id']: {'status': 'queued' if entry['execution']=='queue' else entry['execution']}
            for entry in settings['stages']}, 'models': {
                m['id']: {'status': 'queued' if m['stage'] in {'pilot','expand','fusion','audit'} else 'pending'}
                for m in settings['models']},
        'official': {'v4_baseline': settings['baseline'], 'v5_result': None},
    }
    status['pid'] = os.getpid()
    status['state'] = 'running'
    current = None

    def update():
        status['updated_at'] = now()
        write_json(STATUS, status)

    def run(name, action=None):
        nonlocal current
        record = status['stages'].get(name) or status['models'][name]
        if record['status'] == 'complete' or action is None:
            return record['result']
        parent = current
        current = name
        record.update(status='running', started_at=now())
        status['current'] = current
        update()
        try:
            result = action()
        except Exception as error:
            record.update(status='failed', ended_at=now(), error=str(error))
            update()
            raise
        record.pop('error', None)
        record.update(status='complete', ended_at=now(), result=result)
        current = parent
        status['current'] = current
        update()
        return result

    try:
        run('archive_v4', archive)
        run('collect_a', lambda: collect(args.wait_collector))
        run('freeze_a', freeze)
        if not args.data_only:
            run('pilot', lambda: select_models(settings, run, 'pilot'))
            run('expand', lambda: select_models(settings, run, 'expand'))
            fitted = run('fusion', lambda: fusion(run))
            run('v5_word_svm', lambda: [r for r in fitted['linear'] if r['feature']=='word'])
            run('v5_char_svm', lambda: [r for r in fitted['linear'] if r['feature']=='char'])
            run('v5_fusion', lambda: fitted['results'])
            comparison = run('local_dev', dev)
            audited = run('audit', lambda: lock_and_audit(comparison))
            for candidate in audited['lock']['candidates']:
                run(candidate['name'], lambda: candidate)
            if 'v5_combined_package' not in [p['name'] for p in audited['lock']['candidates']]:
                status['models']['v5_combined_package'] = {
                    'status': 'not_selected', 'reason': 'The v4 fallback won on v5 dev'}
        status['state'] = 'data_frozen' if args.data_only else 'local_queue_complete'
    except Exception:
        status['state'] = 'failed'
        raise
    finally:
        update()


if __name__ == '__main__':
    # UTF-8 mode is read at Python startup. The official evaluator uses the
    # process default for its temporary CSV, including decoded Unicode slugs.
    if os.name == 'nt' and not sys.flags.utf8_mode:
        raise SystemExit(subprocess.call([sys.executable, '-X', 'utf8', __file__, *sys.argv[1:]]))
    main()
