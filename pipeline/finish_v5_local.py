"""Benchmark locked packages and assemble local submission bundles."""
import argparse
import json
from pathlib import Path
import subprocess
import zipfile

from run_v5 import ROOT, RESULTS, DATA, STATUS, now, write_json


def accept(wait_pid):
    if wait_pid:
        subprocess.run(['powershell.exe', '-NoProfile', '-Command',
                        f'$p = Get-Process -Id {int(wait_pid)} -ErrorAction SilentlyContinue; '
                        'if ($p) { $p | Wait-Process }'], check=True)
    progress = json.loads(STATUS.read_text(encoding='utf-8'))
    if progress['stages']['audit']['status'] != 'complete':
        raise RuntimeError('Training and the locked audit must complete before CPU acceptance')
    stage = progress['stages']['cpu_acceptance']
    if stage['status'] == 'complete':
        return
    stage.pop('error', None)
    stage.pop('ended_at', None)
    stage.update(status='running', started_at=now())
    save = lambda: write_json(STATUS, {**progress, 'updated_at': now()})
    save()

    def run(platform, name, folder):
        report = RESULTS/f'v5_cpu_{platform}_{name}.json'
        arguments = ['pipeline/cpu_acceptance_v5.py', folder.relative_to(ROOT).as_posix(),
                     DATA.relative_to(ROOT).as_posix(), report.relative_to(ROOT).as_posix()]
        if platform == 'windows':
            command = [str(ROOT/'.venv-eval/Scripts/python.exe'), *arguments]
        else:
            drive = ROOT.drive[0].lower()
            linux_root = f'/mnt/{drive}/' + '/'.join(ROOT.parts[1:])
            command = ['wsl.exe', '-d', 'Ubuntu', '--cd', linux_root, '.venv-linux/bin/python', *arguments]
        subprocess.run(command, cwd=ROOT, check=True)
        return json.loads(report.read_text(encoding='utf-8')), report.relative_to(ROOT).as_posix()

    try:
        folders = {'v4_official': ROOT/'submission/final', **{
            entry['name']:Path(entry['path'])
            for entry in progress['stages']['audit']['result']['lock']['candidates']}}
        measurements = {}
        for platform in ('windows', 'linux'):
            measurements[platform] = {}
            for name, folder in folders.items():
                stage['current'] = {'platform': platform, 'model': name}
                save()
                timing, path = run(platform, name, folder)
                all_miss = timing['groups']['all_miss_16000']['worst_cold_s']
                ceiling = max(group['worst_cold_s'] for group in timing['groups'].values())
                measurements[platform][name] = {'report':path, 'all_miss_worst_s':all_miss,
                                                'worst_cold_s':ceiling, 'cpu_420s_pass':ceiling<420}
        packages = {}
        for name, folder in folders.items():
            if name == 'v4_official':
                continue
            accepted = all(records[name]['cpu_420s_pass'] for records in measurements.values())
            targets = all(records[name]['all_miss_worst_s'] < min(
                300, records['v4_official']['all_miss_worst_s']) for records in measurements.values())
            packages[name] = {'cpu_contract_pass':accepted, 'all_miss_speed_goal_pass':targets}
            if accepted:
                directory = ROOT/'output/v5'
                directory.mkdir(exist_ok=True)
                archive = directory/f'{name}.zip'
                temporary = archive.with_suffix('.tmp')
                with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED) as bundle:
                    for filename in ('model.py','model.pt','preprocess.py'):
                        bundle.write(folder/filename, arcname=filename)
                temporary.replace(archive)
                packages[name]['zip'] = archive.relative_to(ROOT).as_posix()
        stage.pop('current', None)
        stage.update(status='complete', ended_at=now(), result={'measurements':measurements,'packages':packages})
    except Exception as error:
        stage.update(status='failed', ended_at=now(), error=str(error))
        raise
    finally:
        save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-queue', type=int)
    accept(parser.parse_args().wait_queue)
