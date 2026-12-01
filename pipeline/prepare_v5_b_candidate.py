"""Export and benchmark a B candidate only after sufficient new eligible titles."""
import argparse
import json
import subprocess
import zipfile

from prepare_v5 import digest
from run_v5 import DATA, RESULTS, ROOT, SUBMISSION, now, python, write_json


def run():
    data = DATA.with_name('b')
    manifest = json.loads((data/'manifest.json').read_text(encoding='utf-8'))
    status = {'started_at':now(),'new_eligible':manifest['new_eligible'],
              'new_by_publisher':manifest['new_by_publisher']}
    path = RESULTS/'v5_batch_b_acceptance.json'
    if manifest['new_eligible'] < 100000:
        write_json(path,{**status,'status':'below_batch_threshold'})
        return
    package = SUBMISSION/'v5_batch_b_coverage'
    try:
        write_json(path,{**status,'status':'exporting'})
        python('export_lookup.py', SUBMISSION/'v5_v4_fallback', package,data/'index.csv')
        reports = {}
        for platform in ('windows','linux'):
            write_json(path,{**status,'status':'cpu_acceptance','platform':platform,'reports':reports})
            output = RESULTS/f'v5_cpu_{platform}_v5_batch_b_coverage.json'
            args = ['pipeline/cpu_acceptance_v5.py',package.relative_to(ROOT).as_posix(),
                    data.relative_to(ROOT).as_posix(),output.relative_to(ROOT).as_posix()]
            if platform == 'windows':
                command = [str(ROOT/'.venv-eval/Scripts/python.exe'),*args]
            else:
                linux_root = f'/mnt/{ROOT.drive[0].lower()}/' + '/'.join(ROOT.parts[1:])
                command = ['wsl.exe','-d','Ubuntu','--cd',linux_root,'.venv-linux/bin/python',*args]
            subprocess.run(command,cwd=ROOT,check=True)
            report = json.loads(output.read_text(encoding='utf-8'))
            reports[platform] = {'file':output.name,'worst_cold_s':max(
                group['worst_cold_s'] for group in report['groups'].values())}
        if any(result['worst_cold_s'] >= 420 for result in reports.values()):
            raise ValueError('CPU acceptance exceeded 420 seconds')
        archive = ROOT/'output/v5/v5_batch_b_coverage.zip'
        temp = archive.with_suffix('.tmp')
        hashes = {}
        with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_STORED) as bundle:
            for name in ('model.py','model.pt','preprocess.py'):
                hashes[name] = digest(package/name)
                bundle.write(package/name,arcname=name)
        temp.replace(archive)
        write_json(path,{**status,'status':'locally_accepted','reports':reports,'sha256':hashes,
                         'zip':archive.relative_to(ROOT).as_posix(),'ended_at':now()})
    except Exception as error:
        write_json(path,{**status,'status':'failed','error':str(error),'ended_at':now()})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-pid', type=int, action='append', default=[])
    options = parser.parse_args()
    for pid in options.wait_pid:
        subprocess.run(['powershell.exe','-NoProfile','-Command',
                        f'Wait-Process -Id {pid} -ErrorAction SilentlyContinue'])
    run()
