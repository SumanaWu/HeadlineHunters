"""Verify the tied compact index candidate before its official comparison."""
import json
import struct
import subprocess
import sys
import zipfile
import zlib

import torch

from prepare_v5 import digest
from run_v5 import DATA, RESULTS, ROOT, SUBMISSION, now, write_json
from v5_policy import close_local_accuracy, goal


def prove_equivalence(reference, candidate):
    original = torch.load(reference/'model.pt',map_location='cpu',weights_only=True)
    revised = torch.load(candidate/'model.pt',map_location='cpu',weights_only=True)
    if original.keys()!=revised.keys():
        raise ValueError('The two model state dictionaries differ in structure')
    for key in original:
        if key != 'title_index' and not torch.equal(original[key],revised[key]):
            raise ValueError(f'The fallback tensor changed: {key}')
    titles = json.loads(zlib.decompress(original['title_index'].numpy().tobytes()))
    block = zlib.decompress(revised['title_index'].numpy().tobytes())
    count = struct.unpack_from('<I',block)[0]
    labels_at = 4+4*(count+1)
    keys_at = labels_at+count
    if count != len(titles):
        raise ValueError('The compact title count changed')
    previous = b''
    for index in range(count):
        start,end = struct.unpack_from('<II',block,4+4*index)
        name = block[keys_at+start:keys_at+end]
        label = {0:'FoxNews',1:'NBC'}[block[labels_at+index]]
        if name<=previous or titles.get(name.decode('utf-8'))!=label:
            raise ValueError('The known-title mapping changed')
        previous = name
    if digest(reference/'preprocess.py') != digest(candidate/'preprocess.py'):
        raise ValueError('The input normalization changed')
    return count


def main():
    candidate = SUBMISSION/'v5_profiles/compact'
    reference = SUBMISSION/'v5_coverage_package'
    status_path = RESULTS/'v5_compact_acceptance.json'
    state = {'status':'verifying','started_at':now(),'candidate':str(candidate.relative_to(ROOT))}
    write_json(status_path,state)
    try:
        state['same_title_count'] = prove_equivalence(reference,candidate)
        reports = {}
        for platform in ('windows','linux'):
            state.update(status='cpu_acceptance',platform=platform)
            write_json(status_path,state)
            output = RESULTS/('v5_index_compact.json' if platform=='windows' else 'v5_cpu_linux_compact.json')
            if platform=='windows':
                command = [sys.executable,str(ROOT/'pipeline/cpu_acceptance_v5.py'),str(candidate),str(DATA),str(output)]
            else:
                root = f'/mnt/{ROOT.drive[0].lower()}/'+'/'.join(ROOT.parts[1:])
                args = [candidate.relative_to(ROOT).as_posix(),DATA.relative_to(ROOT).as_posix(),
                        output.relative_to(ROOT).as_posix()]
                command = ['wsl.exe','-d','Ubuntu','--cd',root,'.venv-linux/bin/python',
                           'pipeline/cpu_acceptance_v5.py',*args]
            subprocess.run(command,cwd=ROOT,check=True)
            reports[platform] = json.loads(output.read_text(encoding='utf-8'))['groups']
        original = json.loads((RESULTS/'v5_index_dictionary.json').read_text(encoding='utf-8'))['groups']
        for workload,data in reports['windows'].items():
            def signature(group):
                return [run['prediction_sha256'] for run in group['trials']]
            windows = signature(data)
            if windows != signature(reports['linux'][workload]) or (workload in original and windows!=signature(original[workload])):
                raise ValueError(f'Ordered predictions differ for {workload}')
            if workload in original and not close_local_accuracy(data['trials'][0]['accuracy'],
                                                                 original[workload]['trials'][0]['accuracy']):
                raise ValueError(f'The candidate differs beyond the local comparison margin for {workload}')
        worst = {platform:max(v['worst_cold_s'] for v in report.values()) for platform,report in reports.items()}
        if max(worst.values()) >= goal()['cpu_limit_s']:
            raise ValueError('The compact candidate failed the course CPU runtime limit')
        files = ('model.py','preprocess.py','model.pt')
        hashes = {name:digest(candidate/name) for name in files}
        path = ROOT/'output/v5/compact.zip'
        temp = path.with_suffix('.tmp')
        with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_STORED) as bundle:
            for name in files:
                bundle.write(candidate/name,name)
        temp.replace(path)
        state.update(status='locally_accepted',worst_cold_s=worst,sha256=hashes,
                     zip=path.relative_to(ROOT).as_posix(),ended_at=now())
    except Exception as error:
        state.update(status='failed',error=str(error),ended_at=now())
        raise
    finally:
        write_json(status_path,state)


if __name__=='__main__':
    main()
