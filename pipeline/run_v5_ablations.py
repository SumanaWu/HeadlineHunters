"""Run the remaining matched v5 local weighting ablations."""
import json
import subprocess

from benchmark_v5_gpu import benchmark
from fit_v5_difficulty import profile
from run_v5 import RESULTS, ROOT, launch_model, now, write_json


def main():
    path = RESULTS/'v5_remaining_ablations.json'
    status = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    # Weighted runs retain their original 16-title normalization. The benchmark
    # selects a configuration only for future uniformly weighted jobs.
    weights = profile()
    for name, options in (
        ('v5_half_epoch_matched',()),
        ('v5_half_epoch_short15',('--short-weight','1.5')),
        ('v5_half_epoch_oof15',('--difficulty-profile',str(weights))),
    ):
        if status.get(name,{}).get('status')=='complete':
            continue
        status[name] = {'status':'running','started_at':now()}
        write_json(path,status)
        try:
            result = launch_model({'id':name,'initialize':'v4_bert_student'},.00002,100000,1,
                                  trainer_options=('--half-epoch-eval',*options))
        except Exception as error:
            status[name].update(status='failed',error=str(error),ended_at=now())
            write_json(path,status)
            raise
        status[name].update(status='complete',result=result,ended_at=now())
        write_json(path,status)
    benchmark(('bert','deberta'))
    cpu = subprocess.run([str(ROOT/'.venv-eval/Scripts/python.exe'),'-u',
                          str(ROOT/'pipeline/profile_v5_cpu_threads.py')],cwd=ROOT)
    if cpu.returncode:
        raise RuntimeError('Local CPU thread profile failed; training benchmarks were preserved')


if __name__=='__main__':
    main()
