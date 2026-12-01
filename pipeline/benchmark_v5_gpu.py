"""Benchmark matched RTX 4090 update batches after the running GPU queue finishes."""
import argparse
import json
import statistics
import subprocess

from run_v5 import DATA, RESULTS, launch_model, now, python, write_json
from v5_policy import local_quality_pass

WEIGHTS = {'bert':('v4_bert_student',.00002),'deberta':('v4_deberta_5e-6',.00001)}
PROFILES = {
    'baseline':(16,4,()),
    'micro32':(32,2,()),
    'trim32':(32,2,('--cpu-trim',)),
    'trim32_pad8':(32,2,('--cpu-trim','--pad-to-multiple',8)),
    'trim32_fused':(32,2,('--cpu-trim','--fused-adamw')),
    'trim64':(64,1,('--cpu-trim',)),
    'trim64_fused':(64,1,('--cpu-trim','--fused-adamw')),
    'trim64_pad8_fused':(64,1,('--cpu-trim','--pad-to-multiple',8,'--fused-adamw')),
}


def options(profile):
    micro,accumulate,flags = PROFILES[profile]
    return ('--batch-size',micro,'--grad-accum',accumulate,*flags)


def measure(architecture, profile, repetition):
    name = f'v5_gpu_bench_{architecture}_{profile}_r{repetition}'
    path = RESULTS/name/'benchmark.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    initial,lr = WEIGHTS[architecture]
    python('train_distilbert.py','--device','cuda','--explicit-splits','--balanced','--strict-balance',
           '--bf16','--initialize',RESULTS/initial/'best.pt','--name',name,'--lr',lr,'--max-length',64,
           '--max-train',100000,'--epochs',1,'--benchmark-updates',100,*options(profile),
           DATA/'train.csv',DATA/'dev.csv')
    return json.loads(path.read_text(encoding='utf-8'))


def benchmark(architectures, *, quality=True):
    path = RESULTS/'v5_gpu_benchmark.json'
    result = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    for architecture in architectures:
        data = result.setdefault(architecture,{'started_at':now(),'profiles':{}})
        if data.get('status')=='complete':
            continue
        profiles = data['profiles']
        data['status']='running'
        write_json(path,result)
        for profile in PROFILES:
            if profile in profiles:
                continue
            if profile=='trim64' and profiles.get('trim32',{}).get('runs',[{}])[0].get(
                'peak_device_estimate_bytes',22*1024**3) > 20*1024**3:
                profiles[profile] = {'status':'skipped','reason':'32-micro peak left insufficient reserve'}
                continue
            if profile.startswith('trim64_') and profiles.get('trim64',{}).get('status')!='complete':
                profiles[profile] = {'status':'skipped','reason':'The 64-title micro-batch did not pass the memory gate'}
                continue
            try:
                profiles[profile] = {'status':'complete','runs':[measure(architecture,profile,1)]}
            except subprocess.CalledProcessError as error:
                if profile=='baseline':
                    raise
                profiles[profile] = {'status':'failed','error':str(error)}
            write_json(path,result)
        winner = max((p for p in profiles if profiles[p]['status']=='complete'),
                     key=lambda p: profiles[p]['runs'][0]['samples_per_s'])
        trial_profiles = (['baseline',winner] if winner!='baseline' else ['baseline'])
        for profile in trial_profiles:
            profiles[profile]['runs'] = [measure(architecture,profile,i) for i in (1,2,3)]
        baseline = statistics.median(r['samples_per_s'] for r in profiles['baseline']['runs'])
        fastest = statistics.median(r['samples_per_s'] for r in profiles[winner]['runs'])
        data['promotion'] = {'profile':'baseline','speedup':fastest/baseline-1,
                             'fastest_profile':winner,'min_samples_per_s':baseline,
                             'peak_device_limit_gib':22}
        if quality and architecture=='bert' and winner!='baseline' and fastest>=baseline*1.05:
            initial,lr = WEIGHTS[architecture]
            variants = {}
            for profile in ('baseline',winner):
                name=f'v5_gpu_quality_{profile}'
                variants[profile] = launch_model({'id':name,'initialize':initial},lr,100000,1,
                                                 trainer_options=options(profile))
            delta = variants[winner]['dev_accuracy']-variants['baseline']['dev_accuracy']
            recall = {profile:variants[profile]['epochs'][-1]['dev_recall'] for profile in ('baseline',winner)}
            recall_delta = {label:recall[winner][label]-reference for label,reference in recall['baseline'].items()}
            data['quality'] = {'dev_accuracy_delta':delta,'dev_recall_delta':recall_delta,'models':variants}
            if local_quality_pass(delta,recall_delta.values()):
                data['promotion']['profile']=winner
        data.update(status='complete',ended_at=now())
        write_json(path,result)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--architectures',nargs='+',choices=tuple(WEIGHTS),default=list(WEIGHTS))
    configuration = parser.parse_args()
    benchmark(configuration.architectures)
