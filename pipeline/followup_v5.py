"""Run bounded follow-up experiments against frozen v5 splits and weights."""
import argparse
import csv
import json
import os
import shutil

from evaluate_v5 import compare
from run_v5 import DATA, RESULTS, ROOT, SUBMISSION, launch_model, now, write_json

FFN_INT8 = '''
_fp32_predict = Model.predict
def _ffn_int8_predict(self, batch):
    if batch and not getattr(self, '_ffn_int8', False):
        layers = {name for name, module in self.neural.named_modules()
                  if isinstance(module, nn.Linear) and ('.intermediate.' in name or name.endswith('.output.dense') and '.attention.' not in name)}
        self.neural = torch.ao.quantization.quantize_dynamic(self.neural, layers, dtype=torch.qint8)
        self._ffn_int8 = True
    return _fp32_predict(self, batch)
Model.predict = _ffn_int8_predict
'''


def speed():
    original = SUBMISSION/'v5_fusion'
    variants = [('fp32_64_t4', original, False)]
    source = (original/'model.py').read_text(encoding='utf-8')
    if 'tokens[:62]' not in source or 'torch.set_num_threads(4)' not in source:
        raise ValueError('Unexpected exported runtime')
    for name, threads, length, patch in (
        ('fp32_64_t1',1,64,''), ('fp32_64_t2',2,64,''),
        ('fp32_48_t4',4,48,''), ('fp32_32_t4',4,32,''),
        ('ffn_int8_64_t4',4,64,FFN_INT8),
    ):
        folder = SUBMISSION/'v5_profiles'/name
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'model.py').write_text(source.replace('tokens[:62]',f'tokens[:{length-2}]')
                                       .replace('torch.set_num_threads(4)',f'torch.set_num_threads({threads})')+patch,
                                       encoding='utf-8')
        shutil.copyfile(original/'preprocess.py',folder/'preprocess.py')
        if not (folder/'model.pt').exists():
            os.link(original/'model.pt',folder/'model.pt')
        variants.append((name,folder,False))
    report = compare(DATA/'dev.csv', packages=variants, destination=RESULTS/'v5_speed_comparison.json',
                     use_local_threads=False)
    reference = report['models'][variants[0][0]]
    qualified = []
    for name, metrics in report['models'].items():
        if name == variants[0][0]:
            continue
        change = metrics['accuracy']-reference['accuracy']
        speedup = 1-metrics['inference_s']/reference['inference_s']
        stable = all(metrics['confusion'][outlet][outlet] >= reference['confusion'][outlet][outlet]-5
                     for outlet in reference['confusion'])
        if change >= -.001-1e-12 and speedup >= .1 and stable:
            qualified.append({'name':name,'delta':change,'speedup':speedup})
    return {'report':'results/v5_speed_comparison.json','qualified_for_retest':qualified,
            'pending':['repeated held-out runtime confirmation on a new locked cohort',
                       'calibrated confidence cascade and compact index comparison']}


def training(run):
    for seed, anchor, teacher in ((314,1,None),(314,1,'v5_deberta_expanded'),(42,5,None),(42,10,None)):
        name = f'v5_followup_bert_s{seed}_a{anchor}' + ('_distilled' if teacher else '_supervised')
        args = {'id':name,'initialize':'v4_bert_student'}
        run(name, lambda: launch_model(args, .00002, 200000, 3, seed, teacher, anchor))
    return {'pending':['out-of-fold hard-example weighting','short-title weighting','coverage-gated batches B/C']}


def dataset():
    output = ROOT/'output/dataset_v5'
    output.mkdir(exist_ok=True)
    manifest = json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    files = {name:manifest['files'][name] for name in ('train.csv','dev.csv','calibration.csv','audit.csv')}
    from prepare_v5 import digest
    for name, expected in files.items():
        shutil.copyfile(DATA/name, output/name)
        if digest(output/name) != expected:
            raise ValueError(f'Copied dataset file differs from frozen snapshot: {name}')
    write_json(output/'manifest.json', {'files':files,'snapshot_manifest_sha256':digest(DATA/'manifest.json'),
                                      'counts':manifest['counts'],'group_rule':manifest['group_rule']})
    (output/'README.md').write_text('''---
language: en
task_categories:
- text-classification
configs:
- config_name: v5
  data_files:
  - split: train
    path: train.csv
  - split: validation
    path: dev.csv
  - split: test
    path: audit.csv
  - split: calibration
    path: calibration.csv
---
# HeadlineHunters v5

Public Fox News and NBC URL headlines for CIS 5190 Project B. Training uses
normalized URL-tail words. The domain provides the source label. These data
were collected independently of the course's hidden leaderboard evaluation.

The manifest records SHA-256 checksums and the near-duplicate grouping rule.
The three 10,000-row held-out splits were frozen before fitting. The v5
development and calibration samples pair Fox articles with NBC videos, so
scores are specific to that format mixture. Sitemap last-modified dates carry
no guarantee of original publication time. The dataset includes URL-derived
headlines and collection metadata.
''',encoding='utf-8')
    return {'path':'output/dataset_v5','files':files}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('training','speed','dataset'))
    task = parser.parse_args().task
    path = RESULTS/f'v5_followup_{task}.json'
    status = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    def run(name, action):
        if status.get(name, {}).get('status') == 'complete':
            return status[name]['result']
        status[name] = {'status':'running','started_at':now()}
        write_json(path,status)
        try:
            result = action()
        except Exception as error:
            status[name].update(status='failed', error=str(error), ended_at=now())
            write_json(path,status)
            raise
        status[name].update(status='complete', result=result, ended_at=now())
        write_json(path,status)
        return result
    action = {'training':lambda: training(run),'speed':speed,'dataset':dataset}[task]
    run(task,action)


if __name__ == '__main__':
    main()
