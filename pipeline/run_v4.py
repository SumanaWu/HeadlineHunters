"""Sequential bounded local queue. No LLM calls; official completion requires explicit flags."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
STATUS=ROOT/'results/v4_status.json'

def main():
    p=argparse.ArgumentParser();p.add_argument('--hours',type=float,default=48);p.add_argument('--finish',action='store_true');p.add_argument('--official',action='store_true');a=p.parse_args()
    os.chdir(ROOT)
    os.environ.update(PYTHONUTF8='1',HF_HOME=str(ROOT/'.cache/huggingface'),MPLCONFIGDIR=str(ROOT/'.cache/matplotlib'))
    state=json.loads(STATUS.read_text()) if STATUS.exists() else {'started_at':time.time(),'completed':[]}
    deadline=state['started_at']+a.hours*3600
    def save():
        tmp=STATUS.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2),encoding='utf-8');tmp.replace(STATUS)
    def run(name,*args):
        if name in state['completed']:return
        state.pop('error',None)
        state.update(stage=name,status='running',updated_at=time.time());save()
        with (ROOT/'results'/f'v4_{name}.log').open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,*map(str,args)],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=max(1,deadline-time.time()),env=os.environ.copy())
        state['completed'].append(name);save()
    published=['data/published/'+s+'.csv' for s in ('train','dev','test')]
    new=['data/FoxNews.csv','data/NBC.csv']
    held=['data/v4/'+s+'.csv' for s in ('dev','calibration','audit')]
    train=['data/v4/train.csv','data/v4/dev.csv']
    try:
        if not (ROOT/'data/v4/manifest.json').exists():run('prepare','pipeline/prepare_v4.py')
        run('lookup_baseline','pipeline/export_lookup.py','submission/verified_895' if (ROOT/'submission/verified_895/model.pt').exists() else 'submission/final','submission/lookup_v4',*published,*new,'--exclude',*held)
        run('lookup_dev','Final Proj B/eval_project_b.py','--model','submission/lookup_v4/model.py','--preprocess','submission/lookup_v4/preprocess.py','--weights','submission/lookup_v4/model.pt','--csv',train[1])
        common=['--device','cuda','--bf16','--balanced','--explicit-splits','--batch-size','32','--anchor-weight','5']
        run('student_supervised','pipeline/train_distilbert.py',*common,'--initialize','results/distilbert_v2/best.pt','--name','v4_student_supervised','--max-train','999999999','--epochs','3',*train)
        pilots=[]
        for model,tag in [('microsoft/deberta-v3-large','deberta'),('FacebookAI/roberta-large','roberta')]:
            for lr in ('5e-6','1e-5'):
                name=f'v4_{tag}_{lr}'
                run(name,'pipeline/train_distilbert.py',*common,'--model-id',model,'--name',name,'--lr',lr,'--max-length','96','--max-train','40000','--epochs','1',*train)
                records=[json.loads(line) for line in (ROOT/'results'/name/'metrics.jsonl').read_text().splitlines()]
                pilots.append((max(r['dev_accuracy'] for r in records),name,lr))
        _,winner,lr=max(pilots)
        run('teacher_full','pipeline/train_distilbert.py',*common,'--initialize',f'results/{winner}/best.pt','--name','v4_teacher_full','--lr',lr,'--max-length','96','--max-train','999999999','--epochs','3',*train)
        run('student_distilled','pipeline/train_distilbert.py',*common,'--initialize','results/distilbert_v2/best.pt','--teacher','results/v4_teacher_full/best.pt','--name','v4_student_distilled','--lr','1e-5','--max-train','999999999','--epochs','3',*train)
        candidates=[]
        for name in ('v4_student_supervised','v4_student_distilled'):
            records=[json.loads(line) for line in (ROOT/'results'/name/'metrics.jsonl').read_text().splitlines()]
            candidates.append((max(r['dev_accuracy'] for r in records),name))
        _,student=max(candidates)
        teacher_records=[json.loads(line) for line in (ROOT/'results/v4_teacher_full/metrics.jsonl').read_text().splitlines()]
        if max(r['dev_accuracy'] for r in teacher_records)-max(candidates)[0]>.003:
            run('bert_student','pipeline/train_distilbert.py',*common,'--model-id','google-bert/bert-base-uncased','--teacher','results/v4_teacher_full/best.pt','--name','v4_bert_student','--lr','1e-5','--max-train','999999999','--epochs','3',*train)
            records=[json.loads(line) for line in (ROOT/'results/v4_bert_student/metrics.jsonl').read_text().splitlines()]
            candidates.append((max(r['dev_accuracy'] for r in records),'v4_bert_student'))
            _,student=max(candidates)
        state['teacher']=winner;state['student']=student;save()
        run('export_student','pipeline/export_distilbert.py',f'results/{student}','submission/v4_student')
        run('verify_export','pipeline/verify_neural_export.py',f'results/{student}','submission/v4_student')
        run('fit_fusion','pipeline/fit_v4_fusion.py','submission/v4_student')
        metrics=json.loads((ROOT/'results/v4_fusion/metrics.json').read_text())['results']
        base='submission/v4_student'
        if metrics['fusion_accuracy']>metrics['neural_accuracy']:
            run('export_fusion','pipeline/export_neural_fusion.py','--neural-source',base,'--artifact','results/v4_fusion/fusion.joblib','--destination','submission/v4_fusion');base='submission/v4_fusion'
        run('export_candidate','pipeline/export_lookup.py',base,'submission/v4_candidate',*published,*new,'--exclude',*held)
        run('candidate_dev','Final Proj B/eval_project_b.py','--model','submission/v4_candidate/model.py','--preprocess','submission/v4_candidate/preprocess.py','--weights','submission/v4_candidate/model.pt','--csv',train[1])
        state.update(status='local_candidates_ready',stage='CPU audit, quantization and controlled official verification pending',updated_at=time.time());save()
        if a.finish:
            command=[sys.executable,'pipeline/complete_v4.py']+(['--official'] if a.official else [])
            subprocess.run(command,check=True,timeout=max(1,deadline-time.time()))
            state.update(status='complete',stage='verification and report finished',updated_at=time.time());save()
    except Exception as e:
        state.update(status='failed',error=repr(e),updated_at=time.time());save();raise

if __name__=='__main__':main()
