"""Finish the locally selected candidate, one locked audit and a bounded course submission."""
import argparse,csv,hashlib,json,os,re,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--official',action='store_true');a=p.parse_args()
    os.chdir(ROOT);os.environ['PYTHONUTF8']='1'
    cpu=str(ROOT/'.venv-eval/Scripts/python.exe')
    status=ROOT/'results/v4_completion.json'
    state=json.loads(status.read_text()) if status.exists() else {'completed':[]}
    def save():status.write_text(json.dumps(state,indent=2),encoding='utf-8')
    def run(name,python,*args):
        path=ROOT/'results'/f'v4_finish_{name}.log'
        if name not in state['completed']:
            state.update(stage=name,status='running');save()
            with path.open('w',encoding='utf-8') as log:subprocess.run([python,*map(str,args)],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
            state['completed'].append(name);save()
        return path.read_text(encoding='utf-8')
    def evaluate(name,folder,csv_path):
        text=run(name,cpu,'Final Proj B/eval_project_b.py','--model',folder+'/model.py','--preprocess',folder+'/preprocess.py','--weights',folder+'/model.pt','--csv',csv_path)
        return {k:float(re.search(r'^'+k+r': ([0-9.]+)',text,re.M)[1]) for k in ('accuracy','total_infer_s')}
    try:
        queue=json.loads((ROOT/'results/v4_status.json').read_text())
        if queue['status']!='local_candidates_ready':raise RuntimeError('Training queue is not complete')
        fp='submission/v4_candidate';q='submission/v4_candidate_int8'
        run('int8_export',sys.executable,'pipeline/export_dynamic_int8.py',fp,q)
        fs=evaluate('fp32_dev',fp,'data/v4/dev.csv');qs=evaluate('int8_dev',q,'data/v4/dev.csv')
        selected=q if qs['accuracy']>=fs['accuracy']-.001 and qs['total_infer_s']<fs['total_infer_s']*.95 else fp
        state['selection']={'folder':selected,'fp32':fs,'int8':qs};save()
        run('cpu_acceptance',cpu,'pipeline/cpu_acceptance_v4.py',selected,'results/v4_candidate_cpu_acceptance.json')
        run('linux_acceptance','wsl','-d','Ubuntu','--cd','/mnt/c/Users/Sumana/Desktop/HeadlineHunters','--','/mnt/c/Users/Sumana/Desktop/HeadlineHunters/.venv-linux/bin/python','Final Proj B/eval_project_b.py','--model',selected+'/model.py','--preprocess',selected+'/preprocess.py','--weights',selected+'/model.pt','--csv','data/v4/dev.csv')
        # Lock the checkpoint before looking at the audit labels/results.
        with open(selected+'/model.pt','rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if 'audit_checkpoint' in state and state['audit_checkpoint']!=digest:raise RuntimeError('Cannot reuse opened audit to select another checkpoint')
        state['audit_checkpoint']=digest;save()
        state['audit']=evaluate('audit',selected,'data/v4/audit.csv');save()
        # Official submissions require explicit launch flag and are capped across this run.
        if a.official and 'official_submit' not in state['completed']:
            attempts=[]
            for path in (ROOT/'results').glob('submission_*.json'):
                r=json.loads(path.read_text());directory=r.get('directory','').replace('\\','/')
                if directory.startswith(('submission/lookup_v4','submission/v4_candidate')):attempts.append(r)
            if len(attempts)>=3:raise RuntimeError('Three-submission v4 limit reached')
            # A saved record for this exact folder means do not resubmit after a lost response.
            existing=[r for r in attempts if r.get('directory','').replace('\\','/')==selected]
            if not existing:run('official_submit',sys.executable,'pipeline/submit.py',selected)
            else:state['completed'].append('official_submit');save()
        if a.official:
            deadline=time.monotonic()+1800
            while time.monotonic()<deadline:
                subprocess.run([sys.executable,'pipeline/check_status.py'],check=True,timeout=180,stdout=subprocess.DEVNULL)
                payload=json.loads((ROOT/'results/latest_submission_status.json').read_text())
                records=[]
                for path in (ROOT/'results').glob('submission_*.json'):
                    record=json.loads(path.read_text())
                    if record.get('directory','').replace('\\','/')==selected:records.append(record)
                timestamps={r.get('queued_timestamp') for r in records if r.get('queued_timestamp')}
                result=None
                for line in payload['lines']:
                    if line.startswith('data: '):
                        data=json.loads(line[6:]);result=next((r for r in data[1]['data'] if r[1] in timestamps),None)
                        failures=[r for r in data[3]['data'] if r[1] in timestamps]
                        if failures:raise RuntimeError('Official evaluation failed: '+str(failures))
                if result:
                    state['official_result']=result;save();break
                time.sleep(30)
            else:raise TimeoutError('Official evaluation still pending; query status without resubmitting')
            run('retain_best',sys.executable,'pipeline/finalize.py')
        run('dataset_package',sys.executable,'pipeline/package_v4_dataset.py')
        best=json.loads((ROOT/'results/best_submission.json').read_text())
        readme=ROOT/'README.md'
        text=readme.read_text(encoding='utf-8')
        text=re.sub(r'目前已确认的最佳课程榜单准确率为 \*\*[^*]+\*\*',f'目前已确认的最佳课程榜单准确率为 **{best["accuracy"]:.4%}**',text,count=1)
        text=re.sub(r'该次 8,000 条输入的官方推理总耗时约 \*\*[^*]+\*\*',f'该次 8,000 条输入的官方推理总耗时约 **{best["total_infer_s"]:.2f} 秒**',text,count=1)
        text+=f'\n\n最终 v4 队列验证：保留的官方最佳准确率 **{best["accuracy"]:.4%}**，8,000 条推理 **{best["total_infer_s"]:.2f} 秒**。最终训练候选的新增审计集准确率 **{state["audit"]["accuracy"]:.2%}**，属于不同于官方的数据分布；详细来源及验收记录见 `results/v4_completion.json`。\n'
        readme.write_text(text,encoding='utf-8')
        run('report',sys.executable,'pipeline/build_report.py')
        if a.official:subprocess.run([sys.executable,'pipeline/finalize.py'],check=True,timeout=1200)
        state.update(status='verified',stage='local checks and authorized evaluation completed');save()
    except Exception as e:
        state.update(status='needs_attention',error=repr(e));save();raise

if __name__=='__main__':main()
