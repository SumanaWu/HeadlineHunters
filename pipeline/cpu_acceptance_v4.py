"""Cold-process CPU tests of both lookup hits and all-miss workloads."""
import argparse,csv,hashlib,importlib.util,json,os,subprocess,sys,time
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
def run(folder,output):
    os.environ['PYTHONUTF8']='1'
    folder=Path(folder);records=[]
    spec=importlib.util.spec_from_file_location('cpu_acceptance_model',folder/'model.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    model=mod.Model().eval();model.load_state_dict(torch.load(folder/'model.pt',weights_only=True,map_location='cpu'),strict=True)
    assert not torch.cuda.is_available(),'Acceptance must use the CPU-only environment'
    assert model.predict([])==[]
    if hasattr(model,'_titles'):
        for name in ('dev','calibration','audit'):
            with (ROOT/'data/v4'/f'{name}.csv').open(encoding='utf-8') as f:
                assert all(r['text'].replace('-',' ') not in model._titles for r in csv.DictReader(f)),name
    texts=['','unseen arbitrary news title','unseen arbitrary news title']
    assert model.predict(texts)==sum([model.predict([t]) for t in texts],[])
    del model
    for split,scope in [('train','training-seen hits, runtime only'),('dev','held-out misses')]:
        with (ROOT/'data/v4'/f'{split}.csv').open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
        rows=sorted(rows,key=lambda r:hashlib.sha256(r['text'].encode()).hexdigest())
        for n in (8000,16000):
            path=ROOT/'results'/f'v4_benchmark_{split}_{n}.csv'
            with path.open('w',newline='',encoding='utf-8') as f:
                w=csv.writer(f);w.writerow(['url']);w.writerows([[rows[i%len(rows)]['url']] for i in range(n)])
            cmd=[sys.executable,str(ROOT/'Final Proj B/eval_project_b.py'),'--model',str(folder/'model.py'),'--preprocess',str(folder/'preprocess.py'),'--weights',str(folder/'model.pt'),'--csv',str(path)]
            start=time.monotonic();result=subprocess.run(cmd,capture_output=True,text=True,check=True,timeout=300)
            record={'scope':scope,'rows':n,'cold_process_s':time.monotonic()-start,'evaluator_output':result.stdout}
            records.append(record);print(record,flush=True)
    Path(output).write_text(json.dumps({'torch':torch.__version__,'strict_restore':True,'heldout_index_exclusion':True,'benchmarks':records},indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('submission');p.add_argument('output');a=p.parse_args();run(a.submission,a.output)
