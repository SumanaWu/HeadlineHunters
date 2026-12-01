import argparse,csv,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('submission');p.add_argument('output');args=p.parse_args()
folder=Path(args.submission);rows=list(csv.reader(open(ROOT/'results/expanded_v2/dev.csv')));results=[]
for n in (8000,16000):
 path=ROOT/'results'/f'benchmark_{n}.csv'
 with path.open('w',newline='') as f:csv.writer(f).writerows(rows[:n+1])
 cmd=[sys.executable,str(ROOT/'Final Proj B/eval_project_b.py'),'--model',str(folder/'model.py'),'--preprocess',str(folder/'preprocess.py'),'--weights',str(folder/'model.pt'),'--csv',str(path)]
 start=time.monotonic();r=subprocess.run(cmd,capture_output=True,text=True,check=True,timeout=420)
 record={'scope':'training-seen runtime-only inputs' if 'full_refit' in str(folder) else 'development runtime-only inputs','rows':n,'cold_process_s':time.monotonic()-start,'evaluator_output':r.stdout}
 results.append(record);print(record,flush=True)
Path(args.output).write_text(json.dumps(results,indent=2))
