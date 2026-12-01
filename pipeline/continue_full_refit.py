"""Run the authorized all-data final fit, verify, submit once, and retain the best score."""
import hashlib,json,subprocess,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];STATUS=ROOT/'results/full_refit_pipeline_status.json'

def stage(name,**extra):
 STATUS.write_text(json.dumps({'stage':name,'updated_at':datetime.now(timezone.utc).isoformat(),**extra},indent=2))
 print(name,extra,flush=True)

def run(arguments,log):
 with (ROOT/'results'/log).open('w') as f:
  subprocess.run([sys.executable,*arguments],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)

def payload():
 for line in json.loads((ROOT/'results/latest_submission_status.json').read_text())['lines']:
  if line.startswith('data: '):
   data=json.loads(line[6:])
   if isinstance(data,list) and len(data)>=4:return data
 raise ValueError('No completed status response')

try:
 stage('all-public-data neural fit',rows=221667,epochs=1,initialization='selected epoch-2 checkpoint',log='results/distilbert_full.log',note='No independent internal holdout remains for this refitted version')
 run(['pipeline/train_distilbert.py','--name','distilbert_full','--full-refit','--initialize','results/distilbert_v2/best.pt','--max-train','999999999','--epochs','1','Final Proj B/url_train.csv','data/v3/FoxNews.csv','data/v3/NBC.csv','data/v3/NBC_targeted.csv'],'distilbert_full.log')
 stage('exporting all-data candidate')
 run(['pipeline/export_distilbert.py','results/distilbert_full','submission/distilbert_full'],'export_distilbert_full.log')
 run(['pipeline/export_neural_fusion.py','--artifact','results/full_refit/fusion.joblib','--neural-source','submission/distilbert_full','--destination','submission/full_refit_both'],'export_full_refit_both.log')
 stage('checking all tensor states and reference prediction parity')
 run(['pipeline/verify_fusion.py','submission/full_refit_both','results/full_refit/fusion.joblib'],'full_refit_both_verification.log')
 stage('CPU runtime verification',note='Benchmark inputs are training-seen; benchmark accuracy is not a generalization result')
 run(['pipeline/benchmark.py','submission/full_refit_both','results/full_refit_both_benchmark.json'],'full_refit_both_benchmark.log')
 benchmark=json.loads((ROOT/'results/full_refit_both_benchmark.json').read_text())
 assert max(r['cold_process_s'] for r in benchmark)<360,'CPU runtime safety margin failed; candidate not submitted'
 stage('submitting the verified all-data candidate once')
 folder=ROOT/'submission/full_refit_both'
 hashes={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ('model.py','preprocess.py','model.pt')}
 prior=[json.loads(p.read_text()) for p in (ROOT/'results').glob('submission_*.json')]
 prior=[r for r in prior if r.get('directory')=='submission/full_refit_both' and r.get('sha256')==hashes]
 if not prior:run(['pipeline/submit.py','submission/full_refit_both'],'submission_full_refit_both.log')
 records=[]
 for path in (ROOT/'results').glob('submission_*.json'):
  r=json.loads(path.read_text())
  if r.get('directory')=='submission/full_refit_both':records.append((path.stat().st_mtime,r))
 assert records,'No queued submission record found'
 record=max(records,key=lambda t:t[0])[1];timestamp=record.get('queued_timestamp')
 assert timestamp,'No queued timestamp returned; inspect the submission log, do not blindly resubmit'
 stage('waiting for course evaluation',queued_timestamp=timestamp)
 success=False
 for attempt in range(40):
  run(['pipeline/check_status.py'],'latest_submission_status.log');data=payload()
  matching=[r for r in data[1]['data'] if r[1]==timestamp]
  if matching:success=True;break
  assert not any(timestamp in list(map(str,r)) for r in data[3]['data']),'Course evaluator reported a failure'
  time.sleep(30)
 assert success,'Evaluation is still queued; no duplicate submission was created'
 stage('retaining highest verified leaderboard score',candidate_accuracy=matching[0][3])
 run(['pipeline/finalize.py'],'finalize.log')
 run(['pipeline/plot_results.py'],'plot_results.log')
 run(['pipeline/build_report.py'],'report_build.log')
 from pypdf import PdfReader
 assert len(PdfReader(ROOT/'output/report/Project_B_Report_DRAFT.pdf').pages)==5,'Report no longer has five pages'
 run(['pipeline/finalize.py'],'finalize.log')
 stage('complete',best=json.loads((ROOT/'results/best_submission.json').read_text()),remaining_human_items=['real member details/contributions','official report template check','record video with all team members','final Gradescope submission'])
except Exception as error:
 stage('needs attention',error=str(error),traceback=traceback.format_exc(),note='Existing verified best model remains available; this script does not retry submission blindly')
 raise
