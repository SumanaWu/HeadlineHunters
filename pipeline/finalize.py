"""Keep the highest verified course score and build reproducible delivery archives."""
import hashlib,json,re,shutil,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def status_payload():
 data=json.loads((ROOT/'results/latest_submission_status.json').read_text())
 for line in data['lines']:
  if line.startswith('data: '):
   value=json.loads(line[6:])
   if isinstance(value,list) and len(value)>=4:return value
 raise ValueError('No completed submission-status payload')

def finalize():
 rows=status_payload()[1]['data'];records={}
 for path in (ROOT/'results').glob('submission_*.json'):
  try:r=json.loads(path.read_text())
  except json.JSONDecodeError:continue
  if 'directory' not in r:continue
  timestamp=r.get('queued_timestamp')
  if not timestamp:
   found=re.search(r'at (\d{8}T\d{6}Z)','\n'.join(r.get('events',[])))
   if found:timestamp=found.group(1)
  if timestamp:records[timestamp]=r
 candidates=[row for row in rows if row[1] in records]
 assert candidates,'No verified leaderboard result matches a local submission record'
 best=max(candidates,key=lambda r:r[3]);record=records[best[1]];source=ROOT/record.get('archive_directory',record['directory'])
 destination=ROOT/'submission/final';destination.mkdir(exist_ok=True)
 for name in ('model.py','preprocess.py','model.pt'):
  assert hashlib.sha256((source/name).read_bytes()).hexdigest()==record['sha256'][name]
  target=destination/name
  if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest()!=record['sha256'][name]:
   shutil.copy2(source/name,target)
 summary={'accuracy':best[3],'timestamp':best[1],'dataset':best[2],'avg_infer_ms':best[4],
  'total_infer_s':best[5],'source':record['directory'],'sha256':record['sha256'],
  'dataset_url':'https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026',
  'independent_test_applies_to':'submission/neural_fusion before all-data refits'}
 if (ROOT/'data/v4/manifest.json').exists() and any(tag in record['directory'].replace('\\','/') for tag in ('lookup_v4','v4_candidate')):
  summary['v4_data_manifest']='data/v4/manifest.json'
  summary['v4_data_manifest_sha256']=hashlib.sha256((ROOT/'data/v4/manifest.json').read_bytes()).hexdigest()
  summary['v4_dataset_publication']='Prepared locally under output/dataset_v4; not yet published. dataset_url above identifies the historical v3 corpus.'
 (ROOT/'results/best_submission.json').write_text(json.dumps(summary,indent=2))
 (destination/'provenance.json').write_text(json.dumps(summary,indent=2))
 output=ROOT/'output';output.mkdir(exist_ok=True)
 with zipfile.ZipFile(output/'Leaderboard_Submission.zip','w',compression=zipfile.ZIP_STORED) as z:
  for name in ('model.py','preprocess.py','model.pt'):z.write(destination/name,name)
 paths=[ROOT/'Plan.md',ROOT/'README.md',ROOT/'requirements.lock.txt',ROOT/'requirements.txt',ROOT/'.gitignore',ROOT/'.gitattributes']
 for folder in ('pipeline','tests','Final Proj B','data/v2','data/v3','data/v4','results','output/figures','output/report','output/video'):
  for path in (ROOT/folder).rglob('*'):
   if not path.is_file() or '__pycache__' in path.parts:continue
   if path.suffix in ('.py','.md','.txt','.json','.jsonl','.csv','.npz','.pdf','.png') or path.name=='template':paths.append(path)
 for name in ('model.py','preprocess.py','provenance.json'):paths.append(destination/name)
 with zipfile.ZipFile(output/'Project_B_Code_and_Experiments.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for path in sorted(set(paths)):z.write(path,str(path.relative_to(ROOT)))
 print(json.dumps(summary,indent=2),flush=True)
 return summary
if __name__=='__main__':finalize()
