"""Read course status; retain explicitly marked cached results on transient SSE failures."""
import json,time
from pathlib import Path
from datetime import datetime,timezone
import requests
HOST='https://cis5190-fall26-newsheadlineclassifier.hf.space'
DEST=Path('results/latest_submission_status.json')
errors=[]
for attempt in range(3):
 try:
  r=requests.post(HOST+'/gradio_api/call/check_submission_status',json={'data':['151595']},timeout=(15,45));r.raise_for_status()
  event=r.json()['event_id'];lines=[];started=time.monotonic();complete=False
  with requests.get(HOST+'/gradio_api/call/check_submission_status/'+event,stream=True,timeout=(15,30)) as response:
   response.raise_for_status()
   for line in response.iter_lines(decode_unicode=True):
    if time.monotonic()-started>60:raise TimeoutError('Status stream exceeded one minute')
    if not line:continue
    lines.append(line)
    if line.startswith('data: '):
     value=json.loads(line[6:])
     if isinstance(value,list) and len(value)>=4:complete=True;break
  if not complete:raise ValueError('No complete status response')
  result={'checked_at':datetime.now(timezone.utc).isoformat(),'cached':False,'lines':lines}
  DEST.write_text(json.dumps(result,indent=2))
  for line in lines:print(line,flush=True)
  break
 except (requests.RequestException,ValueError,TimeoutError) as error:
  errors.append(str(error));print('Read-only status attempt',attempt+1,'failed:',error,flush=True)
  if attempt<2:time.sleep(3)
else:
 if not DEST.exists():raise RuntimeError('No verified cached status exists: '+str(errors))
 cached=json.loads(DEST.read_text());cached.update(cached=True,last_refresh_failed_at=datetime.now(timezone.utc).isoformat(),refresh_errors=errors)
 DEST.write_text(json.dumps(cached,indent=2))
 print('Retained explicitly marked cached status; no submission was retried.',flush=True)
