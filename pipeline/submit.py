"""Upload an explicitly selected, locally verified model to the course leaderboard."""
import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path
import requests

HOST='https://cis5190-fall26-newsheadlineclassifier.hf.space'
ROOT=Path(__file__).resolve().parents[1]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--group',default='151595');p.add_argument('--alias',default='HeadlineHunters');a=p.parse_args()
    folder=Path(a.directory);files=[folder/f for f in ('model.pt','model.py','preprocess.py')]
    record={'group':a.group,'alias':a.alias,'directory':str(folder),'sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},'events':[]}
    fingerprint=hashlib.sha256(json.dumps(record['sha256'],sort_keys=True).encode()).hexdigest()[:16]
    archive=ROOT/'submission/submitted_versions'/fingerprint;archive.mkdir(parents=True,exist_ok=True)
    for f in files:shutil.copy2(f,archive/f.name)
    record['archive_directory']=str(archive.relative_to(ROOT))
    files=[archive/f.name for f in files]
    destination=ROOT/'results'/('submission_'+str(int(time.time()))+'.json')
    uploaded=[]
    for f in files:
        with f.open('rb') as stream:
            response=requests.post(HOST+'/gradio_api/upload',files={'files':(f.name,stream,'application/octet-stream')},timeout=90)
        response.raise_for_status();path=response.json()[0]
        uploaded.append({'path':path,'orig_name':f.name,'meta':{'_type':'gradio.FileData'}})
        print('UPLOADED',f.name,flush=True)
    response=requests.post(HOST+'/gradio_api/call/handle_student_submit',json={'data':[a.group,a.alias,*uploaded]},timeout=60)
    response.raise_for_status();event=response.json()['event_id'];record['event_id']=event
    destination.write_text(json.dumps(record,indent=2))
    try:
        with requests.get(HOST+'/gradio_api/call/handle_student_submit/'+event,stream=True,timeout=(30,90)) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if line:
                    print(line,flush=True);record['events'].append(line)
                    stamp=re.search(r'at (\d{8}T\d{6}Z)',line)
                    if stamp:record['queued_timestamp']=stamp.group(1)
                    destination.write_text(json.dumps(record,indent=2))
                    if record.get('queued_timestamp'):break
    except requests.RequestException as error:
        record['stream_error']=str(error)
        destination.write_text(json.dumps(record,indent=2))
        print('Status stream interrupted; request remains queued. Query check_status.py; do not resubmit.',flush=True)
    print('RECORD',destination,flush=True)
