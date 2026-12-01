"""Fetch the official outcome of a confirmed v5 submission, keyed by timestamp."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from run_v5 import RESULTS, ROOT, STATUS, now, write_json
from v5_policy import officially_met, target


def track(record, wait_minutes):
    submission = json.loads(record.read_text(encoding='utf-8'))
    stamp = submission['queued_timestamp']
    official_file = RESULTS/'v5_official.json'
    history = json.loads(official_file.read_text(encoding='utf-8')) if official_file.exists() else {}
    result = {'timestamp':stamp,'candidate':submission['directory'],'submission_record':record.name,
              'sha256':submission['sha256'],'status':'queued'}
    end = time.monotonic()+60*wait_minutes
    while True:
        subprocess.run([sys.executable, str(ROOT/'pipeline/check_status.py')], cwd=ROOT,
                       stdout=subprocess.DEVNULL, check=True)
        payload = json.loads((RESULTS/'latest_submission_status.json').read_text(encoding='utf-8'))
        if not payload['cached']:
            record_line = next(line for line in payload['lines'] if line.startswith('data: '))
            _, successful, _, failed, *_ = json.loads(record_line[6:])
            for name, tab in (('complete',successful),('failed',failed)):
                row = next((row for row in tab['data'] if row[1] == stamp and row[0] == submission['alias']), None)
                if row:
                    result.update({key:value for key,value in zip(tab['headers'], row) if key != 'Timestamp'})
                    result['status'] = name
                    if name == 'complete':
                        result['target_met'] = officially_met(row[3])
                        result['target_accuracy_minimum'] = float(target())
        result['checked_at'] = now()
        history[stamp] = result
        write_json(official_file, history)
        progress = json.loads(STATUS.read_text(encoding='utf-8'))
        prior = progress['official'].get('v5_result')
        if result['status'] == 'complete' and (prior is None or
            (result['Accuracy'], -result['Total infer (s)']) >
            (prior['Accuracy'], -prior['Total infer (s)'])):
            progress['official']['v5_result'] = result
        progress['stages']['leaderboard'] = {**result, 'history':official_file.name}
        write_json(STATUS, {**progress,'updated_at':now()})
        print(json.dumps(result), flush=True)
        if result['status'] != 'queued' or time.monotonic() >= end:
            return
        time.sleep(min(45, max(0, end-time.monotonic())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('record', type=Path)
    parser.add_argument('--wait-minutes', type=float, default=10)
    args = parser.parse_args()
    track(args.record, args.wait_minutes)
