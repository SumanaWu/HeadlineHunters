"""Bounded public-archive source pilot for C. The sampled titles stay evaluation-only."""
import csv
import json
import time
from urllib.parse import urlsplit

import requests

from common import headline, label
from prepare_v5 import read
from run_v5 import DATA, RESULTS, ROOT, now, write_json

ARCHIVE = 'https://index.commoncrawl.org'
# This pilot includes two archive periods and explicit public section prefixes.
PREFIXES = ('www.nbcnews.com/news/us-news/', 'www.nbcnews.com/politics/',
            'www.foxnews.com/us/')
MAX_PER_QUERY = 600


def main():
    session = requests.Session()
    session.headers['User-Agent'] = 'HeadlineHunters/2.1 (UPenn CIS 5190 public news URL study)'
    releases = session.get(f'{ARCHIVE}/collinfo.json',timeout=20)
    releases.raise_for_status()
    catalog = releases.json()
    periods = [next((row for row in catalog if row['id'].startswith(f'CC-MAIN-{year}-')),None)
               for year in (2022,2024)]
    found = {}
    queries = []
    for row in (period for period in periods if period):
        for prefix in PREFIXES:
            time.sleep(4)
            parameters = {'url':prefix,'matchType':'prefix','output':'json','filter':'status:200',
                          'pageSize':1,'limit':MAX_PER_QUERY}
            note = {'archive':row['id'],'prefix':prefix}
            try:
                with session.get(f'{ARCHIVE}/{row["id"]}-index',params=parameters,stream=True,timeout=(15,30)) as response:
                    note['http']=response.status_code
                    if response.status_code in (429,503):
                        queries.append(note)
                        write_report(found,queries)
                        return
                    if response.status_code==200:
                        total = 0
                        for line in response.iter_lines():
                            if not line:
                                continue
                            total += 1
                            item = json.loads(line)
                            url = item.get('url','')
                            outlet,key = label(url),headline(url)
                            if outlet and len(key.split('-'))>=5 and len(urlsplit(url).path.strip('/').split('/'))>=2:
                                found.setdefault((outlet,key),{'url':url,'text':key,'label':outlet,
                                                             'archive':row['id'],'capture_time':item.get('timestamp','')})
                            if total>=MAX_PER_QUERY:
                                break
                        note['records_read']=total
            except (requests.RequestException,ValueError) as error:
                note['error']=str(error)
            queries.append(note)
    write_report(found,queries)


def write_report(found,queries):
    directory = ROOT/'data/v5/probe_c'
    directory.mkdir(parents=True,exist_ok=True)
    file = directory/'public_archive_urls.csv'
    with file.open('w',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=('url','text','label','archive','capture_time'))
        writer.writeheader()
        writer.writerows(found.values())
    keys = {row['text'] for row in found.values()}
    known = {row['text']:row['label'] for row in read(DATA.with_name('b')/'index.csv') if row['text'] in keys}
    report = {'checked_at':now(),'scope':'Bounded public URL discovery pilot. No probe titles were added to the index.',
              'queries':queries,'publishers':{}}
    for outlet in ('NBC','FoxNews'):
        sample = [key for source,key in found if source==outlet]
        report['publishers'][outlet] = {'sampled':len(sample),
            'known_exact':sum(known.get(key)==outlet for key in sample),
            'novel_exact':sum(key not in known for key in sample)}
    write_json(RESULTS/'v5_probe_c.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
