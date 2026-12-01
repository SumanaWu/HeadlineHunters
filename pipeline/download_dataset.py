"""Download the published, pinned dataset and verify every CSV checksum."""
import argparse
import hashlib
import json
from pathlib import Path
import requests

REVISION='7ee0fe847f6dd983d550b51ea9a5fe02d4970939'
BASE='https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/resolve/'+REVISION

def download(name,folder,expected=None):
    path=folder/name
    if expected and path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==expected:
        return
    temporary=path.with_suffix(path.suffix+'.tmp')
    with requests.get(BASE+'/'+name,stream=True,timeout=120) as response:
        response.raise_for_status()
        with temporary.open('wb') as output:
            for chunk in response.iter_content(1024*1024):output.write(chunk)
    if expected and hashlib.sha256(temporary.read_bytes()).hexdigest()!=expected:
        raise ValueError('Checksum mismatch: '+name)
    temporary.replace(path)
    print('Downloaded',path,flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--destination',default='data/published');args=parser.parse_args()
    folder=Path(args.destination);folder.mkdir(parents=True,exist_ok=True)
    download('manifest.json',folder)
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    for name,digest in manifest['files'].items():download(name,folder,digest)
    download('quarantined_headlines.json',folder)
    print('Verified',manifest['rows'],'headlines at revision',REVISION)

if __name__=='__main__':main()
