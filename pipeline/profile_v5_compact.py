"""Profile a full-key compact title index against the retained v5 dictionary."""
from array import array
import argparse
import json
import shutil
import struct
import sys
import zlib

import torch

from run_v5 import DATA, RESULTS, SUBMISSION, write_json
from cpu_acceptance_v5 import benchmark

COMPACT_RUNTIME = '''
from struct import unpack_from
class CompactTitles:
    def __init__(self, packed):
        self.data=zlib.decompress(packed)
        self.entries=unpack_from('<I',self.data)[0]
        self.labels=4+4*(self.entries+1)
        self.keys=self.labels+self.entries

    def get(self, text, default=None):
        key=text.encode('utf-8')
        low,high=0,self.entries
        while low<high:
            mid=(low+high)//2
            start,end=unpack_from('<II',self.data,4+4*mid)
            value=self.data[self.keys+start:self.keys+end]
            if value<key:
                low=mid+1
            elif value>key:
                high=mid
            else:
                return 'NBC' if self.data[self.labels+mid] else 'FoxNews'
        return default

    def __contains__(self, text):
        return self.get(text) is not None
'''


def pack(titles):
    keys = sorted((title.encode('utf-8'),target) for title,target in titles.items())
    offsets = array('I',[0])
    blob = bytearray()
    labels = bytearray()
    for key,target in keys:
        if target not in ('FoxNews','NBC'):
            raise ValueError(f'Unknown title label: {target}')
        blob.extend(key)
        offsets.append(len(blob))
        labels.append(int(target=='NBC'))
    if offsets.itemsize!=4:
        raise ValueError('Compact index requires 32-bit offsets')
    if sys.byteorder!='little':
        offsets.byteswap()
    return zlib.compress(struct.pack('<I',len(keys))+offsets.tobytes()+labels+blob,level=6)


def export(source,target):
    target.mkdir(exist_ok=True,parents=True)
    state = torch.load(source/'model.pt',weights_only=True,map_location='cpu')
    titles = json.loads(zlib.decompress(state['title_index'].numpy().tobytes()))
    packed = pack(titles)
    code = (source/'model.py').read_text(encoding='utf-8')
    first,tail = code.split('\n',1)
    old_lookup = 'json.loads(zlib.decompress(self.title_index.numpy().tobytes()))'
    if not first.startswith('INDEX_BYTES=') or code.count(old_lookup)!=1:
        raise ValueError('Expected a dictionary-backed title index')
    code = f'INDEX_BYTES={len(packed)}\n'+tail.replace(old_lookup,'CompactTitles(self.title_index.numpy().tobytes())')
    state['title_index'] = torch.frombuffer(bytearray(packed),dtype=torch.uint8)
    (target/'model.py').write_text(code+COMPACT_RUNTIME,encoding='utf-8')
    shutil.copyfile(source/'preprocess.py',target/'preprocess.py')
    torch.save(state,target/'model.pt')
    return len(titles)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats',type=int,default=3)
    options = parser.parse_args()
    original = SUBMISSION/'v5_coverage_package'
    variant = SUBMISSION/'v5_profiles/compact'
    rows = export(original,variant)
    paths = {}
    for name, package in (('dictionary',original),('compact',variant)):
        path = RESULTS/f'v5_index_{name}.json'
        benchmark(package,DATA,path,4,options.repeats,[8000],True)
        paths[name] = path.name
    original_run, compact_run = (json.loads((RESULTS/name).read_text(encoding='utf-8'))
                                 for name in paths.values())
    summary = {'titles':rows,'reports':paths,'workloads':{}}
    for name, original_metrics in original_run['groups'].items():
        new_metrics = compact_run['groups'][name]
        field = 'prediction_sha256'
        if [r[field] for r in new_metrics['trials']] != [r[field] for r in original_metrics['trials']]:
            raise ValueError(f'Compact index changed ordered predictions on {name}')
        summary['workloads'][name] = {
            'cold_time_delta_s':new_metrics['median_cold_s']-original_metrics['median_cold_s'],
            'inference_delta_s':new_metrics['median_inference_s']-original_metrics['median_inference_s'],
            'peak_rss_delta_bytes':max(r['peak_ram_bytes'] for r in new_metrics['trials'])
                                   -max(r['peak_ram_bytes'] for r in original_metrics['trials']),
        }
    write_json(RESULTS/'v5_compact_index.json',summary)


if __name__=='__main__':
    main()
