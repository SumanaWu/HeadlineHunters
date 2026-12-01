"""Freeze new-data evaluation groups before any v4 training or retrieval fitting."""
import csv
import hashlib
import json
from pathlib import Path
from common import corpus

ROOT = Path(__file__).resolve().parents[1]

def signatures(text):
    words = text.split('-')
    return {'bag:'+' '.join(sorted(words))} | {'span:'+' '.join(words[i:i+5]) for i in range(len(words)-4)}

def prepare():
    out = ROOT/'data/v4'
    if (out/'manifest.json').exists():
        raise RuntimeError('Frozen v4 exists; use another version instead of overwriting evaluation groups')
    published = sorted((ROOT/'data/published').glob('*.csv'))
    old, _ = corpus(published)
    paths = published + [ROOT/'data/FoxNews.csv', ROOT/'data/NBC.csv']
    rows, conflicts = corpus(paths)
    old_text = {r['text'] for r in old}
    old_signatures = set()
    for r in old: old_signatures.update(signatures(r['text']))
    fresh = [r for r in rows if r['text'] not in old_text]
    parent = list(range(len(fresh)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    seen = {}; touches_old = set()
    for i,r in enumerate(fresh):
        sig = signatures(r['text'])
        if sig & old_signatures: touches_old.add(i)
        for key in sig:
            if key in seen: parent[find(i)] = find(seen[key])
            else: seen[key] = i
    groups = {}
    for i,r in enumerate(fresh): groups.setdefault(find(i), []).append(r)
    contaminated = {find(i) for i in touches_old}
    ordered = sorted(groups, key=lambda g:hashlib.sha256(min(r['text'] for r in groups[g]).encode()).hexdigest())
    assigned = {}; counts = {}
    for split_name in ('audit','calibration','dev'):
        counts[split_name] = {}
        for label in ('FoxNews','NBC'):
            remaining = 5000
            for g in ordered:
                rs = groups[g]
                if g in assigned or g in contaminated or any(r['label'] != label for r in rs) or len(rs)>remaining: continue
                assigned[g] = split_name; remaining -= len(rs)
                if remaining == 0: break
            if remaining: raise RuntimeError(f'Insufficient uncontaminated new {label} rows for {split_name}: short {remaining}; collect more data')
            counts[split_name][label] = 5000
    outputs = {s:[] for s in ('train','dev','calibration','audit','historical_dev','historical_test')}
    # Globally conflicting titles are absent from rows and cannot enter any branch.
    for r in rows:
        if r['text'] in old_text:
            s = r['split']; outputs['train' if s=='train' else 'historical_'+s].append(r)
    for g,rs in groups.items(): outputs[assigned.get(g,'train')].extend(rs)
    out.mkdir(parents=True,exist_ok=True)
    manifest = {'protocol':'v4-new-groups-v1','conflicts':conflicts,'files':{},'counts':{},'audit_opened':False,
                'near_duplicate_rule':'shared consecutive five-word span or identical word multiset; transitive connected components; held-out groups share neither signature with old corpus'}
    for s,rs in outputs.items():
        path = out/(s+'.csv')
        with path.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['url','text','label','split']);w.writeheader()
            for r in sorted(rs,key=lambda r:r['text']): w.writerow({k:(s if k=='split' else r[k]) for k in w.fieldnames})
        manifest['files'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest();manifest['counts'][s]=len(rs)
    for path in paths: manifest.setdefault('sources',{})[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest['counts']),flush=True)

if __name__=='__main__': prepare()
