"""Freeze a B-batch index overlay while preserving the A snapshot and its holdouts."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path

from common import headline, label
from prepare_v4 import signatures
from prepare_v5 import FIELDS, digest, read, stable
from run_v5 import DATA, ROOT, write_json


def freeze():
    raw = ROOT/'data/v5/raw_b'
    destination = DATA.with_name('b')
    if destination.exists():
        return json.loads((destination/'manifest.json').read_text(encoding='utf-8'))
    for outlet in ('FoxNews','NBC'):
        if not (raw/outlet/'status.json').exists():
            raise FileNotFoundError(f'Incomplete B acquisition for {outlet}')
    old = {row['text']:row for row in read(DATA/'index.csv')}
    v4_manifest = json.loads((ROOT/'data/v4/manifest.json').read_text(encoding='utf-8'))
    banned = set().union(*(signatures(title) for title in v4_manifest['conflicts']))
    holdouts = [DATA/f'{split}.csv' for split in ('dev','calibration','audit','quarantine')]
    holdouts.extend(ROOT/'data/v4'/f'{split}.csv' for split in ('dev','calibration','audit'))
    holdouts.append(ROOT/'data/v5/probe/publisher_entry.csv')
    for path in holdouts:
        if not path.exists() and path.name == 'quarantine.csv':
            continue
        for row in read(path):
            banned.update(signatures(row['text']))
    fresh = {}
    conflicts = set()
    sources = sorted(raw.glob('*/*.csv'))
    for path in sources:
        for row in read(path):
            key, outlet = headline(row['url']), label(row['url'])
            if not key or not outlet:
                continue
            previous = old.get(key) or fresh.get(key)
            if previous:
                if previous['label'] != outlet:
                    conflicts.add(key)
                continue
            fresh[key] = {**row, 'text':key, 'label':outlet, 'split':'train'}

    # Exclude entire components of new rows if any shared signature hits a holdout.
    rows = list(fresh.values())
    parents = list(range(len(rows)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    owners = {}
    blocked_rows = []
    for i, row in enumerate(rows):
        keys = signatures(row['text'])
        if row['text'] in conflicts or keys & banned:
            blocked_rows.append(i)
        for key in keys:
            if key in owners:
                parents[root(i)] = root(owners[key])
            else:
                owners[key] = i
    blocked = {root(i) for i in blocked_rows}
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if root(i) not in blocked:
            groups[root(i)].append(row)
    candidates = []
    for members in groups.values():
        group = stable(min(row['text'] for row in members))
        candidates.extend({**row,'group':group} for row in members)

    stage = destination.with_name('b.tmp')
    stage.mkdir(exist_ok=True)
    for name, records in (('new_train.csv',candidates),
                          ('index.csv',[row for key,row in old.items()
                                        if key not in conflicts]+candidates)):
        with (stage/name).open('w',encoding='utf-8',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=FIELDS,extrasaction='ignore')
            writer.writeheader()
            writer.writerows(sorted(records,key=lambda row:row['text']))
    import shutil
    shutil.copyfile(DATA/'dev.csv', stage/'dev.csv')
    manifest = {'base':digest(DATA/'manifest.json'),'new_eligible':len(candidates),
                'new_by_publisher':dict(Counter(r['label'] for r in candidates)),
                'new_blocked_rows':len(rows)-len(candidates),'conflicting_titles':len(conflicts),
                'index_rows':len(old)-sum(key in old for key in conflicts)+len(candidates),
                'holdouts':{str(p.relative_to(ROOT)):digest(p) for p in holdouts if p.exists()},
                'files':{p.name:digest(p) for p in stage.glob('*.csv')},
                'sources':{str(p.relative_to(ROOT)):digest(p) for p in sources}}
    write_json(stage/'manifest.json',manifest)
    stage.replace(destination)
    return manifest


if __name__ == '__main__':
    result = freeze()
    print(json.dumps({k:v for k,v in result.items() if k != 'sources'},indent=2))
