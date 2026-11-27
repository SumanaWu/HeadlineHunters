"""Freeze a v5 snapshot without opening the new audit labels for model selection."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from common import headline, label
from prepare_v4 import signatures

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ['url', 'text', 'label', 'split', 'group', 'source_sitemap', 'lastmod', 'sitemap_type', 'collected_at']
HELD = {'dev', 'calibration', 'audit'}
LABELS = ('FoxNews', 'NBC')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def digest(path):
    sha256 = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha256.update(chunk)
    return sha256.hexdigest()


def stable(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare(destination, held_per_class):
    if destination.exists():
        raise FileExistsError(f'Snapshot exists: {destination}')
    old_dir = ROOT / 'data/v4'
    prior = json.loads((old_dir / 'manifest.json').read_text(encoding='utf-8'))
    old = {}
    for name, expected in prior['files'].items():
        path = old_dir / name
        if digest(path) != expected:
            raise ValueError(f'Changed v4 split: {path}')
        for row in read(path):
            old[row['text']] = row
    conflicts = set(prior['conflicts'])
    shards = sorted((ROOT / 'data/v5/raw').glob('*/*.csv'))
    fresh = {}
    counts = Counter()
    for path in shards:
        for row in read(path):
            url = row['url']
            text, source = headline(url), label(url)
            if not text or not source:
                counts['invalid'] += 1
                continue
            previous = old.get(text) or fresh.get(text)
            if previous:
                if previous['label'] != source:
                    conflicts.add(text)
                counts['duplicate'] += 1
                continue
            fresh[text] = {**row, 'text': text, 'label': source}
    fresh = {k:v for k,v in fresh.items() if k not in conflicts}
    rows = list(fresh.values())
    parent = list(range(len(rows)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    signature_owner = {}
    for i, row in enumerate(rows):
        for key in signatures(row['text']):
            if key in signature_owner:
                parent[root(i)] = root(signature_owner[key])
            else:
                signature_owner[key] = i
    overlaps_old, overlaps_held = set(), set()
    for row in old.values():
        for key in signatures(row['text']):
            i = signature_owner.get(key)
            if i is not None:
                group = root(i)
                overlaps_old.add(group)
                if row['split'] in HELD:
                    overlaps_held.add(group)
    del signature_owner
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[root(i)].append(row)
    group_ids = {g:stable(min(r['text'] for r in members)) for g,members in groups.items()}
    assignments = {}
    # Cycle small strata to cover raw sitemap types and title lengths.
    strata = defaultdict(list)
    for g, members in groups.items():
        if g in overlaps_old or len({r['label'] for r in members}) != 1:
            continue
        exemplar = min(members, key=lambda row: row['text'])
        length = len(exemplar['text'].split('-'))
        kind = next((k for k in ('video','live','slideshow','select','election','article') if k in exemplar['sitemap_type']), 'other')
        strata[(exemplar['label'],kind, min(3, length // 5))].append(g)
    for gs in strata.values():
        gs.sort(key=group_ids.__getitem__, reverse=True)
    for split_name in ('audit','calibration','dev'):
        for source in LABELS:
            pools = [v for k,v in sorted(strata.items()) if k[0] == source]
            remaining = held_per_class
            while remaining:
                changed = False
                for pool in pools:
                    while pool and len(groups[pool[-1]]) > remaining:
                        pool.pop()
                    if pool:
                        group = pool.pop()
                        assignments[group] = split_name
                        remaining -= len(groups[group])
                        changed = True
                    if not remaining:
                        break
                if not changed:
                    raise RuntimeError(f'Need {remaining} more unused {source} rows for {split_name}')

    staging = destination.with_name(destination.name + '.tmp')
    staging.mkdir(parents=True, exist_ok=True)
    outputs = defaultdict(list)
    for g, members in groups.items():
        split_name = assignments.get(g, 'train' if g not in overlaps_held else 'quarantine')
        for row in members:
            value = {**row, 'group':group_ids[g], 'split':split_name}
            outputs[split_name].append(value)
    for text, row in old.items():
        if text in conflicts or row['split'] in HELD:
            continue
        outputs[row['split']].append({**row, 'group':stable(text)})
    # Export a lookup pool explicitly limited to training and old historical rows.
    outputs['index'] = outputs['train'] + outputs['historical_dev'] + outputs['historical_test']
    files = {}
    for split_name, examples in sorted(outputs.items()):
        path = staging / (split_name + '.csv')
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(sorted(examples, key=lambda row: row['text']))
        files[path.name] = digest(path)
    manifest = {'files':files, 'counts':{k:len(v) for k,v in outputs.items()}, 'deduplication':dict(counts),
                'new_unique_by_publisher':dict(Counter(r['label'] for r in rows)),
                'new_unique_by_sitemap_type':dict(Counter(f"{r['label']}:{r['sitemap_type']}" for r in rows)),
                'groups':len(groups), 'largest_new_group': max(map(len, groups.values()), default=0),
                'conflicting_titles':len(conflicts), 'v4_manifest_sha256':digest(old_dir/'manifest.json'),
                'sources':{str(path.relative_to(ROOT)):digest(path) for path in shards},
                'group_rule':'connected exact word-bag or consecutive five-word signatures',
                'audit_state':'sealed for model selection'}
    (staging/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    staging.replace(destination)
    print(json.dumps({k:v for k,v in manifest.items() if k!='sources'}),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', type=Path, default=ROOT/'data/v5/a')
    parser.add_argument('--held-per-class', type=int, default=5000)
    args = parser.parse_args()
    prepare(args.destination,args.held_per_class)
