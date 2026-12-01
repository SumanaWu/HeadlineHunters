"""Lock a group-disjoint, length-matched v5 A article/video training experiment."""

import csv
from collections import Counter, defaultdict
from hashlib import sha256
import sys
import time


SEED = 42
ROLES = ('train', 'dev', 'calibration', 'audit')
CHECKPOINT = ('model.py', 'preprocess.py', 'model.pt')
TRAIN_QUOTA = (819, 2458, 819)
PROBE_QUOTA = (200, 700, 100)
BANDS = ('01–06', '07–10', '11+')


def register(repo):
    sys.path.insert(0, str(repo / 'experiments/v6'))
    import prepare
    return prepare


def label_quota(cases, counts):
    return [row for label, bands in counts.items() for band, n in zip(BANDS, bands)
            for row in cases[(label, band)].take(n)]


class Pool:
    def __init__(self):
        self.rows = []
        self.offset = 0

    def take(self, count):
        end = self.offset + count
        rows = self.rows[self.offset:end]
        if len(rows) != count:
            raise ValueError(f'Insufficient eligible rows for a registered cell: {len(rows)}/{count}')
        self.offset = end
        return rows


def stage(args, prep, read_json, release):
    start = time.monotonic()
    path = args.repo / 'experiments/v6/data/a'
    manifest = read_json(args.repo / 'data/v6_reproduction/frozen_corpus_manifest.json')
    source = {f'{r}.csv': path / f'{r}.csv' for r in ROLES}
    checked = prep.checked(source, manifest['files'])
    groups, masks = prep.Groups(), bytearray()
    eligible = []
    count = 0
    for row in prep.read(source['train.csv']):
        if row['split'] != 'train' or row['label'] not in prep.LABELS:
            raise ValueError('Unexpected A training role or source')
        count += 1
        if count % 50000 == 0:
            prep.check_budget(args.deadline)
        title = row['text'].replace('-', ' ')
        i = groups.add(title)
        masks.append(1 << prep.LABELS.index(row['label']))
        fmt = prep.article_format(row['url'], title, row['sitemap_type'].lower())
        if title and fmt in ('ordinary_article', 'video'):
            eligible.append((i, row['url'], row['label'], title, fmt, prep.length_band(title)))
    if count != manifest['counts']['train']:
        raise ValueError(f'Unexpected A Train rows {count}')

    exclusions, holdout_indices = [], {}
    for role in ROLES[1:]:
        rows = [groups.add(r['text'].replace('-', ' ')) for r in prep.read(source[f'{role}.csv'])]
        if len(rows) != manifest['counts'][role]:
            raise ValueError(f'Unexpected A {role} rows')
        exclusions.extend(rows)
        holdout_indices[role] = rows
    pilot = args.repo / 'experiments/v6/split'
    prior = read_json(pilot / 'split_receipt.json')['files']
    for role in ROLES:
        f = pilot / f'{role}.csv'
        if prep.digest(f) != prior[role]['sha256']:
            raise ValueError(f'Changed historical v6 split: {role}')
        exclusions.extend(groups.add(r['title']) for r in prep.read(f))
    excluded = {groups.root(i) for i in exclusions}
    official_groups = {r: [groups.root(i) for i in idx] for r, idx in holdout_indices.items()}
    del groups.owners
    by_group = bytearray(len(groups.parent))
    for i, value in enumerate(masks):
        by_group[groups.root(i)] |= value
    representatives = {}
    for i, url, outlet, title, fmt, band in eligible:
        group = groups.root(i)
        if group in excluded or by_group[group] == 3:
            continue
        key = sha256(f'v6-a-mix:{SEED}:{url}'.encode()).hexdigest()
        row = (key, group, outlet, title, fmt, band, url)
        old = representatives.get(group)
        if old is None or key < old[0]:
            representatives[group] = row
    del eligible
    prep.check_budget(args.deadline)

    pools = defaultdict(Pool)
    for row in representatives.values():
        pools[(row[2], row[4]), row[5]].rows.append(row)
    for value in pools.values():
        value.rows.sort(key=lambda r: r[0])
    fox = ('FoxNews', 'ordinary_article')
    nbc = ('NBC', 'ordinary_article')
    video = ('NBC', 'video')
    half = (410, 1229, 409)
    probe = label_quota(pools, {fox: PROBE_QUOTA, nbc: PROBE_QUOTA})
    shared = label_quota(pools, {fox: tuple(2 * n for n in TRAIN_QUOTA), nbc: half, video: half})
    control = label_quota(pools, {video: TRAIN_QUOTA})
    treatment = label_quota(pools, {nbc: TRAIN_QUOTA})
    if [r[5] for r in control] != [r[5] for r in treatment]:
        raise ValueError('Replacement headline lengths do not align')
    all_rows = [*shared, *control, *treatment, *probe]
    if len({r[1] for r in all_rows}) != len(all_rows):
        raise ValueError('Some group crossed arms or the ordinary article probe')
    roles = {'shared': shared, 'control': control, 'treatment': treatment, 'article_probe': probe}
    common = prep.module('v6_a_mix_team_common', args.repo / 'pipeline/common.py')
    selection = args.output / 'a_mix_selection.csv'
    with selection.open('w', encoding='utf-8', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(('membership', 'row_id', 'group', 'label', 'title', 'format', 'length'))
        for role, rows in roles.items():
            for key, group, outlet, title, fmt, band, url in rows:
                if common.headline(url).replace('-', ' ') != title or prep.label_of(url) != outlet:
                    raise ValueError(f'Input normalization disagrees for {key}')
                w.writerow((role, key, group, outlet, title, fmt, band))
    for role in ('control', 'treatment'):
        labels = Counter(r[2] for r in shared + roles[role])
        if labels != {'FoxNews': 8192, 'NBC': 8192}:
            raise ValueError(f'Unexpected arm labels: {labels}')
    group_path = args.output / 'a_eval_groups.json'
    prep.receipt(group_path, official_groups)
    lock = {'source_data': checked, 'source_revision': prep.DATA_REVISION, 'release_sha256': release,
            'selection_sha256': prep.digest(selection), 'a_eval_groups_sha256': prep.digest(group_path),
            'prevent_overlap_with_previous_v6_splits': prior, 'group_rule': manifest['group_rule'],
            'group_exclusions': len(excluded), 'eligible_article_or_video_groups': len(representatives),
            'coverage': {':'.join((*k[0], k[1])): len(v.rows) for k, v in sorted(pools.items())},
            'membership_counts': {k: len(v) for k, v in roles.items()},
            'training_formats': {arm: dict(Counter(f'{r[2]}/{r[4]}' for r in shared + roles[arm]))
                                 for arm in ('control', 'treatment')},
            'seed': SEED, 'probe_scope': 'A-internal, group-disjoint from adaptation; v5 release index is exposed',
            'seconds': time.monotonic() - start}
    prep.receipt(args.output / 'selection_lock.json', lock)
    print('Selection', lock['training_formats'], lock['seconds'], flush=True)
    return lock
