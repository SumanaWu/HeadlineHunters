"""Freeze source-balanced article cohorts from a verified v5 or v4 training pool."""

import argparse
from array import array
from collections import Counter, defaultdict
import csv
from datetime import date, datetime, timezone
from hashlib import file_digest, sha256
import importlib.util
import json
from pathlib import Path
import re
import resource
import sys
import time
from urllib.parse import urlsplit


LABELS = ('FoxNews', 'NBC')
ROLES = ('dev', 'calibration', 'audit')
DATA_REVISION = 'd909f72f7e88fc10b9518d24953684f85a4b5838'
FOX_ARTICLES = set('us world politics opinion entertainment media sports health science tech technology business travel lifestyle autos food real-estate faith family weather'.split())
MEDIA = set('video videos watch v slideshow slideshows photo photos gallery galleries pictures shopping select shop deals live liveblog live-blog author authors tag'.split())
NBC_ARTICLE = re.compile(r'(?:rcna|ncna|flna|wbna|(?:-|^)n)\d+$')
ELECTION = re.compile(r'\b(?:election|elections|ballot|voter turnout|electoral college|runoff)\b')
FIELDS = ('title', 'label', 'group', 'published_year', 'length', 'article_format', 'row_id')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def receipt(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def checked(paths, expected):
    records = {}
    for name, path in paths.items():
        actual = digest(path)
        if actual != expected[name]:
            raise ValueError(f'SHA-256 mismatch: {path}')
        records[name] = {'sha256': actual, 'file': path.name}
    return records


def check_budget(deadline):
    if time.time() >= deadline:
        raise TimeoutError('Preparation deadline reached')
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak *= 1 if sys.platform == 'darwin' else 1024
    if peak >= 10 * (1 << 30):
        raise MemoryError('Peak resident memory reached 10 GiB')


class Groups:
    """Connect rows by exact word bag or a shared contiguous five-word span."""

    def __init__(self):
        self.parent = array('i')
        self.owners = {}

    def root(self, row):
        parent = self.parent
        while parent[row] != row:
            parent[row] = parent[parent[row]]
            row = parent[row]
        return row

    def add(self, title):
        row = len(self.parent)
        self.parent.append(row)
        words = title.split()
        keys = ['\0' + ' '.join(sorted(words))]
        keys.extend(' '.join(words[i:i + 5]) for i in range(len(words) - 4))
        for key in keys:
            owner = self.owners.setdefault(key, row)
            if owner != row:
                first, second = self.root(row), self.root(owner)
                if first != second:
                    self.parent[max(first, second)] = min(first, second)
        return row


def label_of(url):
    host = (urlsplit(url).hostname or '').lower().removeprefix('www.')
    return {'foxnews.com': 'FoxNews', 'nbcnews.com': 'NBC'}.get(host)


def article_format(url, title, sitemap_type):
    path = [part for part in urlsplit(url).path.lower().split('/') if part]
    if len(path) < 2:
        return 'unknown'
    sections = set(path[:-1])
    for group, names in (
        ('video', {'video', 'videos', 'watch', 'v'}),
        ('slideshow_gallery', {'slideshow', 'slideshows', 'photo', 'photos', 'gallery', 'galleries', 'pictures'}),
        ('shopping', {'shopping', 'select', 'shop', 'deals'}),
    ):
        if sections & names or group in sitemap_type:
            return group
    if sections & MEDIA or 'curations' in sitemap_type:
        return 'other_format'
    if sections & {'election', 'elections', 'election-results'} or ELECTION.search(title):
        return 'election'
    if 'article' in sitemap_type or (label_of(url) == 'FoxNews' and path[0] in FOX_ARTICLES):
        return 'ordinary_article'
    if label_of(url) == 'NBC' and NBC_ARTICLE.search(path[-1]):
        return 'ordinary_article'
    return 'unknown'


def publication_year(value):
    try:
        if len(value) == 10:
            return str(date.fromisoformat(value).year)
        stamp = datetime.fromisoformat(value)
        if stamp.tzinfo is not None:
            return str(stamp.astimezone(timezone.utc).year)
    except ValueError:
        pass
    return ''


def publication_cache(history):
    cache, hashes = {}, {}
    base = history / 'experiments/round8/pilot_data'
    candidates = [base / label / 'urls.csv' for label in LABELS]
    for path in candidates:
        if path.is_file():
            hashes[str(path)] = digest(path)
            for row in read(path):
                if row.get('published_source') == 'news:publication_date' and row.get('published_at'):
                    cache[row['url']] = row['published_at']
    enriched = base / 'FoxNews/article_metadata.json'
    if enriched.is_file():
        hashes[str(enriched)] = digest(enriched)
        for url, row in json.loads(enriched.read_text()).items():
            if row.get('published_at') and not row.get('error'):
                cache[url] = row['published_at']
    return cache, hashes


def blockers(repo, history, split_paths):
    older = history / 'data/v4'
    prior = history / 'experiments'
    adaptive = prior / 'adaptive_fusion/optimization_results'
    return [repo / 'Final Proj B/url_train.csv', *(p for n, p in split_paths.items() if n != 'train.csv'),
            *(older / f'{name}.csv' for name in (*ROLES, 'historical_dev', 'historical_test')),
            *(prior / 'from_scratch/data' / f'{name}.csv' for name in ('dev', 'cal', 'test')),
            *sorted(adaptive.glob('fresh*_audit.csv')),
            *(adaptive / 'format_pilot' / f'{name}.csv' for name in ('dev', 'calibration', 'test')),
            adaptive / 'training_stage/media_calibration.csv', adaptive / 'training_stage/media_locked_test.csv',
            adaptive / 'transfer_stage/transfer_test.csv', adaptive / 'post_leaderboard/archive_holdout.csv',
            prior / 'round5/results/round5_reserve.csv', prior / 'original_next/results/round6_audit.csv']


def stable(value):
    return sha256(('v6-pilot:42:' + value).encode()).hexdigest()


def length_band(title):
    words = len(title.split())
    return '01–06' if words <= 6 else '07–10' if words <= 10 else '11+'


def strict_group_pairs(rows, require_year):
    strata = defaultdict(lambda: ([], []))
    for item in rows:
        if item[4] or not require_year:
            strata[(item[4] if require_year else '', item[5])][LABELS.index(item[2])].append(item)
    pairs = []
    coverage = {}
    for (period, length), (fox, nbc) in sorted(strata.items()):
        coverage[f'{period or "all"}/{length}'] = {'FoxNews': len(fox), 'NBC': len(nbc), 'paired': min(len(fox), len(nbc))}
        fox.sort(key=lambda row: row[0])
        nbc.sort(key=lambda row: row[0])
        pairs.extend(zip(fox, nbc))
    pairs.sort(key=lambda p: stable(p[0][0] + ':' + p[1][0]))
    return pairs, coverage


def write_role(path, rows, normalizer):
    ids, hashes = set(), set()
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for identity, url, label, title, year, length, group in rows:
            if normalizer(url).replace('-', ' ') != title or label_of(url) != label:
                raise ValueError(f'Mismatched course-cleaned training input for {identity}')
            if group in ids or identity in hashes:
                raise ValueError(f'Duplicate representative in {path.name}')
            ids.add(group)
            hashes.add(identity)
            writer.writerow(dict(title=title, label=label, group=group, published_year=year, length=length,
                                 article_format='ordinary_article', row_id=identity))
    return ids, {l: sum(r[2] == l for r in rows) for l in LABELS}


def freeze(args):
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / 'split_receipt.json'
    if output.exists():
        raise FileExistsError(f'Preserve the completed split receipt: {output}')
    source_manifest = args.repo / 'output/dataset_v5/manifest.json' if args.snapshot == 'v5_a' else args.repo / 'data/v4/manifest.json'
    data = json.loads(source_manifest.read_text())
    v4_manifest = json.loads((args.repo / 'data/v4/manifest.json').read_text())
    old_paths = {n: args.history / 'data/v4' / n for n in v4_manifest['files']}
    old_checks = checked(old_paths, v4_manifest['files'])
    paths = {n: args.data / n for n in data['files']}
    source_checks = checked(paths, data['files'])
    provenance = json.loads((args.repo / 'submission/v5_release/provenance.json').read_text())
    hashes = checked({n: args.repo / 'submission/v5_release' / n for n in provenance['sha256']}, provenance['sha256'])
    dates, date_hashes = publication_cache(args.history)
    common = module('v6_team_common', args.repo / 'pipeline/common.py')
    groups = Groups()
    group_labels = bytearray()
    old_eligible_rows = []
    coverage = Counter()
    train_count = 0
    for row in read(paths['train.csv']):
        train_count += 1
        if train_count % 50000 == 0:
            check_budget(args.deadline)
        if row['split'] != 'train' or row['label'] not in LABELS:
            raise ValueError('Unexpected role or label in training snapshot')
        title = row['text'].replace('-', ' ')
        node = groups.add(title)
        group_labels.append(1 << LABELS.index(row['label']))
        fmt = article_format(row['url'], title, row.get('sitemap_type', '').lower())
        coverage[row['label'], fmt, length_band(title)] += 1
        if fmt == 'ordinary_article' and title:
            year = publication_year(dates.get(row['url'], ''))
            old_eligible_rows.append((node, row['url'], row['label'], title, year, length_band(title)))
    if train_count != data['counts']['train']:
        raise ValueError(f'Unexpected training count: {train_count}')
    exclusion_nodes, exclusion_hashes, absent = [], {}, []
    for path in dict.fromkeys(blockers(args.repo, args.history, paths)):
        check_budget(args.deadline)
        if not path.is_file():
            absent.append(str(path))
            continue
        exclusion_hashes[str(path)] = digest(path)
        for row in read(path):
            title = common.headline(row['url']).replace('-', ' ')
            if title:
                exclusion_nodes.append(groups.add(title))
    del groups.owners
    excluded = {groups.root(i) for i in exclusion_nodes}
    masks = bytearray(len(groups.parent))
    for i, value in enumerate(group_labels):
        root = groups.root(i)
        masks[root] |= value
    representatives = {}
    dated_representatives = {}
    for i, url, label, title, year, length in old_eligible_rows:
        root = groups.root(i)
        if root in excluded or masks[root] == 3:
            continue
        identity = stable(url)
        candidate = (identity, url, label, title, year, length, root)
        current = representatives.get(root)
        if current is None or identity < current[0]:
            representatives[root] = candidate
        if year:
            dated = dated_representatives.get(root)
            if dated is None or identity < dated[0]:
                dated_representatives[root] = candidate
    del old_eligible_rows
    check_budget(args.deadline)
    strict, cells = strict_group_pairs(dated_representatives.values(), True)
    strict_pairs = len(strict)
    is_strict = strict_pairs // len(ROLES) >= args.floor
    pairs, exploratory_cells = (strict, {}) if is_strict else strict_group_pairs(representatives.values(), False)
    per_publisher = min(args.target if is_strict else args.floor, len(pairs) // len(ROLES))
    decision = {'source': args.snapshot, 'revision': DATA_REVISION if args.snapshot == 'v5_a' else None,
                'source_manifest_sha256': digest(source_manifest), 'v5_release': hashes, 'v4_csv': old_checks,
                'source_csv': source_checks, 'blocked_inputs': exclusion_hashes, 'absent_optional_exclusions': absent,
                'publication_metadata': date_hashes, 'training_source_rows': train_count,
                'format_length_counts': {'/'.join(k): v for k, v in sorted(coverage.items())},
                'strict_coverage_by_publication_year_and_length': cells,
                'exploratory_coverage_by_length': exploratory_cells,
                'ordinary_groups_after_exclusions': len(representatives),
                'verified_dated_groups': dict(Counter(v[2] for v in dated_representatives.values())),
                'paired_verified_article_groups': strict_pairs, 'minimum_rows_per_role_publisher': args.floor,
                'per_role_publisher': per_publisher, 'used_strict_date_matching': is_strict,
                'audit_scored': False, 'old_model_exposure': 'v5 A or v4 train source; old fallback descriptive only',
                'seed': 42, 'group_rule': 'connected by equal word multisets or a shared five-word span'}
    if per_publisher < args.floor:
        decision.update(status='insufficient_article_groups', seconds=time.monotonic() - start)
        receipt(output, decision)
        return decision
    assignment, records = {}, {}
    for i, role in enumerate(ROLES):
        lo, hi = i * per_publisher, (i + 1) * per_publisher
        assignment[role] = [item for pair in pairs[lo:hi] for item in pair]
    reserved = {item[-1] for rows in assignment.values() for item in rows}
    train_pairs, _ = strict_group_pairs((r for g, r in representatives.items() if g not in reserved), False)
    if len(train_pairs) < args.train_rows // 2:
        decision.update(status='insufficient_training_groups', seconds=time.monotonic() - start)
        receipt(output, decision)
        return decision
    assignment['train'] = [item for pair in train_pairs[:args.train_rows // 2] for item in pair]
    seen = set()
    for role, rows in assignment.items():
        path = args.output / f'{role}.csv'
        ids, counts = write_role(path, rows, common.headline)
        if seen & ids:
            raise ValueError(f'Connected headline groups cross into {role}')
        seen.update(ids)
        records[role] = {'sha256': digest(path), 'rows': len(rows), 'labels': counts}
    decision.update(status='ready', files=records, seconds=time.monotonic() - start)
    receipt(output, decision)
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--snapshot', choices=('v5_a', 'v4'), required=True)
    parser.add_argument('--deadline', type=float, default=float('inf'))
    parser.add_argument('--floor', type=int, default=1000)
    parser.add_argument('--target', type=int, default=5000)
    parser.add_argument('--train-rows', type=int, default=20000)
    args = parser.parse_args()
    if not (0 < args.floor <= args.target and args.train_rows >= 2 and args.train_rows % 2 == 0):
        parser.error('require 0 < floor <= target and a positive even training size')
    result = freeze(args)
    print(json.dumps({k: v for k, v in result.items() if k in ('status', 'source', 'per_role_publisher',
          'used_strict_date_matching', 'verified_dated_groups', 'paired_verified_article_groups', 'seconds', 'files')}))


if __name__ == '__main__':
    main()
