"""Collect public publisher sitemap entries in resumable, separate v5 batches."""
import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from urllib.robotparser import RobotFileParser

import requests
from common import headline, label

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'FoxNews': 'https://www.foxnews.com/sitemap.xml',
    'NBC': 'https://www.nbcnews.com/sitemap/nbcnews/sitemap-index',
}
AGENT = 'CIS5190HeadlineHunters/2.0 (educational sitemap collection)'


def sitemap_type(url):
    parts = urlsplit(url)
    return parse_qs(parts.query).get('type', [parts.path.rsplit('/', 1)[-1]])[0]


def priority(url):
    kind = sitemap_type(url).lower()
    rank = next((i for i, terms in enumerate(('video', 'live', 'slideshow', 'select/election', 'article'))
                 if any(term in kind for term in terms.split('/'))), 5)
    return rank, url


def collect(job):
    outlet, root_url, limit, batch = job
    followup = batch == 'b'
    initial = ROOT / 'data' / 'v5' / 'raw' / outlet
    folder = initial if not followup else ROOT / 'data' / 'v5' / 'raw_b' / outlet
    cache = folder / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    host = urlsplit(root_url).hostname
    session = requests.Session()
    session.headers['User-Agent'] = AGENT
    last_request = 0.0
    robots = None

    def fetch(url, validate_xml=True):
        nonlocal last_request
        parts = urlsplit(url)
        if parts.scheme != 'https' or parts.hostname != host:
            raise ValueError('Off-site sitemap URL')
        if robots and not robots.can_fetch(AGENT, url):
            raise PermissionError('robots.txt disallows sitemap')
        path = cache / (hashlib.sha256(url.encode()).hexdigest() + '.gz')
        if path.exists():
            return gzip.decompress(path.read_bytes())
        original_cache = initial/'cache'/path.name
        if followup and original_cache.exists():
            return gzip.decompress(original_cache.read_bytes())
        for attempt in range(3):
            time.sleep(max(0, 1.1 - (time.monotonic() - last_request)))
            last_request = time.monotonic()
            try:
                response = session.get(url, timeout=(15, 45), allow_redirects=False)
                if response.status_code == 404 and not validate_xml:
                    return b''
                if response.status_code not in (429, 500, 502, 503, 504):
                    response.raise_for_status()
                    if response.status_code != 200:
                        raise ValueError(f'Unexpected HTTP {response.status_code}')
                    content = response.content
                    if content.startswith(b'\x1f\x8b'):
                        content = gzip.decompress(content)
                    if validate_xml:
                        ET.fromstring(content)
                    temporary = path.with_suffix('.tmp')
                    temporary.write_bytes(gzip.compress(content))
                    temporary.replace(path)
                    return content
                if attempt == 2:
                    response.raise_for_status()
                delay = response.headers.get('Retry-After', '')
                if delay and (not delay.isdigit() or int(delay) > 120):
                    raise RuntimeError(f'Publisher requested deferred retry: {delay}')
                time.sleep(max(2 ** (attempt + 1), int(delay) if delay else 0))
            except (requests.Timeout, requests.ConnectionError):
                if attempt == 2:
                    raise
                time.sleep(2 ** (attempt + 1))

    robots_content = fetch(f'https://{host}/robots.txt', validate_xml=False)
    robots = RobotFileParser()
    robots.parse(robots_content.decode('utf-8', errors='replace').splitlines())
    root = ET.fromstring(fetch(root_url))
    queue = [e.text.strip() for e in root.findall('./{*}sitemap/{*}loc') if e.text]
    visited = set()
    titles = set()
    previous_file = ROOT/'data'/('FoxNews.csv' if outlet == 'FoxNews' else 'NBC.csv')
    with previous_file.open(encoding='utf-8-sig', newline='') as stream:
        previous_rows = list(csv.DictReader(stream))
    previous_titles = {headline(row['url']) for row in previous_rows}
    if followup:
        for path in sorted(initial.glob('*.csv')):
            with path.open(encoding='utf-8',newline='') as stream:
                previous_titles.update(headline(row['url']) for row in csv.DictReader(stream))
    old_archive_sitemaps = {row['source_sitemap'] for row in previous_rows
                            if 'sitemap' in row['source_sitemap'] and (
                                'page=' in row['source_sitemap'] or
                                any(f'-{year}-' in row['source_sitemap'] for year in range(1990, 2026))
                            )}
    del previous_rows
    raw_rows = 0
    failures = []
    while queue and len(titles) < limit:
        if followup:
            queue.sort(key=lambda link: (0 if 'article' in sitemap_type(link).lower() else 1, link), reverse=True)
        else:
            queue.sort(key=priority, reverse=True)
        url = queue.pop()
        if url in visited:
            continue
        visited.add(url)
        if not followup and url in old_archive_sitemaps and url != root_url:
            # Old archives can be reconsidered after publisher sources not collected in v4.
            continue
        kind = sitemap_type(url)
        if any(term in kind.lower() for term in ('authors', 'personalities', 'categories', 'sections', 'games', 'videoshows', 'static')):
            continue
        shard = folder / (hashlib.sha256(url.encode()).hexdigest() + '.csv')
        if followup and (initial/shard.name).exists():
            continue
        try:
            if shard.exists():
                with shard.open(encoding='utf-8', newline='') as stream:
                    for row in csv.DictReader(stream):
                        title = headline(row['url'])
                        if title not in previous_titles:
                            titles.add(title)
                        raw_rows += 1
                continue
            node = ET.fromstring(fetch(url))
            queue.extend(e.text.strip() for e in node.findall('./{*}sitemap/{*}loc') if e.text)
            temporary = shard.with_suffix('.tmp')
            with temporary.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['url', 'source_sitemap', 'lastmod', 'collected_at', 'sitemap_type'])
                now = datetime.now(timezone.utc).isoformat()
                for entry in node.findall('./{*}url'):
                    link = (entry.findtext('{*}loc') or '').strip()
                    title = headline(link)
                    if label(link) == outlet and title and (not followup or title not in previous_titles):
                        writer.writerow([link, url, entry.findtext('{*}lastmod') or '', now, kind])
                        if title not in previous_titles:
                            titles.add(title)
                        raw_rows += 1
            if not node.findall('./{*}sitemap'):
                temporary.replace(shard)
            print(outlet, kind, len(titles), flush=True)
        except (requests.RequestException, ValueError, ET.ParseError, PermissionError, RuntimeError) as error:
            failures.append({'sitemap': url, 'error': str(error)})
            if isinstance(error, RuntimeError) or (
                isinstance(error, requests.HTTPError) and error.response is not None
                and error.response.status_code in (401, 403, 429)
            ):
                break
    summary = {'outlet': outlet, 'raw_rows': raw_rows, 'unique_titles':len(titles),
               'visited': len(visited), 'pending': len(queue), 'unique_target': limit, 'failures': failures}
    temporary = folder / 'status.tmp'
    temporary.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    temporary.replace(folder / 'status.json')
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fox-rows', type=int, default=270_000)
    parser.add_argument('--nbc-rows', type=int, default=180_000)
    parser.add_argument('--batch', choices=('a','b'), default='a')
    args = parser.parse_args()
    jobs = [(outlet, url, limit, args.batch) for (outlet, url), limit in zip(SOURCES.items(), (args.fox_rows, args.nbc_rows))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        for result in executor.map(collect, jobs):
            print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
