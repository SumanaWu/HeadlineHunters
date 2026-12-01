"""Resumable, rate-limited collection from public publisher sitemaps."""
import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import json
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import requests
from common import headline, label

NS = {'s': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
ROOTS = {'FoxNews': 'https://www.foxnews.com/sitemap.xml',
         'NBC': 'https://www.nbcnews.com/sitemap/nbcnews/sitemap-index'}
ROOT = Path(__file__).resolve().parents[1]
LOCK = threading.Lock()


def collect(outlet, limit):
    cache = ROOT / 'data/cache'; cache.mkdir(parents=True, exist_ok=True)
    destination = ROOT / f'data/{outlet}.csv'
    existing = {}
    if destination.exists():
        with destination.open() as f:
            existing = {r['url']: r for r in csv.DictReader(f)}
    session = requests.Session()
    session.headers['User-Agent'] = 'CIS5190HeadlineHunters/1.0 (educational link collection)'
    last_request = 0
    failures = []

    def fetch(url):
        nonlocal last_request
        path = cache / (hashlib.sha256(url.encode()).hexdigest() + '.xml.gz')
        if path.exists():
            return gzip.decompress(path.read_bytes())
        time.sleep(max(0, 1.1 - (time.monotonic() - last_request)))
        last_request = time.monotonic()
        response = session.get(url, timeout=45)
        response.raise_for_status()
        content = response.content
        ET.fromstring(content)
        path.write_bytes(gzip.compress(content))
        return content

    root = ET.fromstring(fetch(ROOTS[outlet]))
    children = [e.findtext('s:loc', namespaces=NS) for e in root.findall('s:sitemap', NS)]
    # Prioritize article-rich and historically relevant collections; retain videos and special pages.
    def priority(url):
        type_rank = 0 if ('article' in url or 'select' in url or 'election' in url) else 1
        if outlet == 'FoxNews':
            page = int(parse_qs(urlparse(url).query).get('page', ['0'])[0])
            return (type_rank, page, url)
        return (0 if any(str(y) in url for y in (2024, 2025, 2026)) or 'select' in url or 'election' in url else 1, type_rank, url)
    children = sorted(children, key=priority)
    for i, url in enumerate(children):
        if any(x in url for x in ('authors', 'personalities', 'categories', 'sections', 'games-sitemap', 'videoshows')):
            continue
        if len(existing) >= limit:
            break
        try:
            tree = ET.fromstring(fetch(url))
            for entry in tree.findall('s:url', NS):
                link = entry.findtext('s:loc', namespaces=NS) or ''
                if label(link) != outlet or not headline(link):
                    continue
                if any(x in urlparse(link).path for x in ('/author/', '/person/', '/tag/')):
                    continue
                existing.setdefault(link, {'url': link, 'source_sitemap': url,
                    'lastmod': entry.findtext('s:lastmod', default='', namespaces=NS),
                    'collected_at': datetime.now(timezone.utc).isoformat()})
            temporary = destination.with_suffix('.tmp')
            with temporary.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['url', 'source_sitemap', 'lastmod', 'collected_at'])
                writer.writeheader(); writer.writerows(existing.values())
            temporary.replace(destination)
            if i % 5 == 0:
                with LOCK: print(f'{outlet}: {len(existing)} URLs, sitemap {i+1}/{len(children)}', flush=True)
        except (requests.RequestException, ET.ParseError) as exc:
            failures.append({'url': url, 'error': str(exc)})
            with LOCK: print(f'{outlet}: failed {url}: {exc}', flush=True)
    (ROOT / f'data/{outlet}_collection.json').write_text(json.dumps({
        'count': len(existing), 'failures': failures, 'root': ROOTS[outlet]}, indent=2))
    return outlet, len(existing)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--per-outlet', type=int, default=60000)
    args = parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(lambda o: collect(o, args.per_outlet), ROOTS):
            print('FINISHED', result, flush=True)
