"""Measure public-entry discovery from publisher section pages independently of sitemap selection."""
import csv
from collections import defaultdict
from html.parser import HTMLParser
import json
from pathlib import Path
import time
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import requests

from collect_v5 import AGENT
from common import headline, label
from prepare_v5 import read
from run_v5 import DATA, ROOT, RESULTS, now, write_json

PAGES = {
    'FoxNews': ('https://www.foxnews.com/', ('politics', 'us', 'world', 'media', 'health', 'lifestyle')),
    'NBC': ('https://www.nbcnews.com/', ('politics', 'us-news', 'world', 'health', 'business', 'tech')),
}


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = set()

    def handle_starttag(self, tag, attributes):
        if tag == 'a':
            href = dict(attributes).get('href')
            if href:
                self.hrefs.add(href)


def capture():
    session = requests.Session()
    session.headers.update({'User-Agent': AGENT})
    rows, failures = {}, []
    for outlet, (origin, sections) in PAGES.items():
        robots_url = urljoin(origin, 'robots.txt')
        response = session.get(robots_url, timeout=20, allow_redirects=False)
        if response.status_code not in (200, 404):
            failures.append({'url': robots_url, 'http': response.status_code})
            continue
        rules = RobotFileParser()
        rules.parse(response.text.splitlines() if response.ok else [])
        for section in ('', *sections):
            page = urljoin(origin, section)
            if not rules.can_fetch(AGENT, page):
                failures.append({'url':page, 'reason':'robots.txt'})
                continue
            time.sleep(1.1)
            response = session.get(page, timeout=20, allow_redirects=False)
            if response.status_code != 200:
                failures.append({'url':page, 'http':response.status_code})
                if response.status_code in (401,403,429,503):
                    break
                continue
            parser = Links()
            parser.feed(response.text)
            for href in sorted(parser.hrefs):
                url = urljoin(page, href)
                parsed = urlsplit(url)
                text = headline(url)
                # Retain article-like slugs and drop homepage/navigation links.
                if parsed.scheme == 'https' and label(url) == outlet and len(text.split('-')) >= 5:
                    if len(parsed.path.strip('/').split('/')) < 2:
                        continue
                    canonical = parsed._replace(query='', fragment='').geturl()
                    rows.setdefault((outlet,text), {'label':outlet,'text':text,'url':canonical,'entry':page})
    return list(rows.values()), failures


def measure():
    folder = ROOT/'data/v5/probe'
    folder.mkdir(exist_ok=True)
    cohort = folder/'publisher_entry.csv'
    if not cohort.exists():
        rows, failures = capture()
        if {row['label'] for row in rows} != set(PAGES):
            raise RuntimeError(f'Need public entries from both publishers: {failures}')
        with cohort.open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=('label','text','url','entry'))
            writer.writeheader()
            writer.writerows(rows)
        write_json(folder/'sources.json', {'captured_at':now(),'pages':PAGES,'failures':failures})
    rows = list(read(cohort))
    selected = {row['text'] for row in rows}
    sources = {'v4':[ROOT/'data/v4'/f'{name}.csv' for name in ('train','historical_dev','historical_test')],
               'v5':[DATA/'index.csv'],
               'v5_raw':sorted((ROOT/'data/v5/raw').glob('*/*.csv'))}
    result = {'scope':'Post-freeze public section sample. Exact matches measure discovery and label agreement.',
              'rows':len(rows),'captured':json.loads((folder/'sources.json').read_text(encoding='utf-8')),
              'comparisons':{}}
    for name, paths in sources.items():
        matches = defaultdict(set)
        for path in paths:
            for row in read(path):
                key = row['text'] if 'text' in row else headline(row['url'])
                if key in selected:
                    matches[key].add(row.get('label') or label(row['url']))
        result['comparisons'][name] = {}
        for outlet in PAGES:
            texts = [row['text'] for row in rows if row['label'] == outlet]
            found = sum(t in matches for t in texts)
            agrees = sum(matches.get(t) == {outlet} for t in texts)
            result['comparisons'][name][outlet] = {'rows':len(texts),'found':found,'label_agreement':agrees}
    write_json(RESULTS/'v5_coverage_probe.json', result)
    return result


if __name__ == '__main__':
    print(json.dumps(measure(), indent=2))
