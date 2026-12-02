"""Read public NBC monthly article sitemaps for event-pair date metadata."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree as ET

INDEX = 'https://www.nbcnews.com/sitemap/nbcnews/sitemap-index'


def read_xml(url):
    payload = subprocess.run(['curl', '-fLsS', '--max-time', '30', '--retry', '2',
                              '--user-agent', 'HeadlineHuntersEventMatcher/1.0 (course research)', url],
                             check=True, capture_output=True).stdout
    return ET.fromstring(payload)


def read_month(url):
    rows = []
    for child in read_xml(url).findall('{*}url'):
        link = child.findtext('{*}loc')
        updated = child.findtext('{*}lastmod')
        if link and updated:
            rows.append((link, updated, url))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/v7_events/nbc_sitemap_dates.csv'))
    args = parser.parse_args()
    months = sorted({node.text for node in read_xml(INDEX).findall('./{*}sitemap/{*}loc') if node.text
                     and re.fullmatch(r'https://www\.nbcnews\.com/sitemap/nbcnews/sitemap-201[678]-\d\d-article\.xml',
                                      node.text)})
    if not months:
        raise ValueError('No article sitemap links matched')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix('.tmp')
    with ThreadPoolExecutor(max_workers=3) as pool:
        with temp.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(('url', 'lastmod', 'sitemap'))
            for rows in pool.map(read_month, months):
                writer.writerows(rows)
    temp.replace(args.output)
    print(f'Saved dates from {len(months)} public monthly sitemaps: {args.output}', flush=True)


if __name__ == '__main__':
    main()
