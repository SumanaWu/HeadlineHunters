"""Fetch public Fox and NBC video-title metadata from their published sitemaps."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import re

from fetch_event_sitemap_dates import read_xml, INDEX as NBC_INDEX

FOX_INDEX = 'https://www.foxnews.com/sitemap.xml'


def sitemap_links(index):
    return [value.text for value in read_xml(index).findall('./{*}sitemap/{*}loc') if value.text]


def read_videos(link):
    rows = []
    for child in read_xml(link).findall('{*}url'):
        url = child.findtext('{*}loc') or ''
        video = child.find('{*}video')
        if video is None:
            continue
        parts = urlsplit(url)
        if parts.hostname == 'www.foxnews.com' and re.fullmatch(r'/video/\d+', parts.path):
            label = 'FoxNews'
        elif parts.hostname == 'www.nbcnews.com' and '/video/' in parts.path:
            label = 'NBC'
        else:
            continue
        title = (video.findtext('{*}title') or '').strip()
        published = video.findtext('{*}publication_date') or ''
        seconds = video.findtext('{*}duration') or ''
        if title and published and seconds.isdecimal() and video.findtext('{*}live') != 'yes':
            rows.append((label, url, title, published, int(seconds), link))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/v7_videos/public_video_titles.csv'))
    parser.add_argument('--fox-pages', type=int, default=20)
    args = parser.parse_args()
    fox_index = {}
    for link in sitemap_links(FOX_INDEX):
        query = parse_qs(urlsplit(link).query)
        if urlsplit(link).hostname == 'www.foxnews.com' and query.get('type') == ['videos']:
            page = int(query.get('page', ['1'])[0])
            fox_index[page] = link
    fox = [fox_index[i] for i in sorted(fox_index)[:args.fox_pages]]
    nbc = sorted({link for link in sitemap_links(NBC_INDEX)
                  if re.fullmatch(r'https://www\.nbcnews\.com/sitemap/nbcnews/sitemap-202[56]-\d\d-video\.xml', link)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix('.tmp')
    clips = set()
    with ThreadPoolExecutor(max_workers=3) as pool:
        with temp.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(('label', 'url', 'title', 'published_at', 'duration_seconds', 'sitemap'))
            for rows in pool.map(read_videos, fox + nbc):
                for row in rows:
                    if row[1] not in clips:
                        clips.add(row[1])
                        writer.writerow(row)
    temp.replace(args.output)
    print(f'Collected {len(clips):,} URL/title records from {len(fox)} Fox and {len(nbc)} NBC sitemaps', flush=True)


if __name__ == '__main__':
    main()
