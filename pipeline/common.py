"""Shared headline normalization and immutable group split."""
import csv
import hashlib
import re
from urllib.parse import unquote, urlparse


def headline(url):
    segments = [s for s in urlparse(url.strip()).path.split('/') if s]
    tail = unquote(segments[-1]) if segments else ''
    tail = re.sub(r'\.(html?|shtml|php)$', '', tail, flags=re.I)
    words = [w for w in re.split(r'[-_]+', tail) if w and not re.search(r'\d', w)]
    return '-'.join(words).lower()


def label(url):
    host = (urlparse(url).hostname or '').lower()
    if host in ('foxnews.com', 'www.foxnews.com'):
        return 'FoxNews'
    if host in ('nbcnews.com', 'www.nbcnews.com'):
        return 'NBC'
    return None


def split(text):
    bucket = int(hashlib.sha256(('42:' + text).encode()).hexdigest()[:16], 16) % 100
    return 'train' if bucket < 70 else 'dev' if bucket < 85 else 'test'


def corpus(paths):
    records = {}
    conflicts = set()
    for path in paths:
        with open(path, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                url = row['url']; y = label(url); text = headline(url)
                if y is None or not text:
                    continue
                if text in records and records[text]['label'] != y:
                    conflicts.add(text)
                records.setdefault(text, dict(row, text=text, label=y, split=split(text)))
    return [r for text, r in records.items() if text not in conflicts], sorted(conflicts)
