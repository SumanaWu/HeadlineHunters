"""Shared normalization metadata, grouping, and input validation for v6 sampling."""

from array import array
import csv
from hashlib import file_digest
import importlib.util
import json
import re
import resource
import sys
import time
from urllib.parse import urlsplit


LABELS = ('FoxNews', 'NBC')
DATA_REVISION = 'd909f72f7e88fc10b9518d24953684f85a4b5838'
FOX_ARTICLES = set('us world politics opinion entertainment media sports health science tech technology business travel lifestyle autos food real-estate faith family weather'.split())
MEDIA = set('video videos watch v slideshow slideshows photo photos gallery galleries pictures shopping select shop deals live liveblog live-blog author authors tag'.split())
NBC_ARTICLE = re.compile(r'(?:rcna|ncna|flna|wbna|(?:-|^)n)\d+$')
ELECTION = re.compile(r'\b(?:election|elections|ballot|voter turnout|electoral college|runoff)\b')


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


def length_band(title):
    words = len(title.split())
    return '01–06' if words <= 6 else '07–10' if words <= 10 else '11+'
