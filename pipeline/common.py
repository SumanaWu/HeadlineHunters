"""Normalize URL headlines for the v6 sample-selection check."""
import re
from urllib.parse import unquote, urlparse


def headline(url):
    segments = [s for s in urlparse(url.strip()).path.split('/') if s]
    tail = unquote(segments[-1]) if segments else ''
    tail = re.sub(r'\.(html?|shtml|php)$', '', tail, flags=re.I)
    words = [w for w in re.split(r'[-_]+', tail) if w and not re.search(r'\d', w)]
    return '-'.join(words).lower()
