"""Data for the v7 article-only fine-tuning experiment."""

from collections import Counter, defaultdict
import csv
import re
import random
from urllib.parse import unquote, urlsplit

PUBLISHERS = ('FoxNews', 'NBC')
HOSTS = {'foxnews.com': 'FoxNews', 'nbcnews.com': 'NBC'}


def csv_rows(path, required):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'{path} requires columns {sorted(required)}')
        yield from reader


def publisher(url):
    host = urlsplit(url).hostname or ''
    return HOSTS.get(host.removeprefix('www.'))


def news_format(url, sitemap_type=''):
    parts = [part for part in urlsplit(url).path.lower().split('/') if part]
    kind = (sitemap_type or '').lower()
    if 'video' in parts[:-1] or 'video' in kind:
        return 'video'
    if len(parts) < 2 or any(
        word in parts[:-1] or word in kind
        for word in ('slideshow', 'select', 'shopping', 'live', 'election', 'gallery')
    ):
        return None
    if 'live-blog' in parts or 'live-blog' in parts[-1] or parts[-1].endswith('-live-updates'):
        return None
    if publisher(url) == 'NBC':
        if re.search(r'-(?:rcna|n)\d+$', parts[-1]):
            return 'article'
        return None
    if publisher(url) == 'FoxNews':
        return 'article'
    return None


def clean_title(url):
    # The evaluator first masks the URL, then the release cleans that masked path.
    tail = unquote(urlsplit(url.strip()).path.rstrip('/').rsplit('/', 1)[-1])
    tail = re.sub(r'\.(html?|shtml|php)$', '', tail, flags=re.I)
    words = [word for word in re.split(r'[-_]+', tail) if word and not re.search(r'\d', word)]
    masked_tail = unquote(urlsplit('/' + '-'.join(words)).path).rsplit('/', 1)[-1]
    masked_tail = re.sub(r'\.(html?|shtml|php)$', '', masked_tail, flags=re.I)
    return ' '.join(
        word for word in re.split(r'[-_]+', masked_tail) if word and not re.search(r'\d', word)
    ).lower()


def training_samples(path, per_publisher, seed):
    rng = random.Random(seed)
    counts = Counter()
    pools = defaultdict(list)
    wanted = {('FoxNews', 'article'), ('NBC', 'article'), ('NBC', 'video')}
    capacity = per_publisher * 6
    for row in csv_rows(path, {'url', 'text', 'label', 'split', 'group', 'sitemap_type'}):
        label = row['label']
        key = label, news_format(row['url'], row['sitemap_type'])
        if row['split'] != 'train' or not row['group'] or not row['text'] or key not in wanted:
            continue
        counts[key] += 1
        pool = pools[key]
        item = (row['url'], row['text'].replace('-', ' '), label, key[1], row['group'])
        if len(pool) < capacity:
            pool.append(item)
        else:
            slot = rng.randrange(counts[key])
            if slot < capacity:
                pool[slot] = item
    for key in sorted(wanted):
        rng.shuffle(pools[key])

    groups = set()

    def take(pool, size):
        selected = []
        while pool and len(selected) < size:
            row = pool.pop()
            if row[4] not in groups:
                groups.add(row[4])
                selected.append(row)
        if len(selected) != size:
            raise ValueError(f'Only {len(selected)} distinct groups found for a quota of {size}')
        return selected

    fox = take(pools['FoxNews', 'article'], per_publisher)
    nbc_shared = take(pools['NBC', 'article'], per_publisher // 4)
    nbc_video = take(pools['NBC', 'video'], per_publisher * 3 // 4)
    by_length = defaultdict(list)
    for row in pools['NBC', 'article']:
        by_length[len(row[1].split())].append(row)
    nbc_swap = []
    for position, row in enumerate(nbc_video):
        length = len(row[1].split())
        for bucket in sorted(by_length, key=lambda candidate: (abs(candidate - length), candidate)):
            while by_length[bucket]:
                article = by_length[bucket].pop()
                if article[4] not in groups:
                    groups.add(article[4])
                    nbc_swap.append(article)
                    break
            if len(nbc_swap) > position:
                break
        else:
            raise ValueError('Insufficient distinct NBC article groups for the matched replacements')

    order = list(range(2 * per_publisher))
    rng.shuffle(order)
    control = fox + nbc_shared + nbc_video
    articles = fox + nbc_shared + nbc_swap
    return {'control': [control[i] for i in order], 'articles': [articles[i] for i in order]}


def article_rows(path):
    rows = []
    seen = set()
    for row in csv_rows(path, {'url', 'event_id'}):
        url, event = row['url'].strip(), row['event_id'].strip()
        label, text = publisher(url), clean_title(url)
        if not label or news_format(url) != 'article' or not event or not text:
            raise ValueError(f'Expected a publisher article and event_id in {path}: {url}')
        if text in seen:
            raise ValueError(f'Duplicate normalized title in {path}: {text}')
        seen.add(text)
        rows.append((url, text, label, event))
    counts = Counter(row[2] for row in rows)
    if not rows or counts['FoxNews'] != counts['NBC']:
        raise ValueError(f'{path} requires an equal, nonzero number of articles from each publisher')
    return rows


def signatures(text):
    words = text.split()
    yield ('bag', *sorted(words))
    for i in range(len(words) - 4):
        yield ('span', *words[i:i + 5])


def check_article_overlap(training_source, rows, dev=()):
    current = {key for _, text, _, _ in rows for key in signatures(text)}
    previous = {key for _, text, _, _ in dev for key in signatures(text)}
    if current & previous or {row[3] for row in rows} & {row[3] for row in dev}:
        raise ValueError('Article Dev and Audit share a title signature or event_id')
    for row in csv_rows(training_source, {'text'}):
        text = row['text'].replace('-', ' ')
        if any(sig in current for sig in signatures(text)):
            raise ValueError(f'Article cohort overlaps the frozen training corpus: {text}')
