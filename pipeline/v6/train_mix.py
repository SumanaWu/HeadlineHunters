"""Run the matched-budget v5 A publisher/format intervention with the frozen fusion."""

import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
import shutil
import sys
import time
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn
from torch.nn import functional as F

from prepare_mix import CHECKPOINT, SEED, register, stage


ROWS = 16384
BATCH = 32
LR = 2e-5
ARMS = ('control', 'treatment')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_release(repo, prep):
    package = repo / 'submission/v5_release'
    return prep.checked({k: package / k for k in CHECKPOINT}, read_json(package / 'provenance.json')['sha256'])


def time_guard(args):
    if time.time() > args.deadline - 90:
        raise TimeoutError('Experiment deadline leaves 90 seconds for recording results')


class Tail(nn.Module):
    """Evaluate the final v5 BERT block at CLS, with all active rows as keys and values."""

    def __init__(self, neural):
        super().__init__()
        self.layer = deepcopy(neural.bert.encoder.layer[-1])
        self.pooler = deepcopy(neural.bert.pooler)
        self.classifier = deepcopy(neural.classifier)

    def forward(self, hidden, mask):
        n, width, _ = hidden.shape
        attention = self.layer.attention
        transformer = attention.self
        cls = hidden[:, :1]
        q = transformer.query(cls).view(n, 1, 12, 64).transpose(1, 2)
        k = transformer.key(hidden).view(n, width, 12, 64).transpose(1, 2)
        v = transformer.value(hidden).view(n, width, 12, 64).transpose(1, 2)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :].bool(), dropout_p=0.)
        attended = attention.output(context.transpose(1, 2).reshape(n, 1, 768), cls)
        final = self.layer.output(self.layer.intermediate(attended), attended)
        logits = self.classifier(self.pooler(final))
        return logits[:, 1] - logits[:, 0]


def prefix(neural, inputs, device):
    ids, mask = (t.to(device) for t in neural.tokenize(inputs))
    h = neural.bert.embeddings(ids)
    for layer in neural.bert.encoder.layer[:-1]:
        h = layer(h, mask)
    return h, mask


@torch.no_grad()
def encode(args, model, rows, initial, device):
    started = time.monotonic()
    neural = model.base.neural
    initial.to(device).eval()
    cache, max_delta = [], 0.
    size = 64 if device == 'mps' else BATCH
    for i in range(0, len(rows), size):
        time_guard(args)
        h, m = prefix(neural, [r['title'] for r in rows[i:i + size]], device)
        if i == 0:
            native = neural.classifier(neural.bert.pooler(neural.bert.encoder.layer[-1](h, m)))
            logits = native[:, 1] - native[:, 0]
            equivalent = initial(h, m)
            torch.testing.assert_close(logits, equivalent, atol=5e-4, rtol=1e-4)
            if bool(((logits > 0) != (equivalent > 0)).any()):
                raise ValueError('Initial CLS check changed prediction signs')
            max_delta = float((logits - equivalent).abs().max().cpu())
            rate = time.monotonic() - started
            if rate * len(rows) / len(h) > args.deadline - time.time() - 270:
                raise TimeoutError('Pilot prefix throughput would consume the remaining budget')
        lengths = m.sum(1).tolist()
        h = h.cpu().to(torch.float16)
        cache.extend(h[j, :length].clone() for j, length in enumerate(lengths))
    initial.cpu()
    return cache, {'device': device, 'rows': len(cache), 'seconds': time.monotonic() - started,
                   'cache_storage': 'active tokens only, float16, in-memory', 'cls_max_abs_margin_error': max_delta}


def fit(args, prep, initial, cache, rows, arm):
    started = time.monotonic()
    torch.manual_seed(SEED)
    module = deepcopy(initial).train()
    opt = torch.optim.AdamW(module.parameters(), lr=LR, weight_decay=.01)
    indices = np.array([i for i, r in enumerate(rows) if r['membership'] in ('shared', arm)])
    if len(indices) != ROWS or len(cache) != len(rows):
        raise ValueError('Training row count differs from the locked budget')
    values = np.random.default_rng(SEED).permutation(indices)
    losses = []
    for i in range(0, len(values), BATCH):
        time_guard(args)
        order = values[i:i + BATCH]
        lenses = [cache[idx].shape[0] for idx in order]
        h = torch.zeros((len(order), max(lenses), 768), dtype=torch.float32)
        m = torch.zeros(h.shape[:2], dtype=torch.bool)
        for j, (idx, length) in enumerate(zip(order, lenses)):
            h[j, :length] = cache[idx]
            m[j, :length] = True
        target = torch.tensor([float(rows[idx]['label'] == 'NBC') for idx in order])
        loss = F.binary_cross_entropy_with_logits(module(h, m), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(module.parameters(), 1.)
        if not torch.isfinite(loss) or not torch.isfinite(norm):
            raise FloatingPointError(f'Nonfinite optimization in {arm}')
        opt.step()
        losses.append(float(loss.detach()))
    name = args.output / f'{arm}_tail.pt'
    torch.save(module.state_dict(), name)
    for p in module.parameters():
        p.requires_grad_(False)
    module.eval()
    prep.receipt(args.output / f'{arm}_fit.json', {'seconds': time.monotonic() - started,
                 'steps': len(losses), 'device': 'cpu', 'loss': losses, 'weights_sha256': prep.digest(name)})
    print('Fit', arm, len(losses), round(time.monotonic() - started, 2), flush=True)
    return module


def official_rows(path, args, prep, official, package, groups):
    with TemporaryDirectory() as temporary:
        hidden_input = Path(temporary) / 'source.csv'
        rows = list(prep.read(path))
        with hidden_input.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['url'])
            writer.writerows([r['url']] for r in rows)
        labels, masked = official._hide_answers(str(hidden_input))
        pre = official._dynamic_import(str(package / 'preprocess.py'), 'v6_a_mix_course_prep')
        try:
            texts, _ = pre.prepare_data(masked)
        finally:
            Path(masked).unlink()
    if labels != [r['label'] for r in rows] or texts != [r['text'].replace('-', ' ') for r in rows]:
        raise ValueError('A source rows differ after the course input contract')
    if len(groups) != len(labels):
        raise ValueError('A group manifest length differs')
    return [dict(title=t, label=y, group=g, length=prep.length_band(t),
                 format=prep.article_format(r['url'], t, r['sitemap_type'].lower()))
            for t, y, g, r in zip(texts, labels, groups, rows)]


def archived_v5(args, prep, name, rows):
    if name == 'article_probe':
        return None
    cache = args.repo / 'experiments/v6_next/inputs/replay'
    receipt = read_json(cache / 'results.json')['cohorts'][f'v5_{name}']
    path = cache / f'v5_{name}_predictions.csv'
    if prep.digest(path) != receipt['prediction_csv_sha256']:
        raise ValueError(f'Cached v5 {name} predictions changed')
    decisions = list(prep.read(path))
    if [r['gold'] for r in decisions] != [r['label'] for r in rows] or any(r['v5_full_index_label'] for r in decisions):
        raise ValueError(f'Cached v5 {name} labels, ordering, or index use differ')
    return np.array([int(r['v5_full'] == 'NBC') for r in decisions])


@torch.no_grad()
def score(args, prep, model, baseline, arms, rows, name, device):
    from fit_sparse import measure, paired

    began = time.monotonic()
    base = model.base
    cached = archived_v5(args, prep, name, rows)
    texts = [r['title'] for r in rows]
    actual = np.array([int(r['label'] == 'NBC') for r in rows])
    groups = np.array([r['group'] for r in rows], dtype=np.int64)
    hits = sum(model._titles.get(text) is not None for text in texts)
    if name != 'article_probe' and hits:
        raise ValueError('A versioned Dev or Audit title unexpectedly hit the release index')
    meta = json.loads(bytes(base.linear_metadata.tolist()).decode('utf-8'))
    word = TfidfVectorizer(vocabulary=meta['vocabulary'], **meta['config'])
    word.idf_ = base.linear_idf.numpy()
    svm = np.asarray(word.transform(texts) @ base.linear_coef.numpy()).ravel() + base.linear_intercept.item()
    margins = {k: np.empty(len(texts), dtype=np.float32) for k in ('v5', *ARMS)}
    size = 64 if device == 'mps' else BATCH
    for i in range(0, len(texts), size):
        time_guard(args)
        j = min(i + size, len(texts))
        h, mask = prefix(base.neural, texts[i:j], device)
        for key, tail in [('v5', baseline), *arms.items()]:
            neural = tail(h, mask).cpu().numpy()
            margins[key][i:j] = neural * base.mix_weight[0].item() + svm[i:j] * base.mix_weight[1].item() + base.mix_intercept.item()
    decisions = {k: (v > 0).astype(np.int8) for k, v in margins.items()}
    drift = int((decisions['v5'] != cached).sum()) if cached is not None else None
    if cached is not None:
        decisions['v5'] = cached
    results = {'rows': len(rows), 'scope': 'historical v5 held-out' if cached is not None else 'A-internal exploratory probe',
               'index_hits_in_frozen_v5': hits, 'computed_v5_vs_archive_label_differences': drift,
               'seconds_shared_fp32_prefix_and_three_tails': time.monotonic() - began,
               'models': {k: measure(actual, v) for k, v in decisions.items()}}
    for new, reference in [('control', 'v5'), ('treatment', 'v5'), ('treatment', 'control')]:
        results[f'{new}_vs_{reference}'] = paired(actual, decisions[reference], decisions[new], groups)
    for dimension in ('format', 'length'):
        values = np.array([r[dimension] for r in rows])
        results[f'by_{dimension}'] = {key: {n: measure(actual[values == key], v[values == key])
                                           for n, v in decisions.items()} for key in sorted(set(values))}
    dest = args.output / f'{name}_predictions.csv'
    with dest.open('w', newline='', encoding='utf-8') as stream:
        w = csv.writer(stream)
        w.writerow(('row', 'group', 'label', 'format', 'length', 'v5', *ARMS, *(f'{k}_margin' for k in margins)))
        w.writerows((i + 1, r['group'], r['label'], r['format'], r['length'],
                     *(prep.LABELS[decisions[k][i]] for k in ('v5', *ARMS)), *(v[i] for v in margins.values()))
                    for i, r in enumerate(rows))
    results['predictions_sha256'] = prep.digest(dest)
    print('Score', name, {k: round(row['accuracy'] * 100, 2) for k, row in results['models'].items()}, flush=True)
    return results


def experiment(args, prep):
    time_guard(args)
    state = verify_release(args.repo, prep)
    lock = stage(args, prep, read_json, state)
    path = args.output / 'a_mix_selection.csv'
    groups_path = args.output / 'a_eval_groups.json'
    if prep.digest(path) != lock['selection_sha256'] or prep.digest(groups_path) != lock['a_eval_groups_sha256']:
        raise ValueError('Locked selections changed')
    selection = list(prep.read(path))
    training = [r for r in selection if r['membership'] != 'article_probe']
    probe = [r for r in selection if r['membership'] == 'article_probe']
    package = args.repo / 'submission/v5_release'
    official = prep.module('v6_a_mix_course', args.repo / 'Final Proj B/eval_project_b.py')
    code = official._dynamic_import(str(package / 'model.py'), 'v6_a_mix_v5')
    model = official._instantiate_model(code).eval()
    model.load_state_dict(torch.load(package / 'model.pt', map_location='cpu', weights_only=True, mmap=True), strict=True)
    model.predict([])
    initial = Tail(model.base.neural).eval()
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print('Frozen prefix device', device, flush=True)
    model.base.neural.to(device)
    cache, profile = encode(args, model, training, initial, device)
    prep.receipt(args.output / 'prefix.json', profile)
    arms = {k: fit(args, prep, initial, cache, training, k) for k in ARMS}
    del cache
    initial.to(device).eval()
    for arm in arms.values():
        arm.to(device).eval()
    groups = read_json(groups_path)
    outcomes = {}
    for role in ('dev', 'article_probe', 'audit'):
        rows = probe if role == 'article_probe' else official_rows(args.repo / 'experiments/v6/data/a' / f'{role}.csv',
                                                                 args, prep, official, package, groups[role])
        outcomes[role] = score(args, prep, model, initial, arms, rows, role, device)
        prep.receipt(args.output / 'comparison.json', {'cohorts': outcomes, 'status': 'partial'})
    history = ('dev', 'audit')
    rules = {'positive_ordinary_treatment_gain_0_50_pp': outcomes['article_probe']['treatment_vs_control']['delta_pp'] >= .5
             and outcomes['article_probe']['treatment_vs_control']['group_bootstrap95_pp'][0] > 0,
             'no_more_than_0_50_pp_historical_overall_loss': all(outcomes[k]['treatment_vs_v5']['delta_pp'] >= -.5 for k in history),
             'no_more_than_0_50_pp_historical_publisher_recall_loss': all(
                 outcomes[k]['models']['treatment']['labels'][outlet]['recall'] + .005 + 1e-12 >=
                 outcomes[k]['models']['v5']['labels'][outlet]['recall'] for k in history for outlet in prep.LABELS),
             'historical_dev_minimum_gain_0_50_pp': outcomes['dev']['treatment_vs_v5']['delta_pp'] >= .5 and
             outcomes['dev']['treatment_vs_v5']['group_bootstrap95_pp'][0] > 0,
             'fresh_independent_article_holdout': False}
    current = verify_release(args.repo, prep)
    if current != state:
        raise ValueError('Frozen v5 changed')
    prep.receipt(args.output / 'comparison.json', {'status': 'complete', 'device': device, 'cohorts': outcomes,
                 'guards': rules, 'advances_to_fresh_article_review': all(value for key, value in rules.items()
                 if key != 'fresh_independent_article_holdout'), 'advanced_to_deployment': False,
                 'frozen_release_before_and_after': current})
    print('Decision', rules, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deadline', type=float, required=True)
    args = parser.parse_args()
    time_guard(args)
    prep = register(args.repo)
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ('train_mix.py', 'prepare_mix.py'):
        shutil.copyfile(Path(__file__).parent / name, args.output / name)
    begin = time.monotonic()
    result = {'status': 'complete'}
    try:
        experiment(args, prep)
    except Exception as error:
        result = {'status': 'failed', 'error': str(error)}
        raise
    finally:
        prep.receipt(args.output / 'run.json', {**result, 'seconds': time.monotonic() - begin,
                     'train_rows_per_arm': ROWS, 'batch_size': BATCH, 'seed': SEED, 'learning_rate': LR,
                     'deadline_unix': args.deadline})


if __name__ == '__main__':
    main()
