"""Compare two representations of the same title with the frozen tiered model."""

from collections import Counter
import csv
import re

import torch

from train_v7 import BATCH_SIZE, ROOT, checked, compare, load_module, save_json
from v7_data import csv_rows
from verify_release import digest, read_json


RELEASE = ROOT / 'submission/v7_format_tiered'
INPUT = ROOT / 'experiments/v7_format_tiered'
OUTPUT = ROOT / 'experiments/v7_title_normalization'
SPLITS = ('calibration_holdout', 'audit', 'recent')
INITIALISMS = {
    ' '.join(word): word
    for word in ('us', 'uk', 'un', 'nbc', 'fbi', 'cia', 'cdc', 'nfl', 'nba', 'irs')
}
CONTRACTIONS = {
    word.replace("'", ' '): word
    for word in (
        "don't", "doesn't", "didn't", "can't", "won't", "isn't", "aren't",
        "wasn't", "weren't", "hasn't", "haven't", "hadn't", "couldn't",
        "wouldn't", "shouldn't",
    )
}
RULES = {'initialism': INITIALISMS, 'contraction': CONTRACTIONS}
REPLACEMENTS = INITIALISMS | CONTRACTIONS
PATTERN = re.compile(r'\b(?:' + '|'.join(
    re.escape(text) for text in sorted(REPLACEMENTS, key=len, reverse=True)
) + r')\b')


@torch.inference_mode()
def evaluate(model, index, path):
    source = list(csv_rows(path, {'url', 'text', 'label', 'group', 'candidate'}))
    rows = [tuple(row[key] for key in ('url', 'text', 'label', 'group')) for row in source]
    original = [row['candidate'] for row in source]
    alternate = original.copy()
    affected = []
    eligible = []
    for i, (_, title, _, _) in enumerate(rows):
        normalized = PATTERN.sub(lambda match: REPLACEMENTS[match[0]], title)
        if normalized == title:
            continue
        matches = {match[0] for match in PATTERN.finditer(title)}
        family = '+'.join(name for name, rules in RULES.items() if matches & rules.keys())
        indexed = index.get(title)
        if indexed is not None and indexed != original[i]:
            raise ValueError(f'Original index disagrees with stored prediction: {path}, row {i + 2}')
        affected.append((i, normalized, family, indexed is not None))
        if indexed is None:
            eligible.append((i, normalized))

    for offset in range(0, len(eligible), BATCH_SIZE):
        batch = eligible[offset:offset + BATCH_SIZE]
        titles = [rows[i][1] for i, _ in batch]
        reproduced = model._fallback(titles)
        if reproduced != [original[i] for i, _ in batch]:
            raise ValueError(f'Original fallback disagrees with stored predictions: {path}, batch {offset}')
        changes = model._fallback([title for _, title in batch])
        for (i, _), prediction in zip(batch, changes, strict=True):
            alternate[i] = prediction

    counts = {}
    with (OUTPUT / path.name).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('url', 'text', 'normalized', 'label', 'group', 'rule_family',
                         'indexed', 'original', 'alternate', 'outcome'))
        for i, normalized, family, indexed in affected:
            url, title, label, group = rows[i]
            outcome = 'unchanged'
            if original[i] != alternate[i]:
                outcome = 'corrected' if alternate[i] == label else 'new_error'
            key = 'index_hit' if indexed else outcome
            counts.setdefault(family, Counter())[key] += 1
            writer.writerow((url, title, normalized, label, group, family, indexed,
                             original[i], alternate[i], outcome))

    return {
        'input_sha256': digest(path),
        'matched': len(affected),
        'retained_index_hits': len(affected) - len(eligible),
        'rescored': len(eligible),
        'by_rule_family': counts,
        'original': compare(rows, original, original, None),
        'alternate': compare(rows, alternate, original, None),
    }


def main():
    OUTPUT.mkdir(exist_ok=True)
    manifest = read_json(INPUT / 'submission_verification.json')
    hashes = {name: checked(RELEASE / name, info['sha256'])
              for name, info in manifest['files'].items()}
    evaluator = load_module(ROOT / 'eval/eval_project_b.py', 'course_evaluator')
    module = evaluator._dynamic_import(str(RELEASE / 'model.py'), 'normalization_tiered')
    model = evaluator._load_checkpoint(evaluator._instantiate_model(module), str(RELEASE / 'model.pt'))
    index = module.CompactTitles(model.title_index.numpy().tobytes())
    report = {'release_sha256': hashes, 'rules': RULES, 'results': {}}
    for split in SPLITS:
        result = evaluate(model, index, INPUT / f'{split}_predictions.csv')
        report['results'][split] = result
        accuracy = result['alternate']['accuracy']
        net = result['alternate']['net_correct']
        print(f'{split}: {result["rescored"]} rescored, accuracy {accuracy:.4%}, net {net:+d}', flush=True)
    save_json(OUTPUT / 'report.json', report)


if __name__ == '__main__':
    main()
