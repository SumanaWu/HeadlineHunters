"""Assemble the adapted classifier state for the v6 indexed export."""

import ast
from hashlib import file_digest
import json
import shutil

import torch


FILES = ('model.py', 'preprocess.py', 'model.pt')
TAIL_PREFIXES = {
    'layer.': 'neural.bert.encoder.layer.11.',
    'pooler.': 'neural.bert.pooler.',
    'classifier.': 'neural.classifier.',
}


def sha(path):
    with path.open('rb') as source:
        return file_digest(source, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def hashes(folder):
    return {name: sha(folder / name) for name in FILES}


def runtime(path):
    source = path.read_text(encoding='utf-8')
    tree = ast.parse(source)
    base = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'BaseModel')
    lines = source.splitlines()
    if not lines[0].startswith('INDEX_BYTES=') or lines[base.lineno - 1] != 'class BaseModel(nn.Module):':
        raise ValueError('Unexpected v5 runtime structure')
    lines[base.lineno - 1] = 'class Model(nn.Module):'
    return '\n'.join(lines[1:base.end_lineno]) + '\n\n\ndef get_model():\n    return Model()\n'


def pack(out, source, release, reference):
    tail_path = source / 'control_tail.pt'
    tail_sha = read_json(source / 'control_fit.json')['weights_sha256']
    if sha(tail_path) != tail_sha or hashes(release) != reference:
        raise ValueError('The authentic release or control tail has changed')
    original = torch.load(release / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    suffix = torch.load(tail_path, map_location='cpu', weights_only=True)
    state = {key.removeprefix('base.'): value for key, value in original.items() if key.startswith('base.')}
    if set(original) - {f'base.{key}' for key in state} != {'title_index'} or len(suffix) != 20:
        raise ValueError('Unexpected release or trained tail tensor keys')
    replaced = []
    for key, tensor in suffix.items():
        old_prefix = next((prefix for prefix in TAIL_PREFIXES if key.startswith(prefix)), None)
        if old_prefix is None:
            raise ValueError(f'Unexpected control tensor: {key}')
        target = TAIL_PREFIXES[old_prefix] + key.removeprefix(old_prefix)
        if target not in state or tensor.shape != state[target].shape or tensor.dtype != state[target].dtype:
            raise ValueError(f'Incompatible tensor: {target}')
        state[target] = tensor
        replaced.append(target)
    out.mkdir(exist_ok=False, parents=True)
    text = runtime(release / 'model.py')
    if 'CompactTitles' in text or 'title_index' in text:
        raise ValueError('The trial runtime references an index')
    (out / 'model.py').write_text(text, encoding='utf-8')
    shutil.copyfile(release / 'preprocess.py', out / 'preprocess.py')
    torch.save(state, out / 'model.pt')
    return tail_sha, sorted(replaced)
