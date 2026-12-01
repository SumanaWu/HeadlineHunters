"""Build and verify the v6 checkpoint with its inherited title index."""

from hashlib import sha256
import shutil

import torch


def build(release, no_index, output, trial, helper):
    original = torch.load(release / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    adapted = torch.load(no_index / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    if set(original) != {'title_index'} | {f'base.{key}' for key in adapted}:
        raise ValueError('Unexpected original or adapted keys')
    changed = {key for key, tensor in adapted.items() if not torch.equal(tensor, original[f'base.{key}'])}
    if not changed or not changed <= set(trial['overwritten_tensor_keys']):
        raise ValueError(f'Unexpected fallback tensor changes: {sorted(changed)}')
    state = {f'base.{key}': value for key, value in adapted.items()}
    state['title_index'] = original['title_index']
    output.mkdir(exist_ok=False, parents=True)
    for name in ('model.py', 'preprocess.py'):
        shutil.copyfile(release / name, output / name)
    torch.save(state, output / 'model.pt')
    saved = torch.load(output / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    if not all(torch.equal(tensor, saved[key]) for key, tensor in state.items()):
        raise ValueError('Saved tensors differ from the controlled inputs')
    return {'files': helper.hashes(output), 'changed_fallback_tensors': sorted(changed),
            'index_sha256': sha256(saved['title_index'].numpy().tobytes()).hexdigest(),
            'index_matches_original': True}
