"""Verify and export the fused-CLS model with padded tokens removed from dense layers."""

import argparse
from pathlib import Path
import platform
from random import Random
from shutil import copyfile
from statistics import median
from struct import unpack_from
from tempfile import TemporaryDirectory

import torch

from package_v7_fused_cls import OUTPUT as FUSED_RESULTS, PACKAGE as FUSED_PACKAGE
from package_v7_fused_cls import course_audit, reference_rows, verify
from probe_v7_early_exit import MIN_SPEEDUP
from probe_v7_function_words import DISAGREEMENT, RELEASE
from train_v7 import ROOT, checked, load_module, save_json
from verify_release import digest, read_json


OUTPUT = ROOT / 'experiments/v7_packed_tokens'
PACKAGE = ROOT / 'submission/v7_fox_to_nbc_packed_tokens'
MODES = ('original', 'fused_cls', 'packed')

PACKED_ATTENTION = '''class BertSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(768, 3 * 768)

    def forward(self, x, mask, positions, cls_only=False):
        batch, _, _, length = mask.shape
        packed = self.qkv(x)
        # SDPA takes padded batches. Fill its keys/values for actual tokens only.
        dense = packed.new_zeros((batch * length, 3 * 768))
        dense.index_copy_(0, positions, packed)
        query, key, value = (
            part.reshape(batch, length, 12, 64).transpose(1, 2)
            for part in dense.split(768, dim=-1)
        )
        if cls_only:
            query = query[:, :, :1]
        context = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, dropout_p=0.,
        )
        context = context.transpose(1, 2).reshape(-1, 768)
        return context if cls_only else context.index_select(0, positions)


'''

PACKED_RESIDUAL = '''class BertAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.self = BertSelfAttention()
        self.output = BertResidual(768)

    def forward(self, x, mask, positions, cls_positions=None):
        cls_only = cls_positions is not None
        residual = x.index_select(0, cls_positions) if cls_only else x
        return self.output(self.self(x, mask, positions, cls_only), residual)


'''

PACKED_ENCODER = '''class BertLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = BertAttention()
        self.intermediate = BertIntermediate()
        self.output = BertResidual(3072)

    def forward(self, x, mask, positions, cls_positions=None):
        x = self.attention(x, mask, positions, cls_positions)
        return self.output(self.intermediate(x), x)


class BertEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.ModuleList(BertLayer() for _ in range(12))

    def forward(self, x, mask):
        valid = mask.bool()
        positions = valid.flatten().nonzero(as_tuple=True)[0]
        counts = mask.sum(dim=1)
        cls_positions = counts.cumsum(dim=0) - counts
        hidden = x.flatten(0, 1).index_select(0, positions)
        attention_mask = valid[:, None, None, :]
        for layer in self.layer[:-1]:
            hidden = layer(hidden, attention_mask, positions)
        cls = self.layer[-1](hidden, attention_mask, positions, cls_positions)
        return cls.unsqueeze(1)


'''


def packed_source():
    source = (FUSED_PACKAGE / 'model.py').read_text(encoding='utf-8')
    for left, right, code in (
        ('BertSelfAttention', 'BertResidual', PACKED_ATTENTION),
        ('BertAttention', 'BertIntermediate', PACKED_RESIDUAL),
        ('BertLayer', 'BertPooler', PACKED_ENCODER),
    ):
        start = source.index(f'class {left}(')
        stop = source.index(f'class {right}(', start)
        source = source[:start] + code + source[stop:]
    return source


def benchmark(evaluator, models, rows):
    sample = [rows[i] for i in sorted(Random(197).sample(range(len(rows)), 1024))]
    texts = [r['text'] for r in sample]
    expected = [r['single_direction'] for r in sample]
    timings = {mode: [] for mode in MODES}
    changed = {mode: [] for mode in MODES}
    for model in models.values():
        model.predict(texts[:32])
    for start in range(len(MODES)):
        for mode in MODES[start:] + MODES[:start]:
            labels, seconds, _ = evaluator._predict_in_batches(models[mode], texts)
            mismatches = sum(p != e for p, e in zip(labels, expected, strict=True))
            timings[mode].append(seconds)
            changed[mode].append(mismatches)
            print(f'{mode}: {seconds:.3f}s, {mismatches} changed predictions', flush=True)
    medians = {mode: median(values) for mode, values in timings.items()}
    return {
        'sample_rows': len(sample), 'batch_size': 32, 'threads': torch.get_num_threads(),
        'seconds_per_trial': timings, 'median_seconds': medians,
        'median_ms_per_title': {mode: 1000 * medians[mode] / len(sample) for mode in MODES},
        'relative_reduction': {mode: 1 - medians[mode] / medians['original'] for mode in MODES},
        'relative_reduction_vs_fused_cls': 1 - medians['packed'] / medians['fused_cls'],
        'prediction_mismatches': changed,
    }


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    original = read_json(DISAGREEMENT / 'fox_to_nbc_submission_verification.json')
    fused = read_json(FUSED_RESULTS / 'submission_verification.json')
    for folder, receipt in ((RELEASE, original), (FUSED_PACKAGE, fused)):
        for name, item in receipt['files'].items():
            checked(folder / name, item['sha256'])
    release = read_json(ROOT / 'results/release_manifest.json')
    evaluator_path = ROOT / 'eval/eval_project_b.py'
    checked(evaluator_path, release['frozen_inputs']['eval/eval_project_b.py'])
    evaluator = load_module(evaluator_path, 'packed_course_evaluator')
    data, hashes = reference_rows()
    with TemporaryDirectory(dir=args.package.parent) as temporary:
        stage = Path(temporary) / 'package'
        stage.mkdir()
        source = stage / 'model.py'
        source.write_text(packed_source(), encoding='utf-8')
        copyfile(FUSED_PACKAGE / 'preprocess.py', stage / 'preprocess.py')
        preprocessor = evaluator._dynamic_import(str(stage / 'preprocess.py'), 'packed_preprocess')
        course_audit(evaluator, preprocessor, data['audit'])
        paths = {'original': RELEASE / 'model.py', 'fused_cls': FUSED_PACKAGE / 'model.py', 'packed': source}
        modules = {mode: evaluator._dynamic_import(str(path), f'packed_benchmark_{mode}')
                   for mode, path in paths.items()}
        original_state = torch.load(RELEASE / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
        fused_state = torch.load(FUSED_PACKAGE / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
        models = {}
        for mode, module in modules.items():
            model = evaluator._instantiate_model(module).eval()
            model.load_state_dict(original_state if mode == 'original' else fused_state, strict=True)
            models[mode] = model
        timing = benchmark(evaluator, models, data['audit'])
        print(f'Median reduction versus original: {timing["relative_reduction"]["packed"]:.2%}', flush=True)
        index = models['original']._titles
        indexed = []
        for i in Random(722).sample(range(index.entries), 256):
            left, right = unpack_from('<II', index.data, 4 + 4 * i)
            title = index.data[index.keys + left:index.keys + right].decode('utf-8')
            indexed.append((title, index.get(title)))
        fast_enough = timing['relative_reduction']['packed'] >= MIN_SPEEDUP
        sample_exact = all(not any(counts) for counts in timing['prediction_mismatches'].values())
        candidate = models.pop('packed')
        del models, model, original_state, fused_state, index
        if fast_enough and sample_exact:
            copyfile(FUSED_PACKAGE / 'model.pt', stage / 'model.pt')
            checked(stage / 'model.pt', fused['files']['model.pt']['sha256'])
            candidate = evaluator._load_checkpoint(evaluator._instantiate_model(modules['packed']),
                                                   str(stage / 'model.pt'))
        assert candidate.predict([]) == []
        results = verify(evaluator, candidate, data, indexed, args.output)
        # Also check output order with both exact title hits and classifier inputs in a batch.
        mixed = [(r['text'], r['single_direction']) for r in data['audit'][:128]]
        interleaved = [item for pair in zip(indexed[:128], mixed, strict=True) for item in pair]
        labels, _, _ = evaluator._predict_in_batches(candidate, [title for title, _ in interleaved])
        results['interleaved_hits_and_misses'] = {
            'rows': len(interleaved), 'changed_predictions': sum(
                label != reference for label, (_, reference) in zip(labels, interleaved, strict=True)
            ),
        }
        identical = sample_exact and all(not v['changed_predictions'] for v in results.values())
        package = None
        if fast_enough and identical:
            if args.package.exists():
                raise FileExistsError(args.package)
            package = {'directory': str(args.package.resolve()), 'files': {
                file.name: {'bytes': file.stat().st_size, 'sha256': digest(file)} for file in stage.iterdir()
            }}
            stage.rename(args.package)
        save_json(args.output / 'report.json', {
            'cpu': {'architecture': platform.machine(), 'os': platform.system(), 'torch': torch.__version__},
            'baseline_sha256': original['files']['model.pt']['sha256'],
            'fused_checkpoint_sha256': fused['files']['model.pt']['sha256'],
            'input_sha256': hashes, 'minimum_relative_reduction': MIN_SPEEDUP,
            'cpu_benchmark': timing, 'verification': results, 'identical': identical, 'package': package,
        })
        print(f'Exact labels: {identical}; packaged: {bool(package)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--package', type=Path, default=PACKAGE)
    run(parser.parse_args())
