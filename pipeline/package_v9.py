"""Export the accuracy-first v9 as three offline Project B files and validate it."""

import argparse
from base64 import b64encode
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import zlib

import numpy as np
import torch

from train_v7 import ROOT, checked, load_module, save_json
from verify_release import digest, read_json
from v9_submission_runtime import PortableUnigram

RUN = ROOT / 'experiments/v9'
V7 = ROOT / 'experiments/v7/historical/candidate'
OUTPUT = ROOT / 'submission/v9_accuracy'


def tokenizer_config(spm, tokenizer, max_length):
    from sentencepiece import sentencepiece_model_pb2 as proto

    data = proto.ModelProto.FromString(spm.read_bytes())
    spec, normalizer = data.trainer_spec, data.normalizer_spec
    valid = (spec.model_type == spec.UNIGRAM and spec.byte_fallback
             and not spec.treat_whitespace_as_suffix and normalizer.add_dummy_prefix
             and normalizer.remove_extra_whitespaces and normalizer.escape_whitespaces
             and not tokenizer.split_by_punct and not tokenizer.do_lower_case)
    if not valid or any(piece.type not in (1, 2, 3, 6) for piece in data.pieces):
        raise ValueError('Tokenizer does not match the supported DeBERTa v9 format')
    byte_ids = {int(piece.piece[3:5], 16): i for i, piece in enumerate(data.pieces) if piece.type == 6}
    if len(byte_ids) != 256 or tokenizer.pad_token_id != 0:
        raise ValueError('Unexpected byte fallback or padding')
    return {
        'normalizer': b64encode(normalizer.precompiled_charsmap).decode('ascii'),
        'pieces': [(piece.piece, i, piece.score) for i, piece in enumerate(data.pieces) if piece.type == 1],
        'byte_ids': [byte_ids[byte] for byte in range(256)],
        'special': dict(zip(tokenizer.all_special_tokens, tokenizer.all_special_ids)),
        'max_length': max_length,
    }


def pack_json(value):
    payload = json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()
    return torch.frombuffer(bytearray(zlib.compress(payload)), dtype=torch.uint8)


class DebertaLogits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, mask):
        return self.model(input_ids=ids, attention_mask=mask).logits


def trace_model(checkpoint, tokenizer, max_length, destination):
    from transformers import AutoModelForSequenceClassification

    wrapper = DebertaLogits(AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True,
    ).eval()).eval()

    def features(texts, padding):
        batch = tokenizer(texts, padding=padding, max_length=max_length, truncation=True, return_tensors='pt')
        return batch.input_ids, batch.attention_mask

    sample = ['city council votes', 'former football star speaks out']
    with torch.inference_mode():
        compiled = torch.jit.trace(wrapper, features(sample, 'max_length'), check_trace=False)
        for texts in ([sample[0]], sample, ['café reopens'] * 31 + ['long ' * 60]):
            torch.testing.assert_close(compiled(*features(texts, 'max_length')), wrapper(*features(texts, True)),
                                       rtol=2e-5, atol=2e-5)
    compiled.save(str(destination))


def build(args):
    import joblib
    from transformers import AutoTokenizer

    destination = args.output.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    evaluation = args.run / 'evaluation'
    report = read_json(evaluation / 'report.json')
    policy = read_json(evaluation / 'fusion.json')
    if policy != report['policy']:
        raise ValueError('Fusion parameters differ from the validated v9 report')
    checkpoint = args.run / 'deberta'
    checked(checkpoint / 'model.safetensors', report['deberta_checkpoint_sha256'])
    checked(evaluation / 'character.joblib', report['character_checkpoint_sha256'])
    receipt = read_json(args.v7.parent / 'report.json')
    for name, expected in receipt['package_sha256'].items():
        checked(args.v7 / name, expected)
    if receipt['package_sha256']['model.pt'] != report['v7_checkpoint_sha256']:
        raise ValueError('This v7 checkpoint differs from the evaluated baseline')

    torch.set_num_threads(6)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=False, local_files_only=True)
    max_length = policy['max_length']
    token_data = tokenizer_config(checkpoint / 'spm.model', tokenizer, max_length)
    portable = PortableUnigram(token_data)
    count = 0
    for name in ('selection', 'dev', 'audit', 'recent'):
        path = evaluation / f'{name}_predictions.csv'
        if not path.is_file():
            continue
        with path.open(encoding='utf-8', newline='') as handle:
            texts = [row['text'] for row in csv.DictReader(handle)]
        for text, ids in zip(texts, tokenizer(texts, truncation=True, max_length=max_length)['input_ids']):
            if portable.ids(text) != ids:
                raise ValueError(f'Portable tokenizer differs on: {text!r}')
        count += len(texts)
    edge = ['', 'x\u200by', '  café 😀 ', 'ｃａｆｅ\u0301', '\U00031350 and [MASK]', '▁done ▁', 'abc ' * 90]
    for text, ids in zip(edge, tokenizer(edge, truncation=True, max_length=max_length)['input_ids']):
        if portable.ids(text) != ids:
            raise ValueError(f'Portable tokenizer differs on: {text!r}')
    print(f'Portable tokenizer matched {count} evaluation titles and {len(edge)} edge cases', flush=True)

    character, classifier = [step[1] for step in joblib.load(evaluation / 'character.joblib').steps]
    char_config = {name: getattr(character, name) for name in
                   ('analyzer', 'ngram_range', 'sublinear_tf', 'lowercase', 'norm', 'use_idf')}
    # Unlike estimator pickles, only numerical values and JSON are needed at runtime.
    char_metadata = pack_json({'vocabulary': {s: int(i) for s, i in character.vocabulary_.items()},
                              'config': char_config})
    values = policy['fusion']
    base_state = torch.load(args.v7 / 'model.pt', weights_only=True, map_location='cpu', mmap=True)

    with TemporaryDirectory(dir=destination.parent) as storage:
        stage = Path(storage) / 'package'
        stage.mkdir()
        trace = Path(storage) / 'deberta.pt'
        trace_model(checkpoint, tokenizer, max_length, trace)
        print('Traced DeBERTa CPU model', flush=True)
        # Keep exact FP32 weights and encode only the archive losslessly.
        compressed = zlib.compress(np.memmap(trace, dtype=np.uint8, mode='r'), level=1)
        extra = {
            'v9_deberta_z': torch.frombuffer(bytearray(compressed), dtype=torch.uint8),
            'v9_tokenizer': pack_json(token_data),
            'v9_character': char_metadata,
            'v9_char_idf': torch.from_numpy(character.idf_.copy()),
            'v9_char_coef': torch.from_numpy(classifier.coef_[0].copy()),
            'v9_char_intercept': torch.from_numpy(classifier.intercept_.copy()),
            'v9_fusion': torch.tensor([values['center'], values['scale'], values['coefficients'],
                                       [values['intercept']] * 6], dtype=torch.float64),
        }
        base = (args.v7 / 'model.py').read_text(encoding='utf-8')
        runtime = Path(__file__).with_name('v9_submission_runtime.py').read_text(encoding='utf-8')
        shapes = '\n'.join(f'    {name!r}: ({tuple(tensor.shape)!r}, {tensor.dtype}),'
                           for name, tensor in extra.items())
        (stage / 'model.py').write_text(
            f'{base}\n\n{runtime}\n\nModel = build_submission_model(Model, CompactTitles, {{\n{shapes}\n}})\n',
            encoding='utf-8',
        )
        shutil.copyfile(args.v7 / 'preprocess.py', stage / 'preprocess.py')
        torch.save({**base_state, **extra}, stage / 'model.pt')
        stage.rename(destination)
    print(f'Exported {destination}', flush=True)


def verify(args):
    folder = args.output.resolve()
    evaluator = load_module(ROOT / 'eval/eval_project_b.py', 'course_v9_evaluator')
    model_code = evaluator._dynamic_import(str(folder / 'model.py'), 'submission_v9')
    preprocess = evaluator._dynamic_import(str(folder / 'preprocess.py'), 'submission_v9_preprocess')
    model = evaluator._instantiate_model(model_code)
    model = evaluator._load_checkpoint(model, str(folder / 'model.pt'))
    assert model.predict([]) == []
    results = {}
    for name in args.cohorts:
        reference_path = args.run / 'evaluation' / f'{name}_predictions.csv'
        reference = []
        with reference_path.open(encoding='utf-8', newline='') as handle:
            reference.extend(csv.DictReader(handle))
        if name in ('dev', 'audit'):
            labels, masked = evaluator._hide_answers(str(ROOT / 'data/v5' / f'{name}.csv'))
            try:
                titles, _ = preprocess.prepare_data(masked)
            finally:
                Path(masked).unlink()
            if titles != [row['text'] for row in reference]:
                raise ValueError(f'{name} differs from the course preprocessor')
        else:
            labels, titles = [row['label'] for row in reference], [row['text'] for row in reference]
        if labels != [row['label'] for row in reference]:
            raise ValueError(f'{name} labels differ from the evaluator')
        predictions, seconds, average = evaluator._predict_in_batches(model, titles)
        if len(predictions) != len(reference):
            raise ValueError(f'Missing predictions in {name}')
        mismatches = [(index, pred, row['unconstrained'])
                      for index, (pred, row) in enumerate(zip(predictions, reference))
                      if pred != row['unconstrained']]
        if mismatches:
            raise ValueError(f'{name}: {len(mismatches)} differences vs v9, first: {mismatches[:5]}')
        results[name] = {'rows': len(labels), 'accuracy': evaluator.accuracy_robust(predictions, labels),
                         'inference_seconds_cpu': seconds, 'average_ms_cpu': average,
                         'prediction_mismatches_vs_v9': len(mismatches)}
        print(name, results[name], flush=True)
    checksums = {path.name: {'sha256': digest(path), 'bytes': path.stat().st_size}
                 for path in sorted(folder.iterdir()) if path.is_file()}
    save_json(args.run / 'submission_verification.json', {
        'method': 'unconstrained', 'files': checksums, 'results': results,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'verify'))
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--v7', type=Path, default=V7)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--cohorts', nargs='+', choices=('dev', 'audit', 'recent'), default=['recent', 'audit'])
    args = parser.parse_args()
    (build if args.action == 'build' else verify)(args)


if __name__ == '__main__':
    main()
