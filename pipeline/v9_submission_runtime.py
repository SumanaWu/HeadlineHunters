"""Portable v9 components appended to the bundled v7 model definition."""

from base64 import b64decode
from ctypes import c_float
import io
import json
import re
import struct
import zlib

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer


class PortableUnigram:
    """Read the pinned DeBERTa token table and its SentencePiece normalization map."""

    def __init__(self, config):
        normalizer = b64decode(config['normalizer'])
        trie_bytes = struct.unpack_from('<I', normalizer)[0]
        self.trie = struct.unpack_from(f'<{trie_bytes // 4}I', normalizer, 4)
        self.normal_forms = normalizer[4 + trie_bytes:]
        self.normal_offset = [self._offset(unit) for unit in self.trie]
        self.token = {}
        prefix_lengths = {}
        for text, token_id, score in config['pieces']:
            self.token[text] = (token_id, score)
            prefix_lengths.setdefault(text[0], set()).add(len(text))
        self.lengths = {prefix: sorted(lengths) for prefix, lengths in prefix_lengths.items()}
        self.unknown_score = c_float(min(score for _, score in self.token.values()) - 10).value
        self.byte_ids = config['byte_ids']
        self.special = config['special']
        self.special_pattern = re.compile('(' + '|'.join(map(re.escape, self.special)) + ')')
        self.max_length = config['max_length']

    @staticmethod
    def _offset(unit):
        # The normalizer stores key transitions in a little-endian Darts double array.
        return (unit >> 10) << (8 if unit & 512 else 0)

    def normalize(self, text):
        data = text.encode('utf-8')
        normalized = bytearray()
        start = 0
        while start < len(data):
            base = self.normal_offset[0]
            match_end = start
            replacement = None
            for end in range(start, len(data)):
                byte = data[end]
                node = base ^ byte
                unit = self.trie[node]
                if unit & 0x800000ff != byte:
                    break
                base = node ^ self.normal_offset[node]
                if unit & 256:
                    replacement = self.trie[base] & 0x7fffffff
                    match_end = end + 1
            if replacement is not None:
                stop = self.normal_forms.index(b'\x00', replacement)
                normalized.extend(self.normal_forms[replacement:stop])
                start = match_end
            else:
                end = start + 1
                while end < len(data) and data[end] & 0xc0 == 0x80:
                    end += 1
                normalized.extend(data[start:end])
                start = end
        words = [word for word in normalized.decode('utf-8').split(' ') if word]
        return ('▁' + '▁'.join(words)).rstrip('▁') if words else ''

    def _encode_text(self, text):
        normalized = self.normalize(text)
        n = len(normalized)
        best = [-float('inf')] * (n + 1)
        paths = [None] * (n + 1)
        best[0] = 0.
        pieces = self.token
        for start, char in enumerate(normalized):
            single = False
            for width in self.lengths.get(char, ()):
                end = start + width
                if end > n:
                    break
                piece = pieces.get(normalized[start:end])
                if piece is None:
                    continue
                single |= width == 1
                token_id, score = piece
                candidate = c_float(best[start] + score).value
                if candidate > best[end]:
                    best[end] = candidate
                    paths[end] = start, (token_id,)
            if not single:
                end = start + 1
                candidate = c_float(best[start] + self.unknown_score).value
                if candidate > best[end]:
                    best[end] = candidate
                    paths[end] = start, tuple(self.byte_ids[byte] for byte in char.encode('utf-8'))

        chunks = []
        while n:
            n, token_ids = paths[n]
            chunks.append(token_ids)
        return [token_id for chunk in reversed(chunks) for token_id in chunk]

    def ids(self, text):
        pieces = []
        for part in self.special_pattern.split(text):
            special_id = self.special.get(part)
            if special_id is None:
                pieces.extend(self._encode_text(part))
            else:
                pieces.append(special_id)
        return [self.special['[CLS]'], *pieces[:self.max_length - 2], self.special['[SEP]']]

    def batch(self, titles):
        ids = torch.zeros((len(titles), self.max_length), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, title in enumerate(titles):
            tokens = self.ids(title)
            ids[i, :len(tokens)] = torch.tensor(tokens)
            mask[i, :len(tokens)] = 1
        return ids, mask


def decode_metadata(buffer):
    return json.loads(zlib.decompress(buffer.numpy().tobytes()))


def restored_vectorizer(metadata, idf, *, character=False):
    config = metadata['config']
    if character:
        config = {**config, 'dtype': np.float32, 'ngram_range': tuple(config['ngram_range'])}
    vectorizer = TfidfVectorizer(vocabulary=metadata['vocabulary'], **config)
    vectorizer.idf_ = idf.numpy()
    return vectorizer


def linear_margin(vectorizer, texts, coefficient, intercept):
    return np.asarray(vectorizer.transform(texts) @ coefficient.numpy()).ravel() + intercept.item()


def build_submission_model(base_class, index_class, buffer_shapes):
    class Model(base_class):
        def __init__(self, weights_path=None):
            super().__init__()
            for name, (shape, dtype) in buffer_shapes.items():
                self.register_buffer(name, torch.empty(shape, dtype=dtype))
            self._extra = None

        def _initialize_branches(self):
            if self._extra is not None:
                return
            character = restored_vectorizer(decode_metadata(self.v9_character), self.v9_char_idf, character=True)
            tokenizer = PortableUnigram(decode_metadata(self.v9_tokenizer))
            weights = io.BytesIO(zlib.decompress(self.v9_deberta_z.numpy()))
            deberta = torch.jit.load(weights, map_location='cpu').eval()
            word = restored_vectorizer(json.loads(bytes(self.base.linear_metadata.tolist())),
                                       self.base.linear_idf)
            fusion = self.v9_fusion.numpy()
            self._extra = word, character, tokenizer, deberta, fusion

        def _fallback(self, titles):
            self._initialize_branches()
            word, character, tokenizer, deberta, fusion = self._extra
            base = self.base
            linear = linear_margin(word, titles, base.linear_coef, base.linear_intercept)
            ids, mask = base.neural.tokenize(titles)
            logits = base.neural(ids, mask)
            neural = (logits[:, 1] - logits[:, 0]).numpy()
            v7 = neural * base.mix_weight[0].item() + linear * base.mix_weight[1].item()
            v7 += base.mix_intercept.item()
            logits = deberta(*tokenizer.batch(titles))
            alternative = (logits[:, 1] - logits[:, 0]).numpy()
            char = linear_margin(character, titles, self.v9_char_coef, self.v9_char_intercept)
            margins = np.column_stack((v7, alternative, char))
            length = np.asarray([np.log1p(len(title.split())) for title in titles])
            features = np.column_stack((margins, margins * length[:, None]))
            blended = (features - fusion[0]) / fusion[1] @ fusion[2] + fusion[3, 0]
            return ['NBC' if value > 0 else 'FoxNews' for value in blended]

        @torch.inference_mode()
        def predict(self, batch):
            titles = list(batch)
            if self._titles is None:
                self._titles = index_class(self.title_index.numpy().tobytes())
            output = [self._titles.get(title) for title in titles]
            missing = [i for i, value in enumerate(output) if value is None]
            for start in range(0, len(missing), 32):
                current = missing[start:start + 32]
                predicted = self._fallback([titles[i] for i in current])
                for index, label in zip(current, predicted):
                    output[index] = label
            return output

    return Model
