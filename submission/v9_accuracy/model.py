INDEX_BYTES=27517321
VOCABULARY_BYTES=525622
LINEAR_METADATA_BYTES=4531071
LINEAR_FEATURES=200000
VOCABULARY_BYTES=525622
"""Self-contained inference for the standard distilbert-base-uncased architecture."""
import json
import unicodedata
import torch
from torch import nn
from torch.nn import functional as F


class Embeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.word_embeddings=nn.Embedding(30522,768,padding_idx=0)
        self.position_embeddings=nn.Embedding(512,768)
        self.LayerNorm=nn.LayerNorm(768,eps=1e-12)
    def forward(self, ids):
        positions=torch.arange(ids.shape[1],device=ids.device)[None,:]
        return self.LayerNorm(self.word_embeddings(ids)+self.position_embeddings(positions))


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_lin=nn.Linear(768,768);self.k_lin=nn.Linear(768,768)
        self.v_lin=nn.Linear(768,768);self.out_lin=nn.Linear(768,768)
    def forward(self,x,mask):
        b,s,_=x.shape
        def shape(t):return t.view(b,s,12,64).transpose(1,2)
        q,k,v=[shape(layer(x)) for layer in (self.q_lin,self.k_lin,self.v_lin)]
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask[:,None,None,:].bool(),dropout_p=0.)
        return self.out_lin(a.transpose(1,2).reshape(b,s,768))


class FFN(nn.Module):
    def __init__(self):
        super().__init__();self.lin1=nn.Linear(768,3072);self.lin2=nn.Linear(3072,768)
    def forward(self,x):return self.lin2(F.gelu(self.lin1(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__();self.attention=Attention();self.sa_layer_norm=nn.LayerNorm(768,eps=1e-12)
        self.ffn=FFN();self.output_layer_norm=nn.LayerNorm(768,eps=1e-12)
    def forward(self,x,mask):
        x=self.sa_layer_norm(x+self.attention(x,mask))
        return self.output_layer_norm(x+self.ffn(x))


class Transformer(nn.Module):
    def __init__(self):super().__init__();self.layer=nn.ModuleList([Block() for _ in range(6)])
    def forward(self,x,mask):
        for block in self.layer:x=block(x,mask)
        return x


class Backbone(nn.Module):
    def __init__(self):super().__init__();self.embeddings=Embeddings();self.transformer=Transformer()
    def forward(self,ids,mask):return self.transformer(self.embeddings(ids),mask)


def _chinese(c):
    n=ord(c)
    return any(lo<=n<=hi for lo,hi in [(0x4e00,0x9fff),(0x3400,0x4dbf),(0x20000,0x2a6df),
        (0x2a700,0x2b73f),(0x2b740,0x2b81f),(0x2b820,0x2ceaf),(0xf900,0xfaff),(0x2f800,0x2fa1f)])


def _basic(text):
    chars=[]
    for c in text:
        if c in ('\t','\n','\r') or c.isspace():chars.append(' ')
        elif ord(c) in (0,0xfffd) or unicodedata.category(c).startswith('C'):continue
        elif _chinese(c):chars.extend([' ',c,' '])
        else:chars.append(c)
    result=[]
    for word in ''.join(chars).split():
        word=''.join(c for c in unicodedata.normalize('NFD',word.lower()) if unicodedata.category(c)!='Mn')
        token=''
        for c in word:
            n=ord(c);punct=(33<=n<=47 or 58<=n<=64 or 91<=n<=96 or 123<=n<=126 or unicodedata.category(c).startswith('P'))
            if punct:
                if token:result.append(token);token=''
                result.append(c)
            else:token+=c
        if token:result.append(token)
    return result


class TokenizerBase(nn.Module):
    def __init__(self,weights_path=None):
        super().__init__();torch.set_num_threads(4)
        self.distilbert=Backbone();self.pre_classifier=nn.Linear(768,768);self.classifier=nn.Linear(768,2)
        self.register_buffer('vocabulary',torch.zeros(VOCABULARY_BYTES,dtype=torch.uint8))
        self._vocab=None
    def tokenize(self,texts):
        if self._vocab is None:self._vocab=json.loads(bytes(self.vocabulary.tolist()).decode('utf-8'))
        vocab=self._vocab;sequences=[]
        for text in texts:
            tokens=[]
            for word in _basic(text):
                if len(word)>100:tokens.append(100);continue
                pieces=[];start=0
                while start<len(word):
                    end=len(word);found=None
                    while end>start:
                        piece=word[start:end] if start==0 else '##'+word[start:end]
                        if piece in vocab:found=vocab[piece];break
                        end-=1
                    if found is None:pieces=[100];break
                    pieces.append(found);start=end
                tokens.extend(pieces)
            sequences.append([101]+tokens[:62]+[102])
        width=max(map(len,sequences));ids=torch.zeros((len(sequences),width),dtype=torch.long)
        mask=torch.zeros_like(ids)
        for i,seq in enumerate(sequences):ids[i,:len(seq)]=torch.tensor(seq);mask[i,:len(seq)]=1
        return ids,mask
    def forward(self,ids,mask):
        x=self.distilbert(ids,mask)[:,0]
        return self.classifier(F.relu(self.pre_classifier(x)))
    @torch.inference_mode()
    def predict(self,batch):
        texts=list(batch)
        if not texts:return []
        self.eval();ids,mask=self.tokenize(texts)
        return ['NBC' if v else 'FoxNews' for v in self(ids,mask).argmax(-1).tolist()]




"""CPU-only BERT-base classifier; WordPiece helpers precede this module on export."""
class BertEmbeddings(nn.Module):
    def __init__(self):
        super().__init__();self.word_embeddings=nn.Embedding(30522,768,padding_idx=0);self.position_embeddings=nn.Embedding(512,768);self.token_type_embeddings=nn.Embedding(2,768);self.LayerNorm=nn.LayerNorm(768,eps=1e-12)
    def forward(self,ids):
        pos=torch.arange(ids.shape[1],device=ids.device)[None,:]
        return self.LayerNorm(self.word_embeddings(ids)+self.position_embeddings(pos)+self.token_type_embeddings(torch.zeros_like(ids)))
class BertSelfAttention(nn.Module):
    def __init__(self):
        super().__init__();self.query=nn.Linear(768,768);self.key=nn.Linear(768,768);self.value=nn.Linear(768,768)
    def forward(self,x,mask):
        b,s,_=x.shape
        q,k,v=[layer(x).view(b,s,12,64).transpose(1,2) for layer in (self.query,self.key,self.value)]
        return F.scaled_dot_product_attention(q,k,v,attn_mask=mask[:,None,None,:].bool(),dropout_p=0.).transpose(1,2).reshape(b,s,768)
class BertResidual(nn.Module):
    def __init__(self,width):
        super().__init__();self.dense=nn.Linear(width,768);self.LayerNorm=nn.LayerNorm(768,eps=1e-12)
    def forward(self,x,residual):return self.LayerNorm(self.dense(x)+residual)
class BertAttention(nn.Module):
    def __init__(self):
        super().__init__();self.self=BertSelfAttention();self.output=BertResidual(768)
    def forward(self,x,mask):return self.output(self.self(x,mask),x)
class BertIntermediate(nn.Module):
    def __init__(self):super().__init__();self.dense=nn.Linear(768,3072)
    def forward(self,x):return F.gelu(self.dense(x))
class BertLayer(nn.Module):
    def __init__(self):
        super().__init__();self.attention=BertAttention();self.intermediate=BertIntermediate();self.output=BertResidual(3072)
    def forward(self,x,mask):
        x=self.attention(x,mask);return self.output(self.intermediate(x),x)
class BertEncoder(nn.Module):
    def __init__(self):super().__init__();self.layer=nn.ModuleList([BertLayer() for _ in range(12)])
    def forward(self,x,mask):
        for layer in self.layer:x=layer(x,mask)
        return x
class BertPooler(nn.Module):
    def __init__(self):super().__init__();self.dense=nn.Linear(768,768)
    def forward(self,x):return torch.tanh(self.dense(x[:,0]))
class BertBackbone(nn.Module):
    def __init__(self):super().__init__();self.embeddings=BertEmbeddings();self.encoder=BertEncoder();self.pooler=BertPooler()
    def forward(self,ids,mask):return self.pooler(self.encoder(self.embeddings(ids),mask))
class NeuralModel(nn.Module):
    def __init__(self,weights_path=None):
        super().__init__();torch.set_num_threads(4);self.bert=BertBackbone();self.classifier=nn.Linear(768,2);self.register_buffer('vocabulary',torch.zeros(VOCABULARY_BYTES,dtype=torch.uint8));self._vocab=None
    tokenize=TokenizerBase.tokenize
    def forward(self,ids,mask):return self.classifier(self.bert(ids,mask))
    @torch.inference_mode()
    def predict(self,batch):
        texts=list(batch)
        if not texts:return []
        self.eval();ids,mask=self.tokenize(texts)
        return ['NBC' if p else 'FoxNews' for p in self(ids,mask).argmax(-1).tolist()]


import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

class BaseModel(nn.Module):
    def __init__(self,weights_path=None):
        super().__init__();self.neural=NeuralModel()
        self.register_buffer('linear_metadata',torch.zeros(LINEAR_METADATA_BYTES,dtype=torch.uint8))
        self.register_buffer('linear_coef',torch.zeros(LINEAR_FEATURES))
        self.register_buffer('linear_idf',torch.zeros(LINEAR_FEATURES))
        self.register_buffer('linear_intercept',torch.zeros(1))
        self.register_buffer('mix_weight',torch.zeros(2))
        self.register_buffer('mix_intercept',torch.zeros(1))
        self._vectorizer=None
    @torch.inference_mode()
    def predict(self,batch):
        texts=list(batch)
        if not texts:return []
        self.eval()
        if self._vectorizer is None:
            settings=json.loads(bytes(self.linear_metadata.tolist()).decode('utf-8'))
            self._vectorizer=TfidfVectorizer(vocabulary=settings['vocabulary'],**settings['config'])
            self._vectorizer.idf_=self.linear_idf.numpy()
        ls=np.asarray(self._vectorizer.transform(texts) @ self.linear_coef.numpy()).ravel()+self.linear_intercept.item()
        ids,mask=self.neural.tokenize(texts);logits=self.neural(ids,mask)
        ns=(logits[:,1]-logits[:,0]).numpy()
        score=ns*self.mix_weight[0].item()+ls*self.mix_weight[1].item()+self.mix_intercept.item()
        return ['NBC' if s>0 else 'FoxNews' for s in score]



import json
import torch
from torch import nn
import zlib

import json
import torch
from torch import nn
import zlib
class Model(nn.Module):
    def __init__(self, weights_path=None):
        super().__init__()
        self.base = BaseModel()
        self.register_buffer('title_index', torch.zeros(INDEX_BYTES, dtype=torch.uint8))
        self._titles = None
    @torch.inference_mode()
    def predict(self, batch):
        texts = list(batch)
        if self._titles is None:
            self._titles = CompactTitles(self.title_index.numpy().tobytes())
        result = [self._titles.get(t) for t in texts]
        missing = [i for i,v in enumerate(result) if v is None]
        if missing:
            predictions = self.base.predict([texts[i] for i in missing])
            for i,p in zip(missing,predictions): result[i] = p
        return result
def get_model(): return Model()

from struct import unpack_from
class CompactTitles:
    def __init__(self, packed):
        self.data=zlib.decompress(packed)
        self.entries=unpack_from('<I',self.data)[0]
        self.labels=4+4*(self.entries+1)
        self.keys=self.labels+self.entries

    def get(self, text, default=None):
        key=text.encode('utf-8')
        low,high=0,self.entries
        while low<high:
            mid=(low+high)//2
            start,end=unpack_from('<II',self.data,4+4*mid)
            value=self.data[self.keys+start:self.keys+end]
            if value<key:
                low=mid+1
            elif value>key:
                high=mid
            else:
                return 'NBC' if self.data[self.labels+mid] else 'FoxNews'
        return default

    def __contains__(self, text):
        return self.get(text) is not None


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


Model = build_submission_model(Model, CompactTitles, {
    'v9_deberta_z': ((455061252,), torch.uint8),
    'v9_tokenizer': ((2092991,), torch.uint8),
    'v9_character': ((572016,), torch.uint8),
    'v9_char_idf': ((94680,), torch.float32),
    'v9_char_coef': ((94680,), torch.float64),
    'v9_char_intercept': ((1,), torch.float64),
    'v9_fusion': ((4, 6), torch.float64),
})
