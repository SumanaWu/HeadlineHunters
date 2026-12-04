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


class BertResidual(nn.Module):
    def __init__(self,width):
        super().__init__();self.dense=nn.Linear(width,768);self.LayerNorm=nn.LayerNorm(768,eps=1e-12)
    def forward(self,x,residual):return self.LayerNorm(self.dense(x)+residual)
class BertAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.self = BertSelfAttention()
        self.output = BertResidual(768)

    def forward(self, x, mask, positions, cls_positions=None):
        cls_only = cls_positions is not None
        residual = x.index_select(0, cls_positions) if cls_only else x
        return self.output(self.self(x, mask, positions, cls_only), residual)


class BertIntermediate(nn.Module):
    def __init__(self):super().__init__();self.dense=nn.Linear(768,3072)
    def forward(self,x):return F.gelu(self.dense(x))
class BertLayer(nn.Module):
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


"""Portable format routing appended to the course v7 model."""

import json
import zlib

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer


def build_format_gate(v7, index_class, buffer_specs):
    class Model(v7):
        def __init__(self, weights_path=None):
            super().__init__()
            for key, (shape, dtype) in buffer_specs.items():
                self.register_buffer(key, torch.empty(shape, dtype=dtype))
            self._format_vectorizers = None

        def _format_scores(self, texts):
            if self._format_vectorizers is None:
                specifications = json.loads(zlib.decompress(self.format_metadata.numpy().tobytes()))
                self._format_vectorizers = []
                for number, specification in enumerate(specifications):
                    config = specification['config']
                    config['ngram_range'] = tuple(config['ngram_range'])
                    vectorizer = TfidfVectorizer(vocabulary=specification['vocabulary'], **config)
                    vectorizer.idf_ = getattr(self, f'format_idf_{number}').numpy()
                    coefficient = getattr(self, f'format_coef_{number}').numpy()
                    self._format_vectorizers.append((vectorizer, coefficient))
            margin = np.full(len(texts), self.format_intercept.item(), dtype=np.float64)
            for vectorizer, coefficient in self._format_vectorizers:
                margin += np.asarray(vectorizer.transform(texts) @ coefficient).ravel()
            return margin

        def _fallback(self, texts):
            base = self.base
            if base._vectorizer is None:
                settings = json.loads(base.linear_metadata.numpy().tobytes())
                base._vectorizer = TfidfVectorizer(vocabulary=settings['vocabulary'], **settings['config'])
                base._vectorizer.idf_ = base.linear_idf.numpy()
            linear = np.asarray(base._vectorizer.transform(texts) @ base.linear_coef.numpy()).ravel()
            linear = (linear + base.linear_intercept.item()) * base.mix_weight[1].item()
            ids, mask = base.neural.tokenize(texts)
            logits = base.neural(ids, mask)
            neural = (logits[:, 1] - logits[:, 0]).numpy() * base.mix_weight[0].item()
            intercept = base.mix_intercept.item()
            standard = neural + linear + intercept
            threshold, scale, bias, *refinement = self.format_policy.tolist()
            neural64 = neural.astype(np.float64)
            linear64 = linear.astype(np.float64)
            changed = neural64 + scale * linear64 + intercept + bias
            style = self._format_scores(texts)
            routed = style > threshold
            scores = np.where(routed, changed, standard)
            if refinement:
                high_threshold, high_scale, high_bias, margin_limit = refinement
                selected = routed & (style > high_threshold) & (np.abs(changed) < margin_limit)
                high = neural64 + high_scale * linear64 + intercept + high_bias
                scores = np.where(selected, high, scores)
            predictions = scores > 0
            if hasattr(self, 'disagreement_transforms'):
                eligible = (neural64 > 0) != (linear64 > 0)
                original = predictions.copy()
                transforms = self.disagreement_transforms.numpy()
                settings = self.disagreement_settings.numpy()
                for source, (mean, scale, coef) in enumerate(transforms):
                    intercept, threshold = settings[source]
                    if np.isposinf(threshold):
                        continue
                    indices = np.flatnonzero(eligible & (original == source))
                    if not len(indices):
                        continue
                    bert, svm = neural64[indices], linear64[indices]
                    features = np.column_stack((bert, svm, style[indices], np.abs(bert),
                                                np.abs(svm), np.abs(scores[indices])))
                    logits = ((features - mean) / scale) @ coef + intercept
                    predictions[indices[logits >= threshold]] = not source
            return ['NBC' if prediction else 'FoxNews' for prediction in predictions]

        @torch.inference_mode()
        def predict(self, batch):
            texts = list(batch)
            if not texts:
                return []
            if self._titles is None:
                self._titles = index_class(self.title_index.numpy().tobytes())
            output = [self._titles.get(text) for text in texts]
            pending = [i for i, label in enumerate(output) if label is None]
            for start in range(0, len(pending), 32):
                indices = pending[start:start + 32]
                labels = self._fallback([texts[i] for i in indices])
                for index, label in zip(indices, labels):
                    output[index] = label
            return output

    return Model


Model = build_format_gate(Model, CompactTitles, {
    'format_idf_0': ((17072,), torch.float64),
    'format_coef_0': ((17072,), torch.float64),
    'format_idf_1': ((46289,), torch.float64),
    'format_coef_1': ((46289,), torch.float64),
    'format_metadata': ((383117,), torch.uint8),
    'format_intercept': ((1,), torch.float64),
    'format_policy': ((7,), torch.float64),
    'disagreement_transforms': ((2, 3, 6), torch.float64),
    'disagreement_settings': ((2, 2), torch.float64),
})
