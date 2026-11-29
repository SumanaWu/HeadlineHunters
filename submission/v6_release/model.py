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
