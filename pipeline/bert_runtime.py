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
class Model(nn.Module):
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
def get_model():return Model()
