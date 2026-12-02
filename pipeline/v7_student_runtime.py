"""CPU-portable BERT student for the source classifier."""

import torch
from torch import nn
from torch.nn import functional as F


class StudentBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(384, 1152)
        self.attention_output = nn.Linear(384, 384)
        self.attention_norm = nn.LayerNorm(384, eps=1e-12)
        self.up = nn.Linear(384, 1536)
        self.down = nn.Linear(1536, 384)
        self.output_norm = nn.LayerNorm(384, eps=1e-12)

    def forward(self, hidden, mask):
        batch, length, _ = hidden.shape
        query, key, value = self.qkv(hidden).reshape(batch, length, 3, 6, 64).permute(2, 0, 3, 1, 4).unbind()
        context = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, dropout_p=0.)
        update = self.attention_output(context.transpose(1, 2).reshape(batch, length, 384))
        hidden = self.attention_norm(hidden + update)
        return self.output_norm(hidden + self.down(F.gelu(self.up(hidden))))


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(30522, 384, padding_idx=0)
        self.positions = nn.Embedding(512, 384)
        self.token_type = nn.Parameter(torch.zeros(384))
        self.embedding_norm = nn.LayerNorm(384, eps=1e-12)
        self.layers = nn.ModuleList(StudentBlock() for _ in range(6))
        self.pooler = nn.Linear(384, 384)
        self.classifier = nn.Linear(384, 1)

    def forward(self, ids, mask):
        pos = torch.arange(ids.shape[1], device=ids.device)
        hidden = self.embedding_norm(self.words(ids) + self.positions(pos) + self.token_type)
        mask = mask[:, None, None, :].bool()
        for layer in self.layers:
            hidden = layer(hidden, mask)
        return self.classifier(torch.tanh(self.pooler(hidden[:, 0]))).squeeze(-1)
