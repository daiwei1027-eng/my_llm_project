import math
import torch
import torch.nn as nn
from .rope import MyRope, apply_ROPE

class MyMultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.d_k = d_model // num_heads
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.Wo = nn.Linear(d_model, d_model)
        self.rope = MyRope(dim_head=self.d_k)

    def forward(self, x, layer_past=None, use_cache=False):
        batch_size, seq_len, _ = x.size()

        Q = (
            self.Wq(x)
            .view(batch_size, seq_len, self.num_heads, self.d_k)
            .permute(0, 2, 1, 3)
        )
        K = (
            self.Wk(x)
            .view(batch_size, seq_len, self.num_heads, self.d_k)
            .permute(0, 2, 1, 3)
        )
        V = (
            self.Wv(x)
            .view(batch_size, seq_len, self.num_heads, self.d_k)
            .permute(0, 2, 1, 3)
        )

        past_length = layer_past[0].size(2) if layer_past is not None else 0
        cos, sin = self.rope(Q, seq_len=seq_len + past_length)
        cos = cos[..., past_length : past_length + seq_len, :]
        sin = sin[..., past_length : past_length + seq_len, :]

        Q, K = apply_ROPE(Q, K, cos, sin)

        if layer_past is not None:
            past_k, past_v = layer_past
            K = torch.cat([past_k, K], dim=-2)
            V = torch.cat([past_v, V], dim=-2)

        present_kv = (K, V) if use_cache else None

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if seq_len > 1:
            ones_matrix = torch.ones(seq_len, seq_len, device=scores.device)
            triu_matrix = torch.triu(ones_matrix, diagonal=1).bool()
            scores = scores.masked_fill(triu_matrix, float("-inf"))

        attention = torch.softmax(scores, dim=-1)
        output = attention @ V

        output = (
            output.permute(0, 2, 1, 3)
            .contiguous()
            .view(batch_size, seq_len, self.d_model)
        )
        return self.Wo(output), present_kv
