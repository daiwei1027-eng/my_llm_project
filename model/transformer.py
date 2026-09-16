import torch
import torch.nn as nn
from .layers import RMSNorm, SwiGLU
from .attention import (MyMultiHeadAttention)

class TransformerBlock(nn.Module):
    def __init__(self, dim_model, dim_hidden, num_heads):
        super().__init__()
        self.norm1 = RMSNorm(dim=dim_model)
        self.self_attention = MyMultiHeadAttention(dim_model, num_heads)
        self.norm2 = RMSNorm(dim=dim_model)
        self.FFN = SwiGLU(dim_model, dim_hidden)

    def forward(self, x, layer_past=None, use_cache=False):
        attn_out, present_kv = self.self_attention(
            self.norm1(x), layer_past=layer_past, use_cache=use_cache
        )
        x = x + attn_out
        x = x + self.FFN(self.norm2(x))
        return x, present_kv


class MyLLM(nn.Module):
    def __init__(self, num_layers, dim_model, dim_hidden, num_heads, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim_model)
        self.layers = nn.ModuleList([
            TransformerBlock(dim_model, dim_hidden, num_heads)
            for _ in range(num_layers)
        ])
        self.classifier = nn.Linear(dim_model, vocab_size)
        self.final_norm = RMSNorm(dim_model)

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        x = self.embedding(input_ids)
        presents = () if use_cache else None

        for i, layer in enumerate(self.layers):
            layer_past = past_key_values[i] if past_key_values is not None else None
            x, present_kv = layer(x, layer_past=layer_past, use_cache=use_cache)
            if use_cache:
                presents = presents + (present_kv,)

        x = self.final_norm(x)
        logits = self.classifier(x)

        if use_cache:
            return logits, presents
        return logits