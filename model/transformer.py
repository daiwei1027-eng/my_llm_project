import torch
import torch.nn as nn
from .layers import RMSNorm, SwiGLU
from .attention import (MyMultiHeadAttention)

class TransformerBlock(nn.Module):
    def __init__(self, dim_model, dim_hidden, num_heads, max_seq_len=4096):
        super().__init__()
        self.norm1 = RMSNorm(dim=dim_model)
        self.self_attention = MyMultiHeadAttention(
            dim_model, num_heads, max_seq_len=max_seq_len
        )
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
    def __init__(
        self,
        num_layers,
        dim_model,
        dim_hidden,
        num_heads,
        vocab_size,
        max_seq_len=4096,
    ):
        super().__init__()
        # 【修改说明】原模型没有校验层数、词表和隐藏层维度，错误参数会在深层算子中
        # 才失败。构造时立即拒绝非法配置，可以给出更直接的原因。
        if num_layers <= 0 or dim_hidden <= 0 or vocab_size <= 0 or max_seq_len <= 0:
            raise ValueError(
                "num_layers, dim_hidden, vocab_size and max_seq_len must be positive"
            )
        self.embedding = nn.Embedding(vocab_size, dim_model)
        self.layers = nn.ModuleList([
            TransformerBlock(
                dim_model, dim_hidden, num_heads, max_seq_len=max_seq_len
            )
            for _ in range(num_layers)
        ])
        self.classifier = nn.Linear(dim_model, vocab_size)
        self.final_norm = RMSNorm(dim_model)

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        # 【修改说明】原实现允许缓存层数与模型层数不一致：过短时会 IndexError，
        # 过长时则被静默忽略。这里统一校验，防止不同模型的缓存被误用。
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must have shape [batch, sequence] with sequence > 0")
        if past_key_values is not None and len(past_key_values) != len(self.layers):
            raise ValueError("past_key_values must contain one entry per transformer layer")

        x = self.embedding(input_ids)
        presents = [] if use_cache else None

        for i, layer in enumerate(self.layers):
            layer_past = past_key_values[i] if past_key_values is not None else None
            x, present_kv = layer(x, layer_past=layer_past, use_cache=use_cache)
            if use_cache:
                # 【修改说明】原代码每层都通过元组拼接创建新对象，层数较多时会产生
                # 不必要的重复复制；先 append 到列表，返回前再转元组即可。
                presents.append(present_kv)

        x = self.final_norm(x)
        logits = self.classifier(x)

        if use_cache:
            return logits, tuple(presents)
        return logits
