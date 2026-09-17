import math
import torch
import torch.nn as nn
from .rope import MyRope, apply_ROPE

class MyMultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len=4096):
        super().__init__()
        # 【修改说明】原代码会在 num_heads=0 时先触发除零错误，错误信息不明确；
        # 现在先统一校验维度，让错误在模型构造阶段就能被准确定位。
        if d_model <= 0 or num_heads <= 0:
            raise ValueError("d_model and num_heads must be positive")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.d_model = d_model
        self.d_k = d_model // num_heads

        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.Wo = nn.Linear(d_model, d_model)
        self.rope = MyRope(dim_head=self.d_k, max_embeddings=max_seq_len)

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

        # 【修改说明】原实现默认 layer_past 一定合法，错误缓存会在 torch.cat 中才报错。
        # 这里提前验证 K/V 的数量和形状，便于定位调用方传错缓存的问题。
        if layer_past is not None:
            if len(layer_past) != 2:
                raise ValueError("layer_past must contain exactly one key and one value")
            past_k, past_v = layer_past
            expected_prefix = (batch_size, self.num_heads)
            if past_k.shape[:2] != expected_prefix or past_v.shape[:2] != expected_prefix:
                raise ValueError("cached key/value batch or head dimensions do not match")
            if past_k.shape != past_v.shape or past_k.size(-1) != self.d_k:
                raise ValueError("cached key and value must have matching valid shapes")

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
            # 【修改说明】原遮罩固定为 [seq_len, seq_len]，带历史缓存且一次输入多个
            # token 时无法广播。键长度应包含 past_length，且当前第 i 个查询只能看到
            # 历史 token 和当前块中不晚于 i 的 token。
            key_length = K.size(-2)
            causal_mask = torch.triu(
                torch.ones(seq_len, key_length, dtype=torch.bool, device=scores.device),
                diagonal=past_length + 1,
            )
            scores = scores.masked_fill(causal_mask, float("-inf"))

        attention = torch.softmax(scores, dim=-1)
        output = attention @ V

        output = (
            output.permute(0, 2, 1, 3)
            .contiguous()
            .view(batch_size, seq_len, self.d_model)
        )
        return self.Wo(output), present_kv
