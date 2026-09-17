import torch
import torch.nn as nn


class MyRope(nn.Module):
    def __init__(self, dim_head, max_embeddings: int = 4096, base: float = 10000.0):
        super().__init__()
        self.dim_head = dim_head
        if dim_head % 2 != 0:
            raise ValueError("RoPE requires an even head dimension")
        theta = 1.0 / (
                base ** (torch.arange(0, self.dim_head, 2).float() / self.dim_head)
        )
        seq_idx = torch.arange(max_embeddings, dtype=torch.float32)
        idx_theta = torch.outer(seq_idx, theta)
        embeddings = torch.cat((idx_theta, idx_theta), dim=-1)

        self.register_buffer(
            "cos", embeddings.cos()[None, None, :, :], persistent=False
        )
        self.register_buffer(
            "sin", embeddings.sin()[None, None, :, :], persistent=False
        )

    def forward(self, x, seq_len: int = None):
        # 【修改说明】原实现忽略了 seq_len，始终返回完整的 4096 个位置，既浪费计算，
        # 也会让超长序列直到后续广播时才以难懂的错误失败。这里按实际长度截取并提前报错。
        seq_len = x.size(-2) if seq_len is None else seq_len
        if seq_len < 0:
            raise ValueError("seq_len must be non-negative")
        if seq_len > self.cos.size(-2):
            raise ValueError(
                f"sequence length {seq_len} exceeds RoPE limit {self.cos.size(-2)}"
            )

        # 【修改说明】混合精度推理时 Q/K 可能是 float16 或 bfloat16；将缓存转换为
        # 输入的 dtype 和 device，避免乘法把结果意外提升为 float32 或产生设备不一致。
        return (
            self.cos[..., :seq_len, :].to(device=x.device, dtype=x.dtype),
            self.sin[..., :seq_len, :].to(device=x.device, dtype=x.dtype),
        )


def rotate(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_ROPE(
        q: torch.Tensor,
        k: torch.Tensor,
        cos_angle: torch.Tensor,
        sin_angle: torch.Tensor,
):
    q_embed = (q * cos_angle) + (rotate(q) * sin_angle)
    k_embed = (k * cos_angle) + (rotate(k) * sin_angle)
    return q_embed, k_embed
