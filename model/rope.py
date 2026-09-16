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
        return self.cos, self.sin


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