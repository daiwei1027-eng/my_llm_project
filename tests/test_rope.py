import pytest
import torch

from model.rope import MyRope, apply_ROPE, rotate


def test_rotate_moves_and_negates_tensor_halves():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])

    torch.testing.assert_close(rotate(x), torch.tensor([-3.0, -4.0, 1.0, 2.0]))


def test_rope_position_zero_is_identity():
    rope = MyRope(dim_head=4, max_embeddings=8)
    q = torch.randn(1, 2, 1, 4)
    k = torch.randn(1, 2, 1, 4)
    cos, sin = rope(q, seq_len=1)

    rotated_q, rotated_k = apply_ROPE(q, k, cos[..., :1, :], sin[..., :1, :])

    torch.testing.assert_close(rotated_q, q)
    torch.testing.assert_close(rotated_k, k)


def test_rope_preserves_vector_norm():
    rope = MyRope(dim_head=8, max_embeddings=16)
    q = torch.randn(2, 3, 6, 8)
    k = torch.randn(2, 3, 6, 8)
    cos, sin = rope(q, seq_len=6)

    rotated_q, rotated_k = apply_ROPE(
        q, k, cos[..., :6, :], sin[..., :6, :]
    )

    torch.testing.assert_close(
        rotated_q.norm(dim=-1), q.norm(dim=-1), rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        rotated_k.norm(dim=-1), k.norm(dim=-1), rtol=1e-5, atol=1e-6
    )


def test_rope_rejects_odd_head_dimension():
    with pytest.raises(ValueError, match="even head dimension"):
        MyRope(dim_head=3)


def test_rope_respects_requested_length_and_rejects_overflow():
    # 【回归说明】旧 forward 忽略 seq_len；现在既只返回所需位置，也能对超长输入
    # 给出清楚的边界错误。
    rope = MyRope(dim_head=4, max_embeddings=8)
    x = torch.randn(1, 2, 3, 4)

    cos, sin = rope(x, seq_len=3)
    assert cos.shape == sin.shape == (1, 1, 3, 4)

    with pytest.raises(ValueError, match="exceeds RoPE limit"):
        rope(x, seq_len=9)
