import pytest
import torch

from model.attention import MyMultiHeadAttention


def test_attention_output_and_cache_shapes():
    attention = MyMultiHeadAttention(d_model=16, num_heads=4)
    x = torch.randn(2, 5, 16)

    output, present = attention(x, use_cache=True)

    assert output.shape == x.shape
    assert present is not None
    key, value = present
    assert key.shape == (2, 4, 5, 4)
    assert value.shape == (2, 4, 5, 4)


def test_attention_is_causal():
    torch.manual_seed(0)
    attention = MyMultiHeadAttention(d_model=8, num_heads=2).eval()
    original = torch.randn(1, 4, 8)
    changed_future = original.clone()
    changed_future[:, 3] += 100.0

    original_output, _ = attention(original)
    changed_output, _ = attention(changed_future)

    torch.testing.assert_close(original_output[:, :3], changed_output[:, :3])


def test_attention_rejects_incompatible_head_count():
    with pytest.raises(ValueError, match="divisible"):
        MyMultiHeadAttention(d_model=10, num_heads=3)
