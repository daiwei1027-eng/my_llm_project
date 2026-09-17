import torch
import pytest

from generate import generate_with_cache, generate_without_cache
from model.transformer import MyLLM


def make_model():
    torch.manual_seed(1)
    return MyLLM(
        num_layers=2,
        dim_model=16,
        dim_hidden=32,
        num_heads=4,
        vocab_size=29,
    )


def test_model_returns_logits_and_supports_backpropagation():
    model = make_model()
    input_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])

    logits = model(input_ids)
    logits.mean().backward()

    assert logits.shape == (2, 3, 29)
    assert model.embedding.weight.grad is not None
    assert torch.isfinite(logits).all()


def test_cached_and_uncached_greedy_generation_match():
    model = make_model().eval()
    prompt = torch.tensor([[2, 4, 6]])

    uncached = generate_without_cache(model, prompt, max_new_tokens=5)
    cached = generate_with_cache(model, prompt, max_new_tokens=5)

    assert uncached.shape == (1, 8)
    torch.testing.assert_close(cached, uncached)


def test_model_rejects_wrong_number_of_cache_layers():
    # 【回归说明】保证缓存必须与 Transformer 层一一对应，避免旧实现产生 IndexError
    # 或静默忽略多余缓存。
    model = make_model().eval()
    fake_cache = ((torch.empty(1, 4, 0, 4), torch.empty(1, 4, 0, 4)),)

    with pytest.raises(ValueError, match="one entry per transformer layer"):
        model(torch.tensor([[1]]), past_key_values=fake_cache, use_cache=True)


@pytest.mark.parametrize("max_new_tokens", [-1, 1.5])
def test_generation_rejects_invalid_token_count(max_new_tokens):
    model = make_model().eval()

    with pytest.raises(ValueError, match="non-negative integer"):
        generate_with_cache(model, torch.tensor([[1]]), max_new_tokens)
