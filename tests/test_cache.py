import torch

from model.transformer import MyLLM


def make_model():
    torch.manual_seed(0)
    return MyLLM(
        num_layers=2,
        dim_model=16,
        dim_hidden=32,
        num_heads=4,
        vocab_size=31,
    ).eval()


def test_incremental_cache_matches_full_sequence_logits():
    model = make_model()
    input_ids = torch.tensor([[1, 5, 9, 2, 7]])

    with torch.no_grad():
        full_logits = model(input_ids)
        past_key_values = None
        step_logits = []
        for position in range(input_ids.size(1)):
            logits, past_key_values = model(
                input_ids[:, position : position + 1],
                past_key_values=past_key_values,
                use_cache=True,
            )
            step_logits.append(logits)

    cached_logits = torch.cat(step_logits, dim=1)
    torch.testing.assert_close(cached_logits, full_logits, rtol=1e-5, atol=1e-6)


def test_cache_grows_one_position_per_decode_step():
    model = make_model()
    past_key_values = None

    with torch.no_grad():
        for expected_length, token in enumerate((1, 2, 3), start=1):
            _, past_key_values = model(
                torch.tensor([[token]]),
                past_key_values=past_key_values,
                use_cache=True,
            )
            assert len(past_key_values) == 2
            for key, value in past_key_values:
                assert key.shape == (1, 4, expected_length, 4)
                assert value.shape == key.shape


def test_multi_token_chunk_with_cache_matches_full_sequence():
    # 【回归说明】覆盖“已有缓存 + 一次输入多个 token”的场景；旧遮罩尺寸会在这里
    # 广播失败。修复后，分块计算应与整段计算完全一致。
    model = make_model()
    input_ids = torch.tensor([[1, 5, 9, 2, 7]])

    with torch.no_grad():
        full_logits = model(input_ids)
        first_logits, cache = model(input_ids[:, :2], use_cache=True)
        second_logits, _ = model(
            input_ids[:, 2:], past_key_values=cache, use_cache=True
        )

    chunked_logits = torch.cat((first_logits, second_logits), dim=1)
    torch.testing.assert_close(chunked_logits, full_logits, rtol=1e-5, atol=1e-6)
