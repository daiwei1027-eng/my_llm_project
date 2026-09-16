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
