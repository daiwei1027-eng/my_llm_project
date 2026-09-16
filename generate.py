import torch

@torch.no_grad()
def generate_without_cache(model, input_ids, max_new_tokens):
    curr_input = input_ids
    for _ in range(max_new_tokens):
        logits = model(curr_input, use_cache=False)
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        curr_input = torch.cat([curr_input, next_token], dim=-1)
    return curr_input


@torch.no_grad()
def generate_with_cache(model, input_ids, max_new_tokens):
    past_key_values = None
    curr_input = input_ids
    generated = input_ids

    for _ in range(max_new_tokens):
        logits, past_key_values = model(
            curr_input, past_key_values=past_key_values, use_cache=True
        )
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=-1)
        curr_input = next_token

    return generated