import torch


def _validate_generation_inputs(input_ids, max_new_tokens):
    # 【修改说明】原生成函数对空 prompt、错误维度和负生成长度没有检查，可能在
    # logits[:, -1] 处才崩溃，或对负数静默生成 0 个 token。
    if input_ids.ndim != 2 or input_ids.size(1) == 0:
        raise ValueError("input_ids must have shape [batch, sequence] with sequence > 0")
    if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")

@torch.no_grad()
def generate_without_cache(model, input_ids, max_new_tokens):
    _validate_generation_inputs(input_ids, max_new_tokens)
    curr_input = input_ids
    for _ in range(max_new_tokens):
        logits = model(curr_input, use_cache=False)
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        curr_input = torch.cat([curr_input, next_token], dim=-1)
    return curr_input


@torch.no_grad()
def generate_with_cache(model, input_ids, max_new_tokens):
    _validate_generation_inputs(input_ids, max_new_tokens)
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
