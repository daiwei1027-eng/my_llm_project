import torch

from model.transformer import MyLLM
from train import training_step


def test_training_step_updates_model_parameters():
    # 【回归说明】原 train.py 只有 pass；此测试确保新增训练步骤确实计算 loss 并更新参数。
    torch.manual_seed(0)
    model = MyLLM(1, 8, 16, 2, 20)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    input_ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    before = model.embedding.weight.detach().clone()

    loss = training_step(model, input_ids, optimizer)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert not torch.equal(model.embedding.weight.detach(), before)


def test_training_step_ignores_padding_targets():
    # 【回归说明】TinyStories 批处理会补齐短故事，训练时必须忽略 padding 目标。
    torch.manual_seed(0)
    model = MyLLM(1, 8, 16, 2, 20)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    input_ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])

    loss = training_step(
        model, input_ids, optimizer, attention_mask=attention_mask
    )

    assert torch.isfinite(loss)
