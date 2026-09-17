from itertools import islice

import torch
import torch.nn.functional as F
from config import Config
from data.tinystories import iter_tinystories_batches
from data.tokenizer import load_tokenizer
from model import MyLLM


def training_step(
    model, input_ids, optimizer, max_grad_norm=1.0, attention_mask=None
):
    """执行一次标准的 next-token prediction 训练。"""
    # 【修改说明】原文件只有 pass，没有 loss、反向传播或参数更新。语言模型训练应
    # 使用前 n-1 个 token 预测后 n-1 个 token，这里补齐完整且可复用的单步逻辑。
    if input_ids.ndim != 2 or input_ids.size(1) < 2:
        raise ValueError("training input must contain at least two tokens per sequence")

    model_inputs = input_ids[:, :-1]
    targets = input_ids[:, 1:]
    if attention_mask is not None:
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids")
        # 【修改说明】批量 TinyStories 需要 padding。原 loss 会把补齐 token 也当成
        # 学习目标；设为 -100 后，cross_entropy 会忽略这些无意义位置。
        targets = targets.masked_fill(attention_mask[:, 1:] == 0, -100)
        if not (targets != -100).any():
            raise ValueError("the batch must contain at least one non-padding target")
    optimizer.zero_grad(set_to_none=True)
    logits = model(model_inputs)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return loss.detach()


def train():
    torch.manual_seed(Config.seed)
    tokenizer = load_tokenizer(Config.tokenizer_name)
    model = MyLLM(
        num_layers=Config.num_layers,
        dim_model=Config.dim_model,
        dim_hidden=Config.dim_hidden,
        num_heads=Config.num_heads,
        # 【修改说明】词表大小直接取 tokenizer，避免更换 tokenizer 后仍沿用旧配置，
        # 造成 token id 超出 embedding 范围。
        vocab_size=len(tokenizer),
        max_seq_len=Config.max_seq_len,
    ).to(Config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.learning_rate)
    model.train()

    # 【修改说明】原训练入口使用随机 token，只能验证代码能跑，无法学习语言模式。
    # 现在流式截取少量 TinyStories，最多只执行 train_steps 个小批次。
    batches = iter_tinystories_batches(
        tokenizer=tokenizer,
        batch_size=Config.train_batch_size,
        seq_len=Config.train_seq_len,
        max_stories=Config.train_max_stories,
        dataset_name=Config.dataset_name,
    )
    completed_steps = 0
    # 【修改说明】不能在循环体内判断 step 后再 break，因为 enumerate 会先向流式
    # 数据集索取下一个 batch，造成一次无用网络请求；islice 会在边界前停止读取。
    for step, (input_ids, attention_mask) in enumerate(
        islice(batches, Config.train_steps), start=1
    ):
        input_ids = input_ids.to(Config.device)
        attention_mask = attention_mask.to(Config.device)
        loss = training_step(
            model,
            input_ids,
            optimizer,
            max_grad_norm=Config.max_grad_norm,
            attention_mask=attention_mask,
        )
        print(f"step {step}/{Config.train_steps} - loss: {loss.item():.4f}")
        completed_steps = step

    if completed_steps == 0:
        raise RuntimeError("TinyStories did not return any training examples")

    return model

if __name__ == "__main__":
    train()
