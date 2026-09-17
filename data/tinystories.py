from itertools import islice

import torch


def iter_tinystories_batches(
    tokenizer,
    batch_size,
    seq_len,
    max_stories,
    dataset_name="roneneldan/TinyStories",
    dataset=None,
):
    """流式读取少量 TinyStories，并生成定长训练批次。"""
    if batch_size <= 0 or seq_len <= 0 or max_stories <= 0:
        raise ValueError("batch_size, seq_len and max_stories must be positive")

    if dataset is None:
        # 【修改说明】TinyStories 完整数据约数 GB，不适合为练习项目整体下载。
        # streaming=True 会边读取边训练，islice 再把实际使用量限制为 max_stories。
        from datasets import load_dataset

        dataset = load_dataset(dataset_name, split="train", streaming=True)

    story_iterator = islice(dataset, max_stories)
    while True:
        stories = [item["text"] for item in islice(story_iterator, batch_size)]
        if not stories:
            break

        # 【修改说明】训练目标需要比模型输入多一个 token，因此编码长度是
        # seq_len + 1；padding mask 会在 loss 中排除补齐位置。
        encoded = tokenizer(
            stories,
            max_length=seq_len + 1,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        yield encoded["input_ids"], encoded["attention_mask"]
