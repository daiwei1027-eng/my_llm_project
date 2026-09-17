import torch

from data.tinystories import iter_tinystories_batches


class FakeTokenizer:
    def __call__(self, texts, max_length, **kwargs):
        batch_size = len(texts)
        input_ids = torch.zeros(batch_size, max_length, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for row, text in enumerate(texts):
            used = min(len(text.split()) + 1, max_length)
            input_ids[row, :used] = torch.arange(1, used + 1)
            attention_mask[row, :used] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def test_tinystories_loader_limits_samples_and_builds_batches():
    # 【回归说明】使用本地假数据验证截取和 padding，不访问网络或下载完整数据集。
    dataset = [{"text": f"tiny story number {i}"} for i in range(10)]

    batches = list(
        iter_tinystories_batches(
            tokenizer=FakeTokenizer(),
            batch_size=2,
            seq_len=4,
            max_stories=3,
            dataset=dataset,
        )
    )

    assert len(batches) == 2
    assert batches[0][0].shape == (2, 5)
    assert batches[1][0].shape == (1, 5)
