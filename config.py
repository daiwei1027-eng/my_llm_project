import torch


class Config:
    # 基础硬件配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer_name = "gpt2"
    dataset_name = "roneneldan/TinyStories"

    # 模型架构参数
    num_layers = 4
    dim_model = 128
    dim_hidden = 256
    num_heads = 4
    vocab_size = 50257  # GPT-2 默认词表大小
    max_seq_len = 2048

    # 【修改说明】原 train.py 没有可执行的训练参数。集中放在配置类中后，训练入口
    # 可以直接运行，也方便后续替换真实数据集时统一调整。
    train_steps = 3
    train_batch_size = 2
    train_seq_len = 32
    # 【修改说明】只流式取很小一部分 TinyStories，避免下载和训练完整数据集。
    train_max_stories = 6
    learning_rate = 3e-4
    max_grad_norm = 1.0
    seed = 42

    # 生成配置
    prompt = "Once upon a time, there was a small dog named"
    benchmark_tokens = [10, 50, 100, 200]
