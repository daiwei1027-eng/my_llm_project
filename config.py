import torch


class Config:
    # 基础硬件配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer_name = "gpt2"

    # 模型架构参数
    num_layers = 4
    dim_model = 128
    dim_hidden = 256
    num_heads = 4
    vocab_size = 50257  # GPT-2 默认词表大小
    max_seq_len = 2048

    # 生成配置
    prompt = "Once upon a time, there was a small dog named"
    benchmark_tokens = [10, 50, 100, 200]