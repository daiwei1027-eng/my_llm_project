import time
import torch
from transformers import AutoTokenizer
from config import Config
from model import MyLLM
from generate import generate_with_cache, generate_without_cache


def run_benchmark():
    device = Config.device
    tokenizer = AutoTokenizer.from_pretrained(Config.tokenizer_name)

    model = MyLLM(
        num_layers=Config.num_layers,
        dim_model=Config.dim_model,
        dim_hidden=Config.dim_hidden,
        num_heads=Config.num_heads,
        vocab_size=tokenizer.vocab_size,
    ).to(device)
    model.eval()

    input_ids = tokenizer.encode(Config.prompt, return_tensors="pt").to(device)

    print("⏱️ 开始推理基准性能测试 (KV Cache Benchmark)...")
    print("-" * 65)
    print(f"{'Tokens':<10} | {'Without Cache (s)':<20} | {'With Cache (s)':<18} | Acceleration Ratio")
    print("-" * 65)

    for n_tokens in Config.benchmark_tokens:
        _ = generate_with_cache(model, input_ids, 5)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        _ = generate_without_cache(model, input_ids, n_tokens)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_no_cache = time.time() - t0

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        _ = generate_with_cache(model, input_ids, n_tokens)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_cache = time.time() - t0

        speedup = t_no_cache / t_cache
        print(f"{n_tokens:<10} | {t_no_cache:<20.4f} | {t_cache:<18.4f} | {speedup:.2f}x 🚀")

    print("-" * 65)


if __name__ == "__main__":
    run_benchmark()