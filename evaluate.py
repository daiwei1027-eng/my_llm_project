from time import perf_counter
import torch
from config import Config
from data.tokenizer import load_tokenizer
from model import MyLLM
from generate import generate_with_cache, generate_without_cache


def run_benchmark():
    device = Config.device
    # 【修改说明】统一使用 data 模块的加载入口，避免训练、评估各自维护一套
    # tokenizer 配置，并确保 GPT-2 tokenizer 拥有可用于批处理的 pad token。
    tokenizer = load_tokenizer(Config.tokenizer_name)

    model = MyLLM(
        num_layers=Config.num_layers,
        dim_model=Config.dim_model,
        dim_hidden=Config.dim_hidden,
        num_heads=Config.num_heads,
        vocab_size=tokenizer.vocab_size,
        max_seq_len=Config.max_seq_len,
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
        # 【修改说明】性能测试应使用专门的单调高精度计时器，避免系统时间调整造成
        # 负耗时或低精度结果；perf_counter 更适合 benchmark。
        t0 = perf_counter()
        _ = generate_without_cache(model, input_ids, n_tokens)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_no_cache = perf_counter() - t0

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = perf_counter()
        _ = generate_with_cache(model, input_ids, n_tokens)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_cache = perf_counter() - t0

        speedup = t_no_cache / t_cache
        print(f"{n_tokens:<10} | {t_no_cache:<20.4f} | {t_cache:<18.4f} | {speedup:.2f}x 🚀")

    print("-" * 65)


if __name__ == "__main__":
    run_benchmark()
