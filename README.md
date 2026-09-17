# My Tiny LLM with KV Cache & RoPE

本项目实现了一个从零手写的轻量级 Transformer 语言模型，并原生支持 **KV Cache 增量推理** 以及 **RoPE 旋转位置编码**。

## 🌟 核心特性
- **RoPE (Rotary Position Embedding)**: 预计算高效位置编码。
- **RMSNorm & SwiGLU**: 现代 LLM 标准架构配置。
- **KV Cache 支持**: 支持常规推理与自回归增量推理。

## 🚀 快速运行测试

安装依赖：
```bash
pip install -r requirements.txt
```

<!-- 【修改说明】原 README 只有“快速运行测试”标题，没有实际命令，使用者无法按文档
复现验收结果。这里补齐测试、训练冒烟和性能评估入口。 -->

运行完整测试：

```bash
python -m pytest -q
```

运行 TinyStories 小样本训练：

```bash
python train.py
```

<!-- 【修改说明】训练数据已从随机 token 改为 TinyStories 流式小样本；默认只取 6 篇、
执行 3 个 batch，不会下载完整数据集。首次运行需要联网下载 tokenizer 和数据片段。 -->

默认配置只流式读取最多 6 篇 TinyStories，并训练 3 个 batch。可以在 `config.py` 中调整 `train_max_stories` 和 `train_steps`。

运行 KV Cache 性能评估（首次运行会下载 GPT-2 tokenizer）：

```bash
python evaluate.py
```

## 运行结果
```text
-----------------------------------------------------------------
Tokens     | Without Cache (s)    | With Cache (s)     | Acceleration Ratio
-----------------------------------------------------------------
10         | 0.0510               | 0.0650             | 0.78x 🚀
50         | 0.4580               | 0.1760             | 2.60x 🚀
100        | 0.9013               | 0.3897             | 2.31x 🚀
200        | 2.7367               | 0.7396             | 3.70x 🚀
-----------------------------------------------------------------
```
