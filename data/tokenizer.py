def load_tokenizer(tokenizer_name):
    """加载项目 tokenizer，并保证需要 padding 时有可用的 pad token。"""
    # 【修改说明】原文件为空，导致 tokenizer 加载逻辑散落在评估脚本中，训练或批量
    # 推理无法复用。GPT-2 默认没有 pad token，因此回退到 eos token 以支持批处理。
    # 【修改说明】将第三方库延迟到实际加载 tokenizer 时再导入。这样纯模型测试不会
    # 因本机 transformers/huggingface_hub 版本不兼容而在收集阶段全部失败。
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
