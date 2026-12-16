import math

import torch


@torch.no_grad()
def generate(model, idx, max_new_tokens=200, temperature=1.0):
    """输入一批提示词 ID，返回包含原提示词和续写的完整序列。"""
    if idx.ndim != 2 or idx.shape[1] == 0:
        raise ValueError("提示词不能为空，输入形状应为 [B, T]")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature 必须是正的有限数")
    if max_new_tokens < 0:
        raise ValueError("生成长度不能为负数")

    model.eval()
    for _ in range(max_new_tokens):
        # 只把最近的上下文交给 GPT，完整文本仍保留在 idx 里。
        context = idx[:, -model.block_size:]
        logits, _ = model(context)

        # 最后一个位置预测下一个字符。温度越低，高分字符越容易被选中。
        scores = logits[:, -1, :] / temperature
        probs = torch.softmax(scores, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        # 沿序列维度追加一个字符，作为下一轮的输入。
        idx = torch.cat((idx, next_token), dim=1)

    return idx
