import torch


def split_data(data, train_ratio=0.9):
    # 保留原文顺序，前 90% 用于训练，剩下的用于验证。
    split_index = int(len(data) * train_ratio)
    # 防止异常比率
    if split_index <= 0 or split_index >= len(data):
        raise ValueError("请调整数据长度或训练比例，确保两部分都有数据")

    train_data = data[:split_index]
    val_data = data[split_index:]
    return train_data, val_data


def get_batch(data, batch_size, block_size, device):
    if block_size < 1 or batch_size < 1:
        raise ValueError("block_size 和 batch_size 必须为正数")
    # y 的最后一个答案需要比 x 多往后看一个位置。
    if len(data) < block_size + 1:
        raise ValueError(f"至少需要 {block_size + 1} 个 Token，当前只有 {len(data)} 个")

    # 随机选取 batch_size 个起始位置
    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + block_size] for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1] for i in ix
    ])

    return x.to(device), y.to(device)


if __name__ == "__main__":
    from minigpt.tokenizer import CharTokenizer

    # 1. 准备原始文本
    text = "abcdefghijklmnopqrstuvwxy"

    # 2. 创建分词器
    tokenizer = CharTokenizer(text)

    # 3. 将文字转换为数字
    ids = tokenizer.encode(text)

    # 4. 将 Python 列表转换为张量
    data = torch.tensor(ids, dtype=torch.long)

    # 5. 先切分，再从各自的范围内采样。
    train_data, val_data = split_data(data)
    print("训练集：", tokenizer.decode(train_data.tolist()))
    print("验证集：", tokenizer.decode(val_data.tolist()))

    # 6. 检查完整数据中的每个编号，避免随机抽样漏掉错误。
    assert data.min().item() >= 0
    assert data.max().item() < tokenizer.vocab_size

    for name, part in [("训练", train_data), ("验证", val_data)]:
        x, y = get_batch(part, batch_size=2, block_size=4, device="cpu")
        print(name, "输入形状：", x.shape, "目标形状：", y.shape)
        for i in range(len(x)):
            print("输入文本：", tokenizer.decode(x[i].tolist()))
            print("目标文本：", tokenizer.decode(y[i].tolist()))
