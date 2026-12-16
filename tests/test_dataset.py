import pytest
import torch

from minigpt.dataset import get_batch, split_data
from minigpt.tokenizer import CharTokenizer


def test_split_data():
    # 10 个数字按 8:2 切分。tolist() 把张量转成普通 Python 列表。
    data = torch.arange(10)
    train_data, val_data = split_data(data, train_ratio=0.8)

    assert train_data.tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert val_data.tolist() == [8, 9]


def test_token_ids():
    text = "今天的天气很好！"
    tokenizer = CharTokenizer(text)
    ids = tokenizer.encode(text)

    # 逐个检查，编号从 0 开始，所以不能等于词表大小。
    for token_id in ids:
        assert 0 <= token_id < tokenizer.vocab_size


def test_random_batches():
    # 每个数字都等于自己在原数据里的位置，便于检查切片。
    train_data, val_data = split_data(torch.arange(50))
    for part in [train_data, val_data]:
        x, y = get_batch(part, batch_size=8, block_size=4, device="cpu")
        assert x.shape == (8, 4)
        assert y.shape == (8, 4)

        for i in range(8):
            start = x[i, 0].item()
            assert start >= part[0].item()
            assert start + 4 <= part[-1].item()
            assert x[i].tolist() == [start, start + 1, start + 2, start + 3]
            assert y[i].tolist() == [start + 1, start + 2, start + 3, start + 4]


def test_just_enough_data():
    # 正好 5 个数时，只有一个合法起点，答案必须用到最后一个数。
    data = torch.tensor([8, 3, 6, 1, 9])
    x, y = get_batch(data, batch_size=1, block_size=4, device="cpu")
    assert x.tolist() == [[8, 3, 6, 1]]
    assert y.tolist() == [[3, 6, 1, 9]]


def test_too_short():
    # 只有 4 个数，缺少最后一个答案。预期程序主动报错。
    with pytest.raises(ValueError, match="至少需要 5 个 Token"):
        get_batch(torch.arange(4), batch_size=1, block_size=4, device="cpu")
