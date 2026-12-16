import pytest
import torch
from torch.nn import functional as F

from minigpt.dataset import get_batch
from minigpt.model import GPT
from minigpt.tokenizer import CharTokenizer


def test_embedding_and_blocks():
    model = GPT(vocab_size=10)
    ids = torch.randint(10, (2, 8))
    x = model.token_emb(ids) + model.position_emb(torch.arange(8))
    assert x.shape == (2, 8, 128)
    assert len(model.blocks) == 2
    for block in model.blocks:
        x = block(x)
        assert x.shape == (2, 8, 128)


def test_training_step():
    torch.manual_seed(42)
    text = "我喜欢学习"
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text))
    # 只有一个合法起点，输入为“我喜欢学”，目标为“喜欢学习”。
    x, y = get_batch(data, batch_size=1, block_size=4, device="cpu")
    model = GPT(vocab_size=tokenizer.vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    before = model.lm_head.weight.detach().clone()

    logits, loss = model(x, y)
    assert logits.shape == (1, 4, 5)
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, F.cross_entropy(logits.transpose(1, 2), y))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, model.lm_head.weight)
    print("参数量", sum(p.numel() for p in model.parameters()))
    print("输入", x.shape, "分数", logits.shape, "更新前的损失", loss.item())


def test_prediction_without_targets():
    model = GPT(vocab_size=10, block_size=4, n_embd=16, n_layer=1)
    model.eval()
    ids = torch.randint(10, (2, 4))
    logits, loss = model(ids)
    assert logits.shape == (2, 4, 10)
    assert loss is None
    prefix_logits, _ = model(ids[:, :2])
    torch.testing.assert_close(prefix_logits, logits[:, :2])


def test_context_limit():
    model = GPT(vocab_size=10, block_size=4)
    with pytest.raises(ValueError, match="序列长度"):
        model(torch.randint(10, (1, 5)))
