import torch

from minigpt.attention import CausalSelfAttention


def test_attention_shape():
    model = CausalSelfAttention(n_embd=128, n_head=4)
    x = torch.randn(2, 8, 128)
    out = model(x)
    assert out.shape == (2, 8, 128)


# 未来信息隔离测试
def test_future_tokens_are_hidden():
    torch.manual_seed(42)
    model = CausalSelfAttention(n_embd=128, n_head=4)
    model.eval()  # 关闭 Dropout，避免两次运行的随机差异。

    x = torch.randn(2, 8, 128)
    changed = x.clone()  # 复制一份独立的数据
    # Python 从 0 开始计数，4: 表示从第 5 个位置一直到末尾。
    changed[:, 4:, :] = torch.randn_like(changed[:, 4:, :])

    original_out = model(x)
    changed_out = model(changed)

    # 所有样本的前 4 个位置都应该得到相同的结果。
    torch.testing.assert_close(original_out[:, :4, :], changed_out[:, :4, :])
