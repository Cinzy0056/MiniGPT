import torch
from torch import nn
from torch.nn import functional as F

from minigpt.attention import CausalSelfAttention


class FeedForward(nn.Module):
    """分别加工每个位置的特征，所有位置共享同一套参数。"""

    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class DecoderBlock(nn.Module):
    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(n_embd, dropout)

    def forward(self, x):
        # 先归一化，再把每个模块的计算结果加回输入（残差连接）。
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, block_size=128, n_embd=128,
                 n_head=4, n_layer=2, dropout=0.1):
        super().__init__()
        if min(vocab_size, block_size, n_layer) < 1:
            raise ValueError("词表大小、上下文长度和层数都必须为正")
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.position_emb = nn.Embedding(block_size, n_embd)

        # 每次循环创建一个新的 Block，各层分别学习自己的参数。
        self.blocks = nn.ModuleList()
        for _ in range(n_layer):
            self.blocks.append(DecoderBlock(n_embd, n_head, dropout))

        self.ln_final = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        """输入形状为 [B, T]。返回每个位置的预测分数和可选的损失。"""
        batch_size, length = idx.shape
        if not 1 <= length <= self.block_size:
            raise ValueError(f"序列长度应在 1 到 {self.block_size} 之间")

        # 1. 给每个字符加上它所在位置的信息，得到 [B, T, C]。
        positions = torch.arange(length, device=idx.device)
        x = self.token_emb(idx) + self.position_emb(positions)

        # 2. 依次经过所有解码器块，形状始终为 [B, T, C]。
        for block in self.blocks:
            x = block(x)

        # 3. 每个位置对词表中所有字符打分，得到 [B, T, vocab_size]。
        x = self.ln_final(x)
        logits = self.lm_head(x)

        # 4. Dataset 已把目标错开一位。每行分数对应一个正确答案。
        loss = None
        if targets is not None:
            if targets.shape != idx.shape:
                raise ValueError("targets 和 idx 的形状必须一致")
            scores = logits.reshape(batch_size * length, -1)
            loss = F.cross_entropy(scores, targets.reshape(-1))

        return logits, loss
