import math

import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    """多头因果自注意力。每个位置只能使用自己和前面位置的信息。"""

    def __init__(self, n_embd=128, n_head=4, dropout=0.1):
        super().__init__()
        # 检查参数是否合法
        if n_head <= 0 or n_embd <= 0 or n_embd % n_head != 0:
            raise ValueError("嵌入维度和头数必须为正，且嵌入维度必须能被头数整除")

        self.n_head = n_head
        self.head_dim = n_embd // n_head

        # 三个线性层各自学习一套权重。最后的 proj 负责融合各个头的信息。
        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        # B 是样本数，T 是序列长度，C 是每个位置的特征数。
        B, T, C = x.shape

        # 1. 同一份输入分别生成查询、键和值，形状都是 [B, T, C]。
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # 2. 拆头，再让每个头的 T 个位置排在同一个矩阵里。
        # [2, 8, 128] -> [2, 8, 4, 32] -> [2, 4, 8, 32]
        q = q.reshape(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # 3. 每个查询与所有键做点积，每个头得到一张 T 行 T 列的分数表。
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)

        # 4. 对角线上方是未来位置。填入负无穷，令这些位置的权重为 0。
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device)
        mask = torch.triu(mask, diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        # 5. 加权汇总 V，再把同一位置的各个头拼回去。
        out = weights @ v
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.proj(out)
