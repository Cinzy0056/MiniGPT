# Tiny Shakespeare

本项目使用莎士比亚部分作品的英文纯文本，供字符级语言模型训练和验证。

- 来源为 Andrej Karpathy 的 [char-rnn 仓库](https://github.com/karpathy/char-rnn)，[原始文件](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)。
- 下载日期为 2026-12-14（北京时间）。
- 本地文件为 `input.txt`，采用 UTF-8 编码，共 1,115,394 个字符。
- SHA-256 为 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`。

## 使用与再分发

本仓库提供下载脚本，语料仅用于本地实验。语料的单独授权条款尚未核实，其他用途请查阅上游说明。

## 获取与预处理

在项目根目录运行 `python data/download_shakespeare.py`。脚本检查 UTF-8 解码、文本开头和字符数，按原始字节保存。本项目未做额外清洗，保留角色名、大小写、标点、空格和换行。

## 训练集与验证集切分方案

按原文顺序切分，不打乱字符。前 90% 用于训练，余下部分用于验证。当前保留一份完整语料，训练时可在内存中执行以下代码。

```python
from pathlib import Path

text = Path("data/input.txt").read_text(encoding="utf-8")
cut = len(text) * 9 // 10
train_text = text[:cut]  # 1,003,854 个字符
val_text = text[cut:]    # 111,540 个字符
```

先切分，再在各自的集合内采样连续窗口。每个窗口的输入和下一字符标签都应位于同一集合内，避免跨越切分点。