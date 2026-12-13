# MiniGPT From Scratch

用 PyTorch 从零构建一个小型字符级语言模型。项目从一次可以手算的权重更新开始，逐步探索一个问题：给定一段文字，模型如何学会预测下一个字符？

Build a small character-level language model in PyTorch, starting with a weight update you can check by hand. The project explores how a model learns to predict the next character from the text it has already seen.

[运行示例 · Run the example](#start) · [模型设计 · Model design](#model) · [实验方案 · Experiments](#experiments) · [中文路线图 · Roadmap in Chinese](./MiniGPT_从零实现项目路线图.md)

<a id="start"></a>

## 快速开始 · Quick start

[线性层实验](./an%20easy%20Linear.py) 可以独立运行。它在内存中创建数据，只需 Python 和 PyTorch，普通 CPU 即可完成。下文的 MiniGPT 架构、训练和生成流程是项目设计方案。

The [linear layer experiment](./an%20easy%20Linear.py) runs on a CPU with Python and PyTorch. It creates its own data in memory. The MiniGPT architecture, training workflow and generation procedure below describe the planned implementation.

在项目根目录打开 PowerShell。若已在 `.venv` 中安装 PyTorch，直接运行最后一行即可。

Open PowerShell in the project root. If your `.venv` already has PyTorch installed, run just the last line.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch
.\.venv\Scripts\python.exe "an easy Linear.py"
```

**验证环境 · Tested on**　Windows · Python 3.14.6 · PyTorch 2.15.0+cpu

### 一次参数更新 · One training step

输入包含两个样本，每个样本有三个位置，每个位置的输入都是 `[1, 1, 1, 1]`。所有位置共用同一个线性层，目标值均为 1。试着观察脚本打印的权重、梯度和预测值，看看哪一步改变了模型。

The batch contains two samples with three positions each. Every position receives the same input, `[1, 1, 1, 1]`, and has a target of 1. A single linear layer processes all positions. Compare the printed weights, gradients and predictions to see when the model changes.

| 观察项 / Measurement | 更新前 / Before | 更新后 / After |
| --- | ---: | ---: |
| 每个权重 / Each weight | 0 | 0.2 |
| 每个位置的预测值 / Prediction per position | 0 | 0.8 |
| 均方误差 / Mean squared error | 1.0 | 0.04 |

`loss.backward()` 算出每个权重的梯度，`optimizer.step()` 用学习率为 0.1 的 SGD 更新权重。由于输入全是 1 且没有偏置，预测值正好等于四个权重之和。

`loss.backward()` computes the gradient of each weight. Then `optimizer.step()` applies SGD with a learning rate of 0.1. With all inputs equal to 1 and no bias, the prediction is the sum of the four weights.

```text
weight     = 0 − 0.1 × (−2) = 0.2
prediction = 4 × 0.2        = 0.8
loss       = (0.8 − 1)²     = 0.04
```

<a id="model"></a>

## 从文本到训练样本 · From text to training pairs

设想把「春天来了。」按字符切开，给每个字符分配一个整数 ID。把同一段文字错开一个位置，就能得到一组输入和目标。下表用字符展示对应关系。

Imagine assigning an integer ID to each character in “春天来了。” (“Spring is here.”). Shifting the sequence by one position produces the training targets. The table shows the characters behind those IDs.

| 位置 / Position | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| 输入 / Input | 春 | 天 | 来 | 了 |
| 目标 / Target | 天 | 来 | 了 | 。 |

例如，第二个位置可以看到「春天」，要预测「来」。因果掩码会挡住后面的位置，让模型在训练时也只能根据已经出现的字符预测下一个字符。

At the second position, the model sees “春天” and tries to predict “来”. A causal mask hides later positions so the model can train on the whole sequence without seeing future characters at each prediction step.

## 模型设计 · Model design

第一版采用仅解码器架构。字符嵌入表示字符身份，位置嵌入表示顺序。每个解码器块通过注意力汇集上下文，再用前馈网络处理每个位置的特征。最后，语言模型输出层为词表里的每个字符打分。

The design uses a decoder-only Transformer. Token embeddings represent character identity, while position embeddings encode order. Each decoder block gathers context through attention and transforms each position with a feed-forward network. The language modeling head then scores every character in the vocabulary.

```text
Token IDs                                      [B, T]
    ↓
Token embeddings + position embeddings         [B, T, C]
    ↓
Decoder block × 2
    ├─ LayerNorm → Causal self-attention → Residual add
    └─ LayerNorm → Feed-forward network  → Residual add
    ↓
LayerNorm → LM head                            [B, T, V]
```

| 符号 / Symbol | 含义 / Meaning |
| --- | --- |
| B | 每批样本数 / Batch size |
| T | 每个样本的字符数 / Sequence length |
| C | 每个位置的特征数 / Embedding dimension |
| V | 词表中的字符数 / Vocabulary size |

### 初始实验配置 · Baseline configuration

| 参数 / Parameter | 设计值 / Planned value |
| --- | ---: |
| 分词方式 / Tokenization | 字符级 / Character-level |
| 解码器层数 / Decoder blocks | 2 |
| 注意力头数 / Attention heads | 4 |
| 嵌入维度 / Embedding dimension | 128 |
| 每个头的维度 / Head dimension | 32 |
| 前馈网络隐藏维度 / Feed-forward hidden dimension | 512 |
| 上下文长度 / Context length | 128 |
| 批大小 / Batch size | 16 |
| Dropout | 0.1 |
| 优化器 / Optimizer | AdamW |
| 学习率 / Learning rate | 3e-4 |

## 数据、训练与生成 · Data, training and generation

**语料准备 · Corpus preparation**

设计中使用 UTF-8 纯文本语料，在 `data/README.md` 记录来源、许可和预处理方式。先划分训练集和验证集，再分别采样连续片段，避免重叠窗口把相同文本带到两个集合中。

The data pipeline calls for a UTF-8 text corpus with its source, license and preprocessing documented in `data/README.md`. Splitting the text before sampling contiguous windows prevents overlapping windows from leaking text across the training and validation sets.

**训练 · Training**

线性层实验预测一个数，使用均方误差。语言模型需要从整个词表中选出下一个字符，因此训练时用交叉熵衡量预测分数与正确字符之间的差距。定期在验证集上计算损失，并保存模型参数、配置和字符映射。

The linear experiment predicts a number and uses mean squared error. The language model chooses the next character from a vocabulary, so training uses cross-entropy to score each prediction against the correct character. The training plan includes periodic validation and saving model weights, configuration and character mappings together.

**生成 · Generation**

加载权重和对应词表后，将提示文本编码为 ID。每轮取最近一个上下文窗口，用最后一个位置的分数计算概率，采样一个字符并追加到文本末尾。重复这个过程就能逐字续写。

After loading the weights and matching vocabulary, encode the prompt as token IDs. At each step, take the most recent context window, convert the final position’s scores into probabilities, sample one character and append it. Repeat to extend the text one character at a time.

<a id="experiments"></a>

## 验证与对照实验 · Verification and experiments

先检查文本编解码能否还原原文，再测试因果掩码。修改序列后半段时，关闭 Dropout 后前半段的输出应保持一致。最后用一个小批次反复训练，检查模型能否学会这批样本。

First check that encoding and decoding recover the original text. Then test the causal mask with dropout disabled. Changing later tokens should leave earlier outputs unchanged. Finally, train repeatedly on a tiny batch to verify that the model can fit it.

| 实验变量 / Variable | 观察问题 / Question |
| --- | --- |
| 层数 / Depth | 增加层数能否降低验证损失？ / Do deeper models reduce validation loss? |
| 注意力头数 / Head count | 固定嵌入维度时，头数如何影响效果？ / How does head count affect quality at a fixed embedding dimension? |
| 学习率 / Learning rate | 损失下降的速度和稳定性如何变化？ / How quickly and steadily does loss decrease? |

每次只改变一个变量，保持数据切分和训练预算一致。记录参数量、训练耗时、训练与验证损失曲线，并用相同提示词对比生成样例。上面的数值结果来自线性层实验，语言模型需要单独评估。

Vary one setting at a time while keeping the data split and training budget fixed. Record parameter count, training time and both loss curves, then compare samples from identical prompts. The numerical results above come from the linear experiment. The language model requires its own evaluation.

## 设计取舍 · Design trade-offs

字符级分词让每一步预测都容易追踪，但较长的文本需要更多生成步骤。上下文窗口也限制了模型能直接参考的历史。后续可以比较字符级与子词级分词，观察相同计算预算下的生成速度和长文本连贯性。

Character-level tokenization makes each prediction easy to inspect, but longer passages require many generation steps. The context window also limits how much history the model can use directly. A follow-up experiment could compare character and subword tokenization for generation speed and long-range coherence under the same compute budget.
