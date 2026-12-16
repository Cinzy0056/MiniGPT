# MiniGPT From Scratch

用 PyTorch 手写字符级 GPT，从「给定前文，猜下一个字符」出发，实现因果注意力、训练、权重保存和逐字续写。基准模型有 **429,056 个参数**，可在 CPU 上运行。

A character-level GPT built in PyTorch, from causal attention to checkpoint loading and autoregressive sampling. The baseline runs on a CPU with **429,056 parameters**.

[实验结果 · Results](#results) · [中文实验笔记 · Study notes](reports/analysis.md) · [生成样例 · Samples](reports/samples.md) · [数据说明 · Data](data/README.md)

## 快速开始 · Quick start

在项目根目录打开 PowerShell。下面的命令创建环境、下载数据、运行测试、训练并续写。已有虚拟环境时可以跳过第一行。

Run these commands in PowerShell from the repository root. Skip the first line if the environment already exists.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe data/download_shakespeare.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.train
.\.venv\Scripts\python.exe -m scripts.sample --prompt "ROMEO:" --max-new-tokens 160 --temperature 1.0
```

训练读取 [small.yaml](configs/small.yaml)，先在固定样本上检查损失能否下降，再用新模型训练。每次运行保存独立的 `checkpoints/<run>/model.pt` 和 `outputs/<run>/experiments.csv`。续写默认加载最新训练目录，可用 `--checkpoint` 指定权重。结果追加到 `outputs/samples.txt`。

Training checks whether a separate model can fit a fixed batch before starting a fresh run. Each checkpoint includes the model, optimizer, vocabulary, configuration and step. Sampling uses the latest run by default. Pass `--checkpoint` to choose a file. Samples are appended to `outputs/samples.txt`.

## 数据与实现 · Data and implementation

Tiny Shakespeare 包含 1,115,394 个字符，词表有 65 项。按顺序将前 90% 用于训练，后 10% 用于验证，再分别抽取窗口。保留大小写、换行和标点。语料从上游单独下载，数据许可信息见[数据说明](data/README.md)。

Tiny Shakespeare contains 1,115,394 characters and 65 distinct symbols. We split the text sequentially 90/10 before sampling windows, preserving case, punctuation and line breaks. See the [data notes](data/README.md) for provenance and usage.

| 模块 / Module | 入口 / Source |
| --- | --- |
| 字符编号与错位目标 / Encoding and shifted targets | [Tokenizer](minigpt/tokenizer.py) · [Dataset](minigpt/dataset.py) |
| 因果掩码和多头注意力 / Causal masking and attention | [Attention](minigpt/attention.py) |
| 残差、前馈层和预测 / Residuals, FFN and prediction | [GPT](minigpt/model.py) |
| 梯度裁剪、评估和采样 / Gradient clipping, evaluation and sampling | [Train](scripts/train.py) · [Generate](minigpt/generate.py) · [Sample](scripts/sample.py) |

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

| 参数 / Parameter | 基准值 / Value |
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

<a id="results"></a>

## 对照实验 · Controlled experiments

Windows · Python 3.14.6 · PyTorch 2.15.0 CPU · 4 threads · seed 42 · 50 steps · 16 × 128 tokens/step

每组只改一个变量，三组共用 base。所有模型使用相同的训练窗口和固定评估样本。耗时含定期评估。PPL 为验证损失的自然指数，按字符计算。

Each comparison changes one setting relative to the shared baseline. All runs use identical training windows and evaluation batches. Times include periodic evaluation. Character perplexity is exp(validation loss).

| Run | Layers | Heads | LR | Params | Train | Val | PPL | Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 2 | 4 | 0.0003 | 429,056 | 2.987 | 3.036 | 20.83 | 15.43 |
| layers1 | 1 | 4 | 0.0003 | 231,168 | 3.068 | 3.124 | 22.74 | 5.37 |
| layers4 | 4 | 4 | 0.0003 | 824,832 | 2.898 | 2.953 | 19.17 | 23.40 |
| heads2 | 2 | 2 | 0.0003 | 429,056 | 2.984 | 3.034 | 20.77 | 10.05 |
| heads8 | 2 | 8 | 0.0003 | 429,056 | 2.990 | 3.040 | 20.91 | 17.84 |
| lr_low | 2 | 4 | 0.0001 | 429,056 | 3.444 | 3.477 | 32.35 | 10.51 |
| lr_high | 2 | 4 | 0.001 | 429,056 | 2.650 | 2.685 | 14.66 | 11.67 |

![七组训练与验证损失曲线 / Train and validation loss](reports/loss.png)

本轮学习率 0.001 的验证损失最低。改变头数时，验证损失差距小于 0.007。四层模型优于单层模型，同时训练耗时更长。单次短训练只能比较早期学习速度，生成结果仍有大量拼写错误。

The 0.001 learning rate reached the lowest validation loss. Changing head count moved validation loss by less than 0.007. Four layers improved on one layer at higher training cost. These single-seed runs measure early learning. Generated passages still contain many misspellings.

[完整指标 · Raw CSV](reports/metrics.csv) · [固定配置 · Baseline snapshot](reports/baseline.yaml) · [实验解读 · Analysis](reports/analysis.md) · [各组续写 · Samples](reports/samples.md)

复现实验时使用与快照相同的 small.yaml。第一条命令运行全部比较并绘图，第二条可单独重绘。新结果保存在 `outputs/comparison/`。

Use the baseline settings above. The first command trains and plots all variants. The second redraws the chart from local measurements in `outputs/comparison/`.

```powershell
.\.venv\Scripts\python.exe -m scripts.experiments
.\.venv\Scripts\python.exe -m scripts.plot_losses
```

## 学习重点 · What to trace

沿着一个字符观察数据流。输入与目标错开一位，因果掩码阻止模型看到答案，交叉熵衡量正确字符获得的概率。生成时取最后一行分数，采样后把新字符追加到上下文。

Trace a single character through the model. Targets shift by one position, the causal mask hides future tokens, and cross-entropy scores the correct character. At generation time the last row of logits drives sampling, and each sampled character extends the context.
