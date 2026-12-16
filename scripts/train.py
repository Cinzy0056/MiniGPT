"""在项目根目录运行 python -m scripts.train。"""
import csv
import math
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml

from minigpt.dataset import get_batch, split_data
from minigpt.model import GPT
from minigpt.tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parents[1]


def train_step(model, optimizer, batch, grad_clip):
    """做一次预测，计算梯度，限制梯度大小，然后更新参数。"""
    x, y = batch
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(x, y)
    if not torch.isfinite(loss):
        raise ValueError("训练损失出现 NaN 或无穷大")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
    optimizer.step()


@torch.no_grad()
def evaluate(model, batches):
    # 用固定的几批文本比较各个训练阶段，关闭 Dropout。
    model.eval()
    losses = []
    for x, y in batches:
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    result = sum(losses) / len(losses)
    if not math.isfinite(result):
        raise ValueError("评估损失异常")
    return result


def check_small_batch(model_args, batch, device, settings):
    # 单独创建练习模型，避免把记住的答案带入后续实验。
    model = GPT(**model_args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    before = evaluate(model, [batch])
    for _ in range(30):
        train_step(model, optimizer, batch, settings["grad_clip"])
    after = evaluate(model, [batch])
    print(f"Fixed batch: {before:.4f} -> {after:.4f}")
    if after >= before:
        raise RuntimeError("固定样本损失没有下降，请检查训练流程")


def main():
    config = yaml.safe_load((ROOT / "configs/small.yaml").read_text(encoding="utf-8"))
    settings = config["training"]
    torch.manual_seed(config["seed"])
    device = config["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    text = (ROOT / "data/input.txt").read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    train_data, val_data = split_data(data)
    model_args = dict(config["model"], vocab_size=tokenizer.vocab_size)
    length = model_args["block_size"]
    batch_size = settings["batch_size"]
    print(f"Device: {device}, vocabulary: {tokenizer.vocab_size}")

    small_batch = get_batch(train_data, 1, length, device)
    check_small_batch(model_args, small_batch, device, settings)

    model = GPT(**model_args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    train_eval = [get_batch(train_data, batch_size, length, device) for _ in range(3)]
    val_eval = [get_batch(val_data, batch_size, length, device) for _ in range(3)]

    # 每次运行使用独立目录，保留之前的实验。
    run = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = ROOT / "outputs" / run
    output.mkdir(parents=True)
    start = time.perf_counter()
    steps = settings["max_iters"]
    with (output / "experiments.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "train_loss", "val_loss", "elapsed_seconds"])
        for step in range(steps + 1):
            # 第 0 步先测量随机初始化的模型。
            if step > 0:
                batch = get_batch(train_data, batch_size, length, device)
                train_step(model, optimizer, batch, settings["grad_clip"])
            if step % settings["eval_interval"] == 0 or step == steps:
                train_loss = evaluate(model, train_eval)
                val_loss = evaluate(model, val_eval)
                elapsed = time.perf_counter() - start
                writer.writerow([step, train_loss, val_loss, elapsed])
                file.flush()
                print(f"{step:4} train={train_loss:.4f} val={val_loss:.4f} {elapsed:.1f}s")

    directory = ROOT / "checkpoints" / run
    directory.mkdir(parents=True)
    path = directory / "model.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "step": steps,
        "vocab": "".join(tokenizer.itos[i] for i in range(tokenizer.vocab_size)),
    }, path)

    # 在新模型上读回权重，检查同一输入的预测分数。
    saved = torch.load(path, map_location=device, weights_only=True)
    restored = GPT(vocab_size=len(saved["vocab"]), **saved["config"]["model"]).to(device)
    restored.load_state_dict(saved["model_state_dict"])
    restored.eval()
    model.eval()
    x = val_eval[0][0]
    with torch.no_grad():
        torch.testing.assert_close(restored(x)[0], model(x)[0])
    print("Reload verified:", path)


if __name__ == "__main__":
    main()
