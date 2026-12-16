"""Run the controlled CPU comparisons with python -m scripts.experiments."""
import csv
import math
import time

import torch
import yaml

from minigpt.dataset import get_batch, split_data
from minigpt.generate import generate
from minigpt.model import GPT
from minigpt.tokenizer import CharTokenizer
from scripts.train import ROOT, evaluate, train_step


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    config = yaml.safe_load((ROOT / "configs/small.yaml").read_text(encoding="utf-8"))
    settings = config["training"]
    text = (ROOT / "data/input.txt").read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    train, val = split_data(torch.tensor(tokenizer.encode(text)))
    folder = ROOT / "outputs" / "comparison"
    folder.mkdir(parents=True, exist_ok=True)

    # 模型初始化和 Dropout 都会消耗随机数，先固定所有实验的采样窗口。
    torch.manual_seed(config["seed"])
    def batch(data):
        return get_batch(data, settings["batch_size"], config["model"]["block_size"], "cpu")

    train_eval = [batch(train) for _ in range(3)]
    val_eval = [batch(val) for _ in range(3)]
    batches = [batch(train) for _ in range(settings["max_iters"])]
    variants = {
        "base": {},
        "layers1": {"n_layer": 1},
        "layers4": {"n_layer": 4},
        "heads2": {"n_head": 2},
        "heads8": {"n_head": 8},
        "lr_low": {"learning_rate": 0.0001},
        "lr_high": {"learning_rate": 0.001},
    }
    with (folder / "metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "layers", "heads", "lr", "parameters", "step",
                         "train_loss", "val_loss", "val_ppl", "seconds"])
        for name, changes in variants.items():
            args = {**config["model"], **changes}
            lr = args.pop("learning_rate", settings["learning_rate"])
            torch.manual_seed(config["seed"])
            model = GPT(vocab_size=tokenizer.vocab_size, **args)
            count = sum(p.numel() for p in model.parameters())
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                          weight_decay=settings["weight_decay"])
            start = time.perf_counter()
            for step in range(len(batches) + 1):
                if step:
                    train_step(model, optimizer, batches[step - 1], settings["grad_clip"])
                if step % settings["eval_interval"] == 0 or step == len(batches):
                    train_loss = evaluate(model, train_eval)
                    val_loss = evaluate(model, val_eval)
                    elapsed = time.perf_counter() - start
                    writer.writerow([name, args["n_layer"], args["n_head"], lr, count,
                                     step, train_loss, val_loss, math.exp(val_loss), elapsed])
                    file.flush()
            print(name, train_loss, val_loss, elapsed, flush=True)
            torch.manual_seed(config["seed"])
            prompt = torch.tensor([tokenizer.encode("ROMEO:")])
            sample = generate(model, prompt, max_new_tokens=160, temperature=1.0)
            (folder / f"{name}.txt").write_text(tokenizer.decode(sample[0].tolist()), encoding="utf-8")

    from scripts.plot_losses import plot
    plot(folder)


if __name__ == "__main__":
    main()
