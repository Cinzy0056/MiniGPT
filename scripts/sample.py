"""在项目根目录运行 python -m scripts.sample。"""
import argparse
from pathlib import Path

import torch

from minigpt.generate import generate
from minigpt.model import GPT
from minigpt.tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="用训练好的 MiniGPT 续写文本")
    parser.add_argument("--prompt", default="ROMEO:")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--checkpoint", type=Path, help="默认使用最新训练目录中的 model.pt")
    args = parser.parse_args()

    path = args.checkpoint
    if path is None:
        path = max((ROOT / "checkpoints").glob("*/model.pt"), default=None)
    if path is None or not path.is_file():
        parser.error("找不到模型权重，请先训练或通过 --checkpoint 指定文件")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    saved = torch.load(path, map_location="cpu", weights_only=True)
    tokenizer = CharTokenizer(saved["vocab"])
    model = GPT(vocab_size=tokenizer.vocab_size, **saved["config"]["model"])
    model.load_state_dict(saved["model_state_dict"])

    try:
        # 外层列表表示本次只有一段文本，形状为 [1, T]。
        idx = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long)
        result = generate(model, idx, args.max_new_tokens, args.temperature)
    except ValueError as error:
        parser.error(str(error))

    text = tokenizer.decode(result[0].tolist())
    output = ROOT / "outputs" / "samples.txt"
    output.parent.mkdir(exist_ok=True)
    with output.open("a", encoding="utf-8") as file:
        file.write(f"--- {path.parent.name}/{path.name} | step={saved['step']} | "
                   f"temperature={args.temperature} | tokens={args.max_new_tokens} ---\n")
        file.write(text + "\n\n")
    print(text)
    print("Saved:", output)


if __name__ == "__main__":
    main()
