"""Download Tiny Shakespeare beside this script."""
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
TARGET = Path(__file__).resolve().with_name("input.txt")


def main():
    with urlopen(URL, timeout=60) as response:
        data = response.read()
    text = data.decode("utf-8")
    if not text.startswith("First Citizen:") or len(text) != 1115394:
        raise ValueError("Unexpected Tiny Shakespeare content or length")
    if TARGET.exists():
        if TARGET.read_bytes() != data:
            raise FileExistsError(f"Refusing to overwrite {TARGET}")
    else:
        with TARGET.open("xb") as output:
            output.write(data)
    print(TARGET, len(text), "characters", len(data), "bytes")


if __name__ == "__main__":
    main()
