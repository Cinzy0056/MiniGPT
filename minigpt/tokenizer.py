class CharTokenizer:
    """给每个不同的字符分配一个从 0 开始的整数编号。"""

    def __init__(self, text):
        # 先去重，再排序，保证相同的字符集合总能得到相同的编号。
        chars = sorted(set(text))
        self.vocab_size = len(chars)

        # 两本字典分别用来查编号和查字符。
        self.stoi = {}
        self.itos = {}
        for token_id, char in enumerate(chars):
            self.stoi[char] = token_id
            self.itos[token_id] = char

    def encode(self, text):
        """字符串 → Token ID 列表。"""
        ids = []
        for char in text:
            if char not in self.stoi:
                raise ValueError(f"词表中没有字符 {char!r}")
            ids.append(self.stoi[char])
        return ids

    def decode(self, ids):
        """Token ID 列表 → 字符串。"""
        chars = []
        for token_id in ids:
            if token_id not in self.itos:
                raise ValueError(f"词表中没有编号 {token_id!r}")
            chars.append(self.itos[token_id])
        return "".join(chars)


if __name__ == "__main__":
    tokenizer = CharTokenizer("你好你好")
    ids = tokenizer.encode("你好你")
    print("字符到编号：", tokenizer.stoi)
    print("编码结果：", ids)
    print("解码结果：", tokenizer.decode(ids))
