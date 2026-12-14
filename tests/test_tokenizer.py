from minigpt.tokenizer import CharTokenizer


def test_encode_decode_round_trip():
    text = "hello world"

    tokenizer = CharTokenizer(text)

    ids = tokenizer.encode(text)
    restored = tokenizer.decode(ids)

    assert restored == text

# 核心性质：
# [ decode(encode(text))=text ]
