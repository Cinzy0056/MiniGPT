import pytest
import torch

from minigpt.generate import generate
from minigpt.model import GPT


def test_generate_beyond_context():
    model = GPT(vocab_size=5, block_size=3, n_embd=8, n_layer=1)
    prompt = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]])
    result = generate(model, prompt, max_new_tokens=5, temperature=0.8)
    assert result.shape == (2, 9)
    assert torch.equal(result[:, :4], prompt)
    assert not model.training


def test_invalid_generation_inputs():
    model = GPT(vocab_size=5, n_embd=8, n_layer=1)
    with pytest.raises(ValueError, match="temperature"):
        generate(model, torch.tensor([[1]]), temperature=0)
    with pytest.raises(ValueError, match="提示词"):
        generate(model, torch.empty(1, 0, dtype=torch.long))
