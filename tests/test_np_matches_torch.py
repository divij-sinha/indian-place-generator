"""Verify the NumPy port produces the same logits as the torch model.

Runs both forward passes on identical inputs and asserts they match within
a tight tolerance. Deterministic (no sampling RNG involved).

  uv run pytest tests/test_np_matches_torch.py -q
"""

import pickle

import numpy as np
import torch

from model_np import load_model
from utils import NextCharRNN, device, map_vocab

INPUTS = ["?a", "~9?kanpur", "~27?pu", "?", "~33?madur", "~1?srinagar"]


def _torch_logits(model, vocab_dict, s):
    with torch.no_grad():
        x = map_vocab(s, vocab_dict).type(torch.float32)  # map_vocab -> utils.device
        out, _ = model.forward(x)
    return out.cpu().numpy()


def test_logits_match():
    with open("static/vocab.pickle", "rb") as f:
        vocab_dict, _ = pickle.load(f)

    torch_model = NextCharRNN(len(vocab_dict), len(vocab_dict))
    torch_model.load_state_dict(
        torch.load("models/best_model.pt", map_location=torch.device("cpu"))
    )
    torch_model.to(device)
    torch_model.eval()

    np_model = load_model()

    for s in INPUTS:
        t = _torch_logits(torch_model, vocab_dict, s)
        n = np_model.logits(s)
        assert t.shape == n.shape, f"{s}: {t.shape} vs {n.shape}"
        np.testing.assert_allclose(t, n, atol=1e-4, rtol=1e-4, err_msg=f"input={s!r}")
