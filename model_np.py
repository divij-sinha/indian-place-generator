"""Pure-NumPy reimplementation of NextCharRNN inference.

Mirrors the torch model in utils.py:
    to_hidden: Linear(vocab -> 128)
    layer:     LSTM(128 -> 128), single layer
    fc:        Linear(128 -> vocab)

PyTorch's LSTM packs gates in the order [input, forget, cell(g), output],
each of size hidden_size, stacked along axis 0 of weight_ih / weight_hh.
This runs in Pyodide (numpy only) -- no torch.
"""

import json

import numpy as np

MAX_LENGTH = 20


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class NumpyCharRNN:
    def __init__(self, weights, vocab, rev_vocab):
        # Linear layers store weight as (out, in); torch computes x @ W.T + b.
        self.W_ih_in = weights["to_hidden.weight"]      # (128, 40)
        self.b_ih_in = weights["to_hidden.bias"]        # (128,)
        self.W_ih = weights["layer.weight_ih_l0"]       # (512, 128)
        self.W_hh = weights["layer.weight_hh_l0"]       # (512, 128)
        self.b_ih = weights["layer.bias_ih_l0"]         # (512,)
        self.b_hh = weights["layer.bias_hh_l0"]         # (512,)
        self.W_fc = weights["fc.weight"]                # (40, 128)
        self.b_fc = weights["fc.bias"]                  # (40,)
        self.hidden_size = self.W_hh.shape[1]           # 128
        self.vocab = vocab
        self.rev_vocab = rev_vocab
        self.vocab_size = len(vocab)

    def _one_hot(self, s):
        idx = [self.vocab[c] for c in s]
        oh = np.zeros((len(idx), self.vocab_size), dtype=np.float32)
        oh[np.arange(len(idx)), idx] = 1.0
        return oh

    def logits(self, s):
        """Return logits for every position in string `s`, shape (len(s), vocab)."""
        x = self._one_hot(s) @ self.W_ih_in.T + self.b_ih_in  # (T, 128)
        h = np.zeros(self.hidden_size, dtype=np.float32)
        c = np.zeros(self.hidden_size, dtype=np.float32)
        H = self.hidden_size
        outs = []
        for t in range(x.shape[0]):
            gates = x[t] @ self.W_ih.T + self.b_ih + h @ self.W_hh.T + self.b_hh
            i = _sigmoid(gates[0:H])
            f = _sigmoid(gates[H:2 * H])
            g = np.tanh(gates[2 * H:3 * H])
            o = _sigmoid(gates[3 * H:4 * H])
            c = f * c + i * g
            h = o * np.tanh(c)
            outs.append(h)
        H_seq = np.stack(outs, axis=0)              # (T, 128)
        return H_seq @ self.W_fc.T + self.b_fc      # (T, vocab)

    def generate(self, start_text, n, states, rng=None):
        """Generate `n` names. `states` is a list of int state codes (0 == none)."""
        if rng is None:
            rng = np.random
        states = [s for s in states if s != 0]
        generations = []
        for _ in range(n):
            inp = "?" + start_text
            if states:
                state = int(rng.choice(states))
                inp = "~" + str(state) + inp
            while len(inp) < MAX_LENGTH:
                logits = self.logits(inp)[-1]
                # softmax
                z = logits - logits.max()
                p = np.exp(z)
                p /= p.sum()
                idx = rng.choice(self.vocab_size, p=p)
                ch = self.rev_vocab[idx]
                if ch == "!":
                    break
                inp = inp + ch
            generations.append(inp)
        return generations


def load_model(weights_path="static/weights.npz", vocab_path="static/vocab.json"):
    weights = dict(np.load(weights_path))
    with open(vocab_path) as f:
        payload = json.load(f)
    vocab = payload["vocab"]
    rev_vocab = {int(k): v for k, v in payload["rev_vocab"].items()}
    return NumpyCharRNN(weights, vocab, rev_vocab)
