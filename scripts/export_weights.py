"""Offline, one-time: export best_model.pt weights + vocab to Pyodide-friendly formats.

Produces:
  static/weights.npz  -- the 8 model tensors as numpy arrays
  static/vocab.json   -- {"vocab": {char: idx}, "rev_vocab": {idx: char}}

Run once (requires torch):
  uv run python scripts/export_weights.py
"""

import json
import pickle
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.pt"
VOCAB_PICKLE = ROOT / "static" / "vocab.pickle"
OUT_NPZ = ROOT / "static" / "weights.npz"
OUT_VOCAB = ROOT / "static" / "vocab.json"


def main():
    sd = torch.load(MODEL_PATH, map_location="cpu")
    arrays = {k: v.detach().cpu().numpy() for k, v in sd.items()}
    np.savez(OUT_NPZ, **arrays)
    print(f"wrote {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1024:.0f} KB)")
    for k, v in arrays.items():
        print(f"  {k}: {v.shape} {v.dtype}")

    with open(VOCAB_PICKLE, "rb") as f:
        vocab_dict, rev_vocab_dict = pickle.load(f)
    # JSON keys must be strings; rev_vocab keys are ints -> stringify.
    payload = {
        "vocab": vocab_dict,
        "rev_vocab": {str(k): v for k, v in rev_vocab_dict.items()},
    }
    with open(OUT_VOCAB, "w") as f:
        json.dump(payload, f)
    print(f"wrote {OUT_VOCAB} (vocab size {len(vocab_dict)})")


if __name__ == "__main__":
    main()
