"""Offline, one-time: flatten weights.npz into a single JSON file of plain
nested arrays, for the vanilla-JS port to fetch() + JSON.parse() directly
(no numpy/binary parsing needed in the browser).

Run once (whenever weights.npz changes):
  uv run python scripts/export_weights_json.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IN_NPZ = ROOT / "public" / "weights.npz"
OUT_JSON = ROOT / "public" / "weights_flat.json"


def main():
    weights = dict(np.load(IN_NPZ))
    flat = {k: v.tolist() for k, v in weights.items()}
    with open(OUT_JSON, "w") as f:
        json.dump(flat, f)
    size_kb = OUT_JSON.stat().st_size / 1024
    print(f"wrote {OUT_JSON} ({size_kb:.0f} KB)")
    for k, v in weights.items():
        print(f"  {k}: {v.shape} {v.dtype}")


if __name__ == "__main__":
    main()
