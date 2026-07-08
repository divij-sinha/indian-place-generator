"""Offline, one-time (or whenever model_np.py / weights change): dump
NumpyCharRNN.logits() output for a fixed set of inputs, as a JSON fixture
for the JS port's golden-vector test.

Reads weights/vocab from public/ explicitly (not model_np.load_model()'s
static/ default) so the fixture is guaranteed to reference the same source
that scripts/export_weights_json.py flattens into weights_flat.json --
the two must never silently diverge.

  uv run python scripts/export_golden_logits.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # model_np.py lives at repo root

from model_np import load_model

OUT = ROOT / "tests" / "fixtures" / "golden_logits.json"
WEIGHTS = ROOT / "public" / "weights.npz"
VOCAB = ROOT / "public" / "vocab.json"

# Same style of coverage as tests/test_np_matches_torch.py's INPUTS: empty,
# state-prefixed, partial word, single char, multiple state prefixes.
INPUTS = ["?a", "~9?kanpur", "~27?pu", "?", "~33?madur", "~1?srinagar"]


def main():
    model = load_model(weights_path=str(WEIGHTS), vocab_path=str(VOCAB))
    fixture = {s: model.logits(s).tolist() for s in INPUTS}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(fixture, f)
    print(f"wrote {OUT} ({len(INPUTS)} inputs)")


if __name__ == "__main__":
    main()
