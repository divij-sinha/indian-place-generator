import os
import sys

# Ensure repo root is importable and torch stays on CPU for deterministic tests.
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
