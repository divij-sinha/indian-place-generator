"""Assemble the deployable JS-port bundle.

Copies the hand-written page + JS + generated data files into site_js_build/,
self-contained except for the site's shared fonts/CSS (served from site root,
already the case for the existing marimo export -- see build_site.py).

  uv run python scripts/build_site_js.py

Output: site_js_build/ -> copy its contents into the site at /place-generator/
        (replacing the existing marimo export).
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "site_js_build"

FILES = [
    (ROOT / "site_js" / "index.html", OUT / "index.html"),
    (ROOT / "site_js" / "page-style.css", OUT / "page-style.css"),
    (ROOT / "js" / "model.js", OUT / "model.js"),
    (ROOT / "js" / "app.js", OUT / "app.js"),
    (ROOT / "public" / "weights_flat.json", OUT / "weights_flat.json"),
    (ROOT / "public" / "vocab.json", OUT / "vocab.json"),
    (ROOT / "public" / "map_paths.json", OUT / "map_paths.json"),
]


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for src, dst in FILES:
        shutil.copy2(src, dst)
        print(f"  {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}")
    total_kb = sum(f.stat().st_size for f in OUT.iterdir()) / 1024
    print(f"\nWrote {OUT} ({total_kb:.0f} KB total, {len(FILES)} files)")
    print("Copy its contents into the site at /place-generator/.")


if __name__ == "__main__":
    main()
