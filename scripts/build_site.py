"""Build the site-ready WASM export.

Same notebook as the standalone `site/` build, but with fonts referenced from
the site root (theme/head.site.html) instead of base64-embedded, so hosting on
divij-sinha.github.io doesn't duplicate ~60KB of font data. The site must serve
/Figtree-VariableFont_wght.woff2 and /Boldonse-Regular.woff2 (it already does).

  uv run python scripts/build_site.py

Output: site-embed/  -> copy its contents into the site at /place-generator/
        (index.html + public/). Then link /place-generator/ from the homepage.
"""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "app_marimo.py"
OUT = ROOT / "site-embed"


def main():
    original = NOTEBOOK.read_text()
    swapped = original.replace(
        'html_head_file="theme/head.html"',
        'html_head_file="theme/head.site.html"',
    )
    if swapped == original:
        raise SystemExit("Could not find html_head_file line to swap.")
    try:
        NOTEBOOK.write_text(swapped)
        subprocess.run(
            [
                "uv", "run", "marimo", "export", "html-wasm",
                str(NOTEBOOK), "-o", str(OUT),
                "--mode", "run", "--no-execute", "--force",
            ],
            check=True,
            cwd=ROOT,
        )
    finally:
        NOTEBOOK.write_text(original)  # always restore the standalone head

    print(f"\nSite-ready export written to {OUT}")
    print("Copy its contents into the site at /place-generator/.")


if __name__ == "__main__":
    main()
