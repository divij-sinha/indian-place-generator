# indian-place-generator
Generates new Indian place names using Census 2011

[https://indian-place-generator.onrender.com](https://indian-place-generator.onrender.com)

## Static (marimo WASM) version

`app_marimo.py` is a [marimo](https://marimo.io) notebook that runs the model
entirely in the browser (Pyodide + a pure-NumPy port of the LSTM — no server,
no PyTorch). It has a clickable SVG map of Indian states, a synced dropdown, a
start-text field, and a count.

### Regenerate model/map data (one-time, needs torch)

```sh
uv run python scripts/export_weights.py     # -> static/weights.npz + vocab.json
uv run python scripts/simplify_geojson.py    # -> simplified states geojson
```

These are copied into `public/`, which the notebook loads at runtime.

### Verify the NumPy port matches torch

```sh
uv run pytest tests/test_np_matches_torch.py -q
```

### Build the static page

```sh
# Standalone (fonts base64-embedded, self-contained):
uv run marimo export html-wasm app_marimo.py -o site --mode run --no-execute --force

# Site-ready (fonts referenced from the host site root):
uv run python scripts/build_site.py          # -> site-embed/
```

Serve locally with `uv run python -m http.server --directory site`.

### Deploy to divij-sinha.github.io

Run `scripts/build_site.py` and copy `site-embed/` into the site at
`/place-generator/` (index.html + public/). The site must serve
`/Figtree-VariableFont_wght.woff2` and `/Boldonse-Regular.woff2` (it already
does). Then link `/place-generator/` from the homepage.

Theme lives in `theme/`: `site.css` maps marimo's tokens to the site palette;
`head.html` embeds the fonts (standalone), `head.site.html` references them by
path (site-ready).
