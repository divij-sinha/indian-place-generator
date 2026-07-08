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

## Static (vanilla JS) version

The marimo/Pyodide export above ships a full Python-in-WASM runtime (~28MB)
to run what is, at inference time, about 40 lines of NumPy. `js/model.js` is
a hand-translated JS port of that math (`model_np.py`'s `logits`/`generate`),
verified against the Python reference by a golden-vector test. No server, no
Pyodide, no build framework -- ~3MB total, dominated by the weights JSON.

- `js/model.js` -- LSTM inference + sampling, ported from `model_np.py`.
- `js/app.js` -- UI wiring (map, multiselect, generate button).
- `site_js/index.html` + `site_js/style.css` -- the hand-written page.
- `scripts/export_weights_json.py`, `scripts/export_map_paths.py` --
  flatten `public/weights.npz` and precompute the SVG map paths into JSON
  the browser fetches directly.
- `scripts/export_golden_logits.py` + `tests/test_logits_match.js` -- the
  equivalence test. Run with `node tests/test_logits_match.js`.
- `scripts/build_site_js.py` -- assembles everything into `site_js_build/`.

### Regenerate and deploy

```sh
# Fast path: rebuild JS-port data from the current static/ model/geojson,
# verify equivalence, build, and copy into ../divij-sinha.github.io/place-generator/.
uv run python scripts/deploy_to_site.py

# After retraining the model or updating the source geojson, also
# regenerate static/ first (needs torch/shapely):
uv run python scripts/deploy_to_site.py --retrain-source
```

The script refuses to deploy if `tests/test_logits_match.js` fails. It does
not commit or push in the site repo -- review and commit there yourself.
