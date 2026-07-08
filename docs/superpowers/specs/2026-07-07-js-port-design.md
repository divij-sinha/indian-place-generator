# Vanilla-JS port of the place-name generator (no Pyodide, no server)

## Problem

The current static deploy (`divij-sinha.github.io/place-generator/`) is a
`marimo export html-wasm` output: 692 files, 28MB, built around a full
Pyodide (CPython-in-WASM) runtime plus marimo's React notebook UI, to execute
~40 lines of NumPy inference math and a small SVG-map widget. Every visitor
downloads a Python interpreter and a general-purpose notebook editor to run a
tiny model. It also duplicates a separately-hosted Cloud Run deployment,
which costs money to keep running.

Goal: serve the exact same generator (map + dropdown + start-text + count +
generate) as static files only — code + weights, no interpreter, no server,
no build framework — matching the rest of `divij-sinha.github.io`'s
hand-written, dependency-free pages (e.g. `xanthic.html`).

Functional equivalence to the existing Python implementation is the primary
constraint: the port must be verified to compute the same thing, not just
look similar.

## Non-goals

- Training or exporting a new model. Weights are frozen (`models/best_model.pt`
  via `scripts/export_weights.py`, already exists).
- Changing the model architecture, vocab, or generation algorithm.
- Byte-for-byte reproducing Python's RNG stream in JS (different PRNGs;
  sampling is inherently non-deterministic across languages and that's fine
  — the feature generates novel random names, not a specific replayable
  sequence).
- A JS build step / bundler / framework. Plain files only.

## What gets ported vs. stays Python

Two independent pieces of Python math need JS equivalents. Everything else
(geojson simplification, weight extraction from the `.pt` file) stays a
one-time offline Python step whose *output* is static data.

1. **Model inference** — `model_np.py`'s `NumpyCharRNN.logits()` /
   `.generate()` (~50 lines: one-hot encode, linear layer, manual LSTM cell
   unroll via sigmoid/tanh, linear output, softmax sample). This is the
   part with a real correctness bar — it's the entire product.

2. **SVG path precompute** — `app_marimo.py:156-207`'s `_path`/`_px`
   (equirectangular lon/lat → SVG viewport projection, fit to data bounds).
   Deterministic geometry, no randomness. Currently runs at notebook-load
   time in Python; in the JS port it can run either as a one-time offline
   step (emit precomputed path strings as data, simplest) or client-side at
   page load (also fine, since it's cheap and has no external deps) —
   decided during implementation planning, verified either way against a
   fixture.

Stays Python/offline (unchanged, already exists):
- `scripts/export_weights.py` — `.pt` → `weights.npz` + `vocab.json`.
- `scripts/simplify_geojson.py` — Douglas-Peucker simplify + state-code
  attachment (needs `shapely`; not worth porting).

New offline step:
- A script to flatten `weights.npz` into a JSON file of plain nested arrays
  (one JS-friendly file with all 8 tensors), for the browser to `fetch()` +
  `JSON.parse()`. JSON chosen over a binary format for simplicity/debuggability
  — the data is small (~572KB source `.npz`) and GitHub Pages serves gzip,
  so the wire cost is acceptable.

## Verification strategy

Mirrors the existing `tests/test_np_matches_torch.py` pattern (torch vs.
NumPy, `atol=1e-4`/`rtol=1e-4` on logits, deterministic).

**Logits golden-vector test:**
- Extend/reuse the existing `INPUTS` list in `model_np.py`'s test (empty
  string, state-prefixed, partial word, etc.).
- A Python script runs `NumpyCharRNN.logits()` on each input and dumps
  `{input: [[...], ...]}` to a JSON fixture committed to the repo.
- A standalone Node script (`node tests/test_logits_match.js`, no
  package.json / test framework / npm install — plain `assert`) loads the
  same JSON weights, runs the ported JS `logits()` on the same inputs, and
  asserts against the fixture within the same tolerance.
- This is the primary equivalence guarantee: if JS logits match Python
  logits within tolerance on representative inputs, the ported math is
  correct (weight layout, gate order, transpose conventions, etc. all
  implicitly verified).

**Sampling (`generate`)**: not compared numerically against Python (no
shared PRNG). Instead, a lightweight property check in the same Node script:
sampled probabilities sum to ~1, sampled index is always a valid vocab
index, generation loop terminates (hits `MAX_LENGTH` or emits `"!"`).

**SVG path precompute**: same golden-fixture pattern — Python's
`map_states` (name, selectable, path string) dumped to JSON, JS projection
code asserted to produce identical path strings (exact match is reasonable
here since it's pure arithmetic with fixed rounding, no RNG).

Both fixtures + the Node harness live in `indian-place-generator` next to
`model_np.py` and its existing pytest, so `uv run pytest` (Python side) and
`node tests/test_logits_match.js` (JS side) are the two commands that
together assert the whole pipeline is correct.

## Where files live

Following the existing `static/` (source) → `site` / `site-embed/` (build
output) → deployed-to-site-repo split already documented in this repo's
README:

- **`indian-place-generator`** (source of truth): the new weight-flattening
  script, the SVG-path precompute (Python or JS, per above), golden-vector
  fixtures, the JS model/map implementation itself, and the Node
  verification harness.
- **A build/assemble step** (extending `scripts/build_site.py` or a sibling
  script) produces the final static bundle: one HTML file + a small JS
  file(s) + the flattened weights/vocab/map-paths JSON — no `assets/`
  directory full of hashed chunks, no marimo/Pyodide.
- **`divij-sinha.github.io/place-generator/`**: replaced with that bundle.
  Matches the deploy step already in the README ("copy `site-embed/` into
  the site").

## UI / page shape

One hand-written HTML file, styled like `xanthic.html`: the site's shared
`style.css` plus a small scoped `<style>` block, a `<script>` (inline or a
adjacent `.js` file) with no external dependencies. Structure mirrors the
current marimo app's layout and behavior:

- Clickable SVG map (precomputed paths, click-to-toggle fill, same
  select/highlight colors as today) side-by-side with controls.
- Multiselect of state names, kept in sync with the map's selection
  two-way (map click updates the list; list change updates map highlight)
  — same shared-selection-state idea as `app_marimo.py:210-332`'s
  `get_selected`/`set_selected`, implemented as a plain JS variable + two
  update functions instead of marimo reactive state.
- Start-text input, count input (1–25), Generate button.
- Results list rendered as `**name**, state` per line, matching the current
  `results_md` formatting in `app_marimo.py:341-365`.

## Out of scope for this spec

Exact visual polish/animation details of the map (hover states, transition
timing) — implementation can match current behavior reasonably closely
without being pixel-identical, since the correctness bar is on the model
math and data, not animation. Any such micro-decisions get made during
implementation and are easy to iterate on since it's plain HTML/CSS/JS.
