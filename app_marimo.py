# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.23.13",
#     "anywidget>=0.9",
#     "numpy>=2.0",
# ]
# ///
import marimo

__generated_with = "0.10.0"
app = marimo.App(
    width="medium",
    css_file="theme/site.css",
    html_head_file="theme/head.html",
)


@app.cell
def _():
    import io
    import json

    import anywidget
    import marimo as mo
    import numpy as np
    import traitlets
    return anywidget, io, json, mo, np, traitlets


@app.cell
def _(mo):
    mo.md(
        """
        # Indian Place Name Generator

        A tiny character-level LSTM trained on 2011 census town/village names
        [[repo]](https://github.com/divij-sinha/indian-place-generator)

        Click states on the map (or use the dropdown) to condition generation on
        a region, optionally seed a starting prefix, then pick how many names to
        generate.
        """
    )
    return


@app.cell
def _(io, json, np):
    # Load bundled data. Works both under `marimo edit` (local files in public/)
    # and in the exported WASM page (fetched relative to the notebook URL).
    import marimo as _mo

    def _read_bytes(rel):
        base = _mo.notebook_location()
        path = base / "public" / rel
        try:
            return path.read_bytes()
        except (AttributeError, FileNotFoundError, OSError):
            import urllib.request

            with urllib.request.urlopen(str(path)) as resp:
                return resp.read()

    _weights_bytes = _read_bytes("weights.npz")
    weights = dict(np.load(io.BytesIO(_weights_bytes)))

    _vocab_payload = json.loads(_read_bytes("vocab.json").decode("utf-8"))
    vocab = _vocab_payload["vocab"]
    rev_vocab = {int(k): v for k, v in _vocab_payload["rev_vocab"].items()}

    geojson = json.loads(_read_bytes("india-states.simplified.geojson").decode("utf-8"))
    return geojson, rev_vocab, vocab, weights


@app.cell
def _(np, rev_vocab, vocab, weights):
    # --- Pure-NumPy NextCharRNN inference (mirrors utils.NextCharRNN) ---
    MAX_LENGTH = 20

    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    _W_ih_in = weights["to_hidden.weight"]
    _b_ih_in = weights["to_hidden.bias"]
    _W_ih = weights["layer.weight_ih_l0"]
    _W_hh = weights["layer.weight_hh_l0"]
    _b_ih = weights["layer.bias_ih_l0"]
    _b_hh = weights["layer.bias_hh_l0"]
    _W_fc = weights["fc.weight"]
    _b_fc = weights["fc.bias"]
    _H = _W_hh.shape[1]
    _V = len(vocab)

    def _logits(s):
        idx = [vocab[c] for c in s]
        oh = np.zeros((len(idx), _V), dtype=np.float32)
        oh[np.arange(len(idx)), idx] = 1.0
        x = oh @ _W_ih_in.T + _b_ih_in
        h = np.zeros(_H, dtype=np.float32)
        c = np.zeros(_H, dtype=np.float32)
        outs = []
        for t in range(x.shape[0]):
            g = x[t] @ _W_ih.T + _b_ih + h @ _W_hh.T + _b_hh
            i = _sigmoid(g[0:_H])
            f = _sigmoid(g[_H:2 * _H])
            gg = np.tanh(g[2 * _H:3 * _H])
            o = _sigmoid(g[3 * _H:4 * _H])
            c = f * c + i * gg
            h = o * np.tanh(c)
            outs.append(h)
        H_seq = np.stack(outs, axis=0)
        return H_seq @ _W_fc.T + _b_fc

    def generate(start_text, n, states, seed=None):
        # Returns (name, code) tuples; code is the state used (0 if none).
        rng = np.random.default_rng(seed)
        states = [s for s in states if s]
        results = []
        for _ in range(n):
            inp = "?" + start_text.lower()
            code = 0
            if states:
                code = int(rng.choice(states))
                inp = "~" + str(code) + inp
            while len(inp) < MAX_LENGTH:
                lg = _logits(inp)[-1]
                z = lg - lg.max()
                p = np.exp(z)
                p /= p.sum()
                ch = rev_vocab[int(rng.choice(_V, p=p))]
                if ch == "!":
                    break
                inp = inp + ch
            # strip control prefix (~<code>?) and title-case
            name = inp.split("?", 1)[-1].strip().title()
            results.append((name, code))
        return results
    return MAX_LENGTH, generate


@app.cell
def _(geojson):
    # Lookup table: state name <-> model code, for selectable states only.
    name_to_code = {
        f["properties"]["ST_NM"]: f["properties"]["code"]
        for f in geojson["features"]
        if f["properties"]["code"] is not None
    }
    code_to_name = {v: k for k, v in name_to_code.items()}
    state_names = sorted(name_to_code.keys())
    return code_to_name, name_to_code, state_names


@app.cell
def _(geojson):
    # Project lon/lat -> SVG coords (equirectangular, fit to data bounds) and
    # emit one SVG path string per state. Precomputing in Python keeps the
    # widget JS trivial and dependency-free (no map tiles / external JS).
    _W, _H, _PAD = 440, 480, 8

    def _rings(geom):
        t = geom["type"]
        if t == "Polygon":
            return geom["coordinates"]
        if t == "MultiPolygon":
            return [ring for poly in geom["coordinates"] for ring in poly]
        return []

    _lons, _lats = [], []
    for _f in geojson["features"]:
        for _ring in _rings(_f["geometry"]):
            for _lon, _lat in _ring:
                _lons.append(_lon)
                _lats.append(_lat)
    _minx, _maxx = min(_lons), max(_lons)
    _miny, _maxy = min(_lats), max(_lats)
    _span = max(_maxx - _minx, _maxy - _miny)
    _scale = (min(_W, _H) - 2 * _PAD) / _span
    _ox = (_W - (_maxx - _minx) * _scale) / 2
    _oy = (_H - (_maxy - _miny) * _scale) / 2

    def _px(lon, lat):
        x = _ox + (lon - _minx) * _scale
        y = _oy + (_maxy - lat) * _scale  # flip: screen y grows downward
        return round(x, 1), round(y, 1)

    def _path(geom):
        parts = []
        for ring in _rings(geom):
            pts = [_px(lon, lat) for lon, lat in ring]
            if not pts:
                continue
            d = "M" + " L".join(f"{x},{y}" for x, y in pts) + "Z"
            parts.append(d)
        return " ".join(parts)

    map_states = [
        {
            "name": _f["properties"]["ST_NM"],
            "selectable": _f["properties"]["code"] is not None,
            "path": _path(_f["geometry"]),
        }
        for _f in geojson["features"]
    ]
    map_size = {"w": _W, "h": _H}
    return map_size, map_states


@app.cell
def _(mo):
    # Shared source of truth for selected state names. Both the map and the
    # dropdown read from and write to it via on_change, keeping them in sync
    # without a dependency cycle (mo.state no-ops on equal values).
    get_selected, set_selected = mo.state([])
    return get_selected, set_selected


@app.cell
def _(anywidget, map_size, map_states, mo, traitlets):
    # Custom clickable SVG map. Clicking a selectable state toggles it and syncs
    # the selected names back to Python via the `selected` traitlet. marimo's
    # altair_chart can't return selections for geoshape data (issue #5103), so
    # we own the interaction here.
    #
    # IMPORTANT: this cell does NOT depend on shared state, so state changes
    # never recreate the widget. That's what prevents a map<->state cycle.
    class _IndiaMap(anywidget.AnyWidget):
        _esm = """
        function render({ model, el }) {
          const states = model.get("states");
          const size = model.get("size");
          const NS = "http://www.w3.org/2000/svg";
          const svg = document.createElementNS(NS, "svg");
          svg.setAttribute("viewBox", `0 0 ${size.w} ${size.h}`);
          svg.style.width = "100%";
          svg.style.maxWidth = size.w + "px";
          svg.style.height = "auto";
          svg.style.display = "block";

          const fill = (s, on) =>
            !s.selectable ? "#e5e5e5" : on ? "#f97316" : "#94a3b8";

          const paths = {};
          const selected = new Set(model.get("selected"));

          states.forEach((s) => {
            const p = document.createElementNS(NS, "path");
            p.setAttribute("d", s.path);
            p.setAttribute("stroke", "#ffffff");
            p.setAttribute("stroke-width", "0.5");
            p.setAttribute("fill", fill(s, selected.has(s.name)));
            if (s.selectable) {
              p.style.cursor = "pointer";
              p.addEventListener("click", () => {
                if (selected.has(s.name)) selected.delete(s.name);
                else selected.add(s.name);
                p.setAttribute("fill", fill(s, selected.has(s.name)));
                model.set("selected", Array.from(selected).sort());
                model.save_changes();
              });
            }
            const title = document.createElementNS(NS, "title");
            title.textContent = s.name;
            p.appendChild(title);
            paths[s.name] = { el: p, s };
            svg.appendChild(p);
          });

          model.on("change:selected", () => {
            const sel = new Set(model.get("selected"));
            selected.clear();
            sel.forEach((n) => selected.add(n));
            Object.values(paths).forEach(({ el, s }) =>
              el.setAttribute("fill", fill(s, selected.has(s.name)))
            );
          });

          el.appendChild(svg);
        }
        export default { render };
        """
        states = traitlets.List().tag(sync=True)
        size = traitlets.Dict().tag(sync=True)
        selected = traitlets.List().tag(sync=True)

    # Created once, with an empty initial selection. Never recreated from state.
    map_ui = mo.ui.anywidget(
        _IndiaMap(states=map_states, size=map_size, selected=[])
    )
    return (map_ui,)


@app.cell
def _(map_ui, set_selected):
    # Map -> shared state. map_ui is never recreated by state changes, so this
    # cell only re-runs on an actual map click; writing state here does not
    # re-trigger it. No cycle.
    set_selected(sorted(map_ui.value.get("selected", [])))
    return


@app.cell
def _(get_selected, mo, set_selected, state_names):
    states_ui = mo.ui.multiselect(
        options=state_names,
        value=get_selected(),
        on_change=lambda v: set_selected(sorted(v)),
        label="States (leave empty for any region)",
    )
    start_ui = mo.ui.text(value="", label="Start with", placeholder="e.g. ka")
    count_ui = mo.ui.number(start=1, stop=25, step=1, value=8, label="How many")
    generate_btn = mo.ui.run_button(label="Generate")
    return count_ui, generate_btn, start_ui, states_ui


@app.cell
def _(get_selected, map_ui):
    # State -> map highlight (one-way). Pushes the shared selection into the
    # existing widget's traitlet only when it differs, so a map-originated
    # change (which already matches) is a no-op and can't feed back.
    _want = sorted(get_selected())
    if sorted(map_ui.widget.selected) != _want:
        map_ui.widget.selected = _want
    return


@app.cell
def _(get_selected):
    # Single source of truth; map and dropdown both write here.
    selected_names = sorted(get_selected())
    return (selected_names,)


@app.cell
def _(name_to_code, selected_names):
    selected_codes = [name_to_code[n] for n in selected_names if n in name_to_code]
    return (selected_codes,)


@app.cell
def _(
    code_to_name,
    count_ui,
    generate,
    generate_btn,
    mo,
    selected_codes,
    start_ui,
):
    # Only generate when the button is clicked; each click yields fresh names.
    # Always return a value (no mo.stop) so the layout that renders results_md
    # is never itself stopped.
    if not generate_btn.value:
        results_md = mo.md("_Press **Generate** to create names._")
    else:
        _pairs = generate(start_ui.value, int(count_ui.value), selected_codes)
        _items = []
        for _name, _code in _pairs:
            _state = code_to_name.get(_code, "")
            _items.append(
                f"- **{_name}**, {_state}" if _state else f"- **{_name}**"
            )
        results_md = mo.md("#### Generated names\n\n" + "\n".join(_items))
    return (results_md,)


@app.cell
def _(count_ui, generate_btn, map_ui, mo, results_md, start_ui, states_ui):
    # Results sit directly beneath the controls, next to the map.
    controls = mo.vstack(
        [states_ui, start_ui, count_ui, generate_btn, results_md]
    )
    mo.hstack([map_ui, controls], align="start", widths=[1, 1])
    return (controls,)


if __name__ == "__main__":
    app.run()
