"""Offline, one-time (or whenever the geojson changes): precompute SVG path
strings for each state, same projection as app_marimo.py's map-widget cell.
Output is consumed directly by the JS port (no client-side projection math
needed) AND serves as the fixture asserting the projection is correct.

  uv run python scripts/export_map_paths.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN_GEOJSON = ROOT / "public" / "india-states.simplified.geojson"
OUT = ROOT / "public" / "map_paths.json"

W, H, PAD = 440, 480, 8


def rings(geom):
    t = geom["type"]
    if t == "Polygon":
        return geom["coordinates"]
    if t == "MultiPolygon":
        return [ring for poly in geom["coordinates"] for ring in poly]
    return []


def main():
    geojson = json.loads(IN_GEOJSON.read_text())

    lons, lats = [], []
    for f in geojson["features"]:
        for ring in rings(f["geometry"]):
            for lon, lat in ring:
                lons.append(lon)
                lats.append(lat)
    minx, maxx = min(lons), max(lons)
    miny, maxy = min(lats), max(lats)
    span = max(maxx - minx, maxy - miny)
    scale = (min(W, H) - 2 * PAD) / span
    ox = (W - (maxx - minx) * scale) / 2
    oy = (H - (maxy - miny) * scale) / 2

    def px(lon, lat):
        x = ox + (lon - minx) * scale
        y = oy + (maxy - lat) * scale  # flip: screen y grows downward
        return round(x, 1), round(y, 1)

    def path(geom):
        parts = []
        for ring in rings(geom):
            pts = [px(lon, lat) for lon, lat in ring]
            if not pts:
                continue
            d = "M" + " L".join(f"{x},{y}" for x, y in pts) + "Z"
            parts.append(d)
        return " ".join(parts)

    states = [
        {
            "name": f["properties"]["ST_NM"],
            "selectable": f["properties"]["code"] is not None,
            "code": f["properties"]["code"],
            "path": path(f["geometry"]),
        }
        for f in geojson["features"]
    ]

    out = {"size": {"w": W, "h": H}, "states": states}
    OUT.write_text(json.dumps(out))
    print(f"wrote {OUT} ({len(states)} states)")


if __name__ == "__main__":
    main()
