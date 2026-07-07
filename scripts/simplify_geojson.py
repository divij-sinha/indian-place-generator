"""Offline, one-time: simplify India-States.geojson for the static web page.

- Douglas-Peucker simplification (topology-ish, per-geometry) via shapely.
- Attaches a `code` property mapping each state to the model's state_code,
  reconciling the geojson's ST_NM spellings with utils.state_code.
- States with no model code (e.g. Telangana, absent from 2011 census codes)
  get code=null and are rendered non-selectable by the notebook.

  uv run python scripts/simplify_geojson.py
"""

import json
import sys
from pathlib import Path

from shapely.geometry import mapping, shape

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils import state_code  # noqa: E402

SRC = ROOT / "static" / "India-States.geojson"  # noqa: E402
OUT = ROOT / "static" / "india-states.simplified.geojson"

# Douglas-Peucker tolerance in degrees. ~0.02 keeps state shapes recognizable
# while shrinking the file by ~50x. Bump down for more detail, up for smaller.
TOLERANCE = 0.02

# geojson ST_NM -> utils.state_code key (only where spellings differ).
NAME_FIXES = {
    "Andaman & Nicobar Island": "Andaman & Nicobar Islands",
    "Arunanchal Pradesh": "Arunachal Pradesh",
    "Dadara & Nagar Havelli": "Dadra & Nagar Haveli",
    "NCT of Delhi": "Nct Of Delhi",
    "Telangana": None,  # no 2011 census code -> non-selectable
}


def code_for(st_nm):
    key = NAME_FIXES.get(st_nm, st_nm)
    if key is None:
        return None
    return state_code.get(key)


def main():
    data = json.load(open(SRC))
    out_features = []
    unmatched = []
    for feat in data["features"]:
        name = feat["properties"]["ST_NM"]
        geom = shape(feat["geometry"]).simplify(TOLERANCE, preserve_topology=True)
        code = code_for(name)
        if code is None and NAME_FIXES.get(name, name) is not None:
            unmatched.append(name)
        out_features.append(
            {
                "type": "Feature",
                "properties": {"ST_NM": name, "code": code},
                "geometry": mapping(geom),
            }
        )

    out = {"type": "FeatureCollection", "features": out_features}
    with open(OUT, "w") as f:
        json.dump(out, f)

    size_kb = OUT.stat().st_size / 1024
    print(f"wrote {OUT} ({size_kb:.0f} KB), {len(out_features)} features")
    matched = sum(1 for f in out_features if f["properties"]["code"] is not None)
    print(f"  {matched} states mapped to a model code")
    if unmatched:
        print(f"  WARNING unmatched (no code, not expected): {unmatched}")


if __name__ == "__main__":
    main()
