"""End-to-end regenerate + deploy the JS-port page to divij-sinha.github.io.

Chains every step from the trained model to the live site directory:

  1. (optional, --retrain-source) export_weights.py + simplify_geojson.py
     -- models/best_model.pt + static/India-States.geojson -> static/*
     Slow (needs torch/shapely); only worth re-running after retraining
     the model or updating the source geojson.
  2. Promote static/ -> public/ (weights.npz, vocab.json,
     india-states.simplified.geojson) -- the notebook/JS port read from
     public/, static/ is the raw torch-dependent output.
  3. export_weights_json.py, export_map_paths.py, export_golden_logits.py
     -- regenerate all JS-port data files from the (possibly new) public/.
  4. node tests/test_logits_match.js -- hard gate. Refuses to deploy if
     the JS port doesn't match the Python reference within tolerance.
  5. build_site_js.py -- assemble site_js_build/.
  6. Copy site_js_build/ into ../divij-sinha.github.io/place-generator/,
     replacing its contents.

Usage:
  uv run python scripts/deploy_to_site.py                  # fast path
  uv run python scripts/deploy_to_site.py --retrain-source  # after retraining

Does not commit or push in the site repo -- review with `git status`/`git diff`
there and commit yourself.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ROOT.parent is normally the projects/ directory containing both repos as
# siblings, but this script may also run inside a git worktree
# (indian-place-generator/.worktrees/<name>/), where ROOT.parent is the
# worktrees/ container instead. Walk up to the nearest ancestor literally
# named indian-place-generator, then go one level above that.
def _find_projects_dir(start):
    d = start
    while d.name != "indian-place-generator":
        if d.parent == d:
            raise RuntimeError(f"no indian-place-generator ancestor above {start}")
        d = d.parent
    return d.parent


SITE_REPO = _find_projects_dir(ROOT) / "divij-sinha.github.io"
# Fixed subdirectory literal, never user-supplied -- safe to shutil.rmtree.
# Asserted explicitly since that rmtree is destructive and this script is
# meant to be re-run long after anyone remembers these details.
SITE_TARGET = SITE_REPO / "place-generator"
assert SITE_TARGET != SITE_REPO
assert SITE_REPO in SITE_TARGET.parents

PUBLIC_COPIES = [
    ("weights.npz", "static/weights.npz", "public/weights.npz"),
    ("vocab.json", "static/vocab.json", "public/vocab.json"),
    (
        "india-states.simplified.geojson",
        "static/india-states.simplified.geojson",
        "public/india-states.simplified.geojson",
    ),
]


def run(*args):
    print(f"\n$ {' '.join(args)}")
    subprocess.run(args, check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retrain-source",
        action="store_true",
        help="Also re-run export_weights.py + simplify_geojson.py first "
        "(needs torch/shapely; use after retraining the model or "
        "updating the source geojson).",
    )
    args = parser.parse_args()

    if not SITE_REPO.is_dir():
        sys.exit(f"Site repo not found at {SITE_REPO} -- expected as a sibling directory.")

    if args.retrain_source:
        run("uv", "run", "python", "scripts/export_weights.py")
        run("uv", "run", "python", "scripts/simplify_geojson.py")

    print("\n-- Promoting static/ -> public/ --")
    for label, src_rel, dst_rel in PUBLIC_COPIES:
        src, dst = ROOT / src_rel, ROOT / dst_rel
        if not src.is_file():
            sys.exit(
                f"{src} missing -- run with --retrain-source first to generate it."
            )
        shutil.copy2(src, dst)
        print(f"  {src_rel} -> {dst_rel}")

    run("uv", "run", "python", "scripts/export_weights_json.py")
    run("uv", "run", "python", "scripts/export_map_paths.py")
    run("uv", "run", "python", "scripts/export_golden_logits.py")

    print("\n-- Verifying JS port matches Python (hard gate) --")
    result = subprocess.run(["node", "tests/test_logits_match.js"], cwd=ROOT)
    if result.returncode != 0:
        sys.exit(
            "\nJS/Python equivalence test FAILED -- refusing to deploy. "
            "The JS port no longer matches the reference model; fix js/model.js "
            "before retrying."
        )

    run("uv", "run", "python", "scripts/build_site_js.py")

    print(f"\n-- Copying site_js_build/ -> {SITE_TARGET} --")
    if SITE_TARGET.exists():
        shutil.rmtree(SITE_TARGET)
    shutil.copytree(ROOT / "site_js_build", SITE_TARGET)
    print(f"  wrote {SITE_TARGET}")

    print(
        f"\nDone. Review with `git status`/`git diff` in {SITE_REPO} and commit "
        "there yourself -- this script does not commit or push."
    )


if __name__ == "__main__":
    main()
