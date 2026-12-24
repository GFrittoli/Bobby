"""Make a grid of spectra for Bobby with CAMB, EFTCAMB, CLASS or hi_class.

    python make_grid.py spec.json                  # run (resumes: points on disk are skipped)
    python make_grid.py spec.json --dry-run        # what would run
    python make_grid.py spec.json --workers 4      # at most 4 points at once
    python make_grid.py spec.json --pk-lin         # only the fiducial linear P(k, z) (for kmax_nl cuts)
    python make_grid.py --presets                  # the model and survey presets
    python make_grid.py --compare GRID_A GRID_B [PARAM EPS]   # largest relative differences

The spec format is documented in bobby/gridmaker/spec.py and FEATURES.md
(section 14d); examples are in configs/grids/. The finished grid has a
grid_meta.json and a Bobby config in <grid>/examples/, which Bobby's GUI
lists under step 1.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bobby.gridmaker import checks  # noqa: E402
from bobby.gridmaker.runner import Grid  # noqa: E402
from bobby.gridmaker.spec import Spec, presets  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", nargs="?", help="grid spec (.json)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--presets", action="store_true")
    ap.add_argument("--compare", nargs="+", metavar="ARG")
    ap.add_argument("--pk-lin", action="store_true",
                    help="only write the fiducial linear P(k, z) (fiducial/pk_lin.npz) of the spec's grid")
    a = ap.parse_args()
    if a.presets:
        for kind in ("model", "survey"):
            print(f"{kind} presets:")
            for name, note in presets(kind).items():
                print(f"  {name:22s} {note[:100]}")
        return
    if a.compare:
        grid_a, grid_b = a.compare[:2]
        param = a.compare[2] if len(a.compare) > 2 else "fiducial"
        eps = float(a.compare[3]) if len(a.compare) > 3 else 0.0
        meta = Path(grid_a) / "grid_meta.json"
        fields = json.loads(meta.read_text()).get("fields") if meta.exists() else None
        for fam, d in checks.compare(grid_a, grid_b, param, eps, fields=fields).items():
            print(f"  {fam:12s} {d:.2e}")
        return
    if not a.spec:
        ap.error("give a spec file (or --presets / --compare)")
    grid = Grid(Spec(a.spec))
    if a.pk_lin:
        print(grid.write_linear_pk())
        return
    if a.dry_run:
        todo = grid.todo()
        print(f"{grid.out}: {len(grid.spec.jobs())} points, {len(todo)} to run")
        for p, e in todo:
            print(f"  {p:10s} {e:+.4f}")
        return
    result = grid.run(max_workers=a.workers)
    if result["failed"]:
        print(f"{len(result['failed'])} points failed: run the same command again to retry them")
        sys.exit(1)


if __name__ == "__main__":
    main()
