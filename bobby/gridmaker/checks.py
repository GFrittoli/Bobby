"""Checks on grids: compare two grids point by point, and how linear the steps are.

    compare(a, b, "Omegam", 0.003)  -> {family: max |a - b| / |b|} for TT.., PxP, GC, WL, crosses
    linearity(grid, "Omegam")       -> how far D(eps) is from a quadratic in eps (relative)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import stepping


def _load(grid, param, eps):
    folder = "fiducial" if eps == 0 else param
    name = stepping.point_name(eps) + ".npz"
    out = {}
    for kind in ("unlensed", "lensed"):
        f = Path(grid) / folder / kind / name
        if f.exists():
            with np.load(f) as d:
                out.update({(k if kind == "unlensed" or k not in out else k): d[k] for k in d.files})
    return out


def family(key: str, fields: dict | None = None) -> str:
    a, b = key.split("x")

    def kind(f):
        if f in ("T", "E", "B"):
            return "CMB"
        if f == "P":
            return "phi"
        if fields and f in fields:
            return {"counts": "GC", "lensing": "WL"}[fields[f]["kind"]]
        return "W"
    ka, kb = sorted((kind(a), kind(b)))
    return ka if ka == kb else f"{ka} x {kb}"


def compare(a, b, param="fiducial", eps=0.0, lmin=2, lmax=None, fields=None) -> dict:
    """Largest relative difference of grid a against grid b at one point, per family of spectra."""
    da, db = _load(a, param, eps), _load(b, param, eps)
    ls = np.asarray(db["ls"])
    hi = min(int(np.asarray(da["ls"])[-1]), int(ls[-1]), lmax or 10 ** 9)
    keep = (ls >= lmin) & (ls <= hi)
    out = {}
    for k in sorted(set(da) & set(db) - {"ls"}):
        if k == "BxB":
            continue
        x, y = np.asarray(da[k])[:len(ls)][keep], np.asarray(db[k])[keep]
        scale = np.maximum(np.abs(y), 1e-3 * np.max(np.abs(y)) + 1e-300)
        out.setdefault(family(k, fields), []).append(float(np.max(np.abs(x - y) / scale)))
    return {f: max(v) for f, v in out.items()}


def linearity(grid, param, eps=(-0.03, -0.018, -0.006, -0.003, 0.003, 0.006, 0.018, 0.03), key=None) -> float:
    """Max over l (and spectra) of |D(eps) - quadratic fit| / |D(0)|: small means the steps are clean."""
    fid = _load(grid, "fiducial", 0.0)
    keys = [key] if key else [k for k in fid if k != "ls" and k != "BxB"]
    e = np.array(sorted(list(eps) + [0.0]))
    worst = 0.0
    for k in keys:
        rows = np.array([np.asarray(_load(grid, param, x)[k]) if x != 0 else np.asarray(fid[k]) for x in e])
        coef = np.polyfit(e, rows, 2)
        fit = np.array([np.polyval(coef[:, j], e) for j in range(rows.shape[1])]).T
        scale = np.maximum(np.abs(rows[e == 0][0]), 1e-3 * np.max(np.abs(rows[e == 0][0])) + 1e-300)
        worst = max(worst, float(np.max(np.abs(rows - fit) / scale)))
    return worst
