"""Spectra and derivatives already computed elsewhere (``theory.cl_tables``).

Instead of a grid (``theory.cl_grid``, derivatives fitted here) the theory can
be read whole: fiducial C_ell, dC_ell/dtheta and, optionally, the covariance
the producer shipped with them. Two formats:

npz    one .npz with
           cls          (n_ell, n_spec)          C_ell (not D_ell)
           ell          (n_ell,)                 the multipoles of the rows
           derivatives  (n_ell, n_spec, n_par)   dC_ell/dtheta
           keys         (n_spec,)                'W1xW1', ... (either leg order)
           params       (n_par,)
           fiducials    (n_par,)  optional       used for null fiducials in model.parameters
           covariance   (n_ell, n_spec, n_spec)  optional
       e.g. {"format": "npz", "file": "tables.npz"}

class  CLASS / hi_class products written by an external script:
           cl_file           Cl.txt: ell, then one column per spectrum
           derivatives_file  .npy (parameter, spectrum, ell)
           ells_file         the multipoles of the derivatives
           covariance_file   optional .npy (spectrum, spectrum, ell)
           parameter_names   the names of the derivative rows; rename maps them
                             to the config's names ({"omega_BD": "omegaBD"})
           keys / fields     spectrum order of the columns (default: every pair
                             of ``fields``, default the forecast's fields)

Arrays come back indexed by ell like a grid (rows below the first multipole
of the table are zero), in the forecast's spectrum order. Parameters the
tables do not have get a zero derivative, so a case leaves them out (e.g.
the magnification biases of a density + RSD model). The shipped covariance
is used only with ``covariance.source: "shipped"``.
"""
from __future__ import annotations

import numpy as np

from . import grids


def _reverse(key: str) -> str:
    return "x".join(key.split("x")[::-1])


def _column(table_keys, key):
    if key in table_keys:
        return table_keys.index(key)
    if _reverse(key) in table_keys:
        return table_keys.index(_reverse(key))
    raise KeyError(f"the tables have no spectrum {key}")


def _raw(cfg, spec, fields):
    """(ell, cls (n_ell, n_spec), derivatives (n_ell, n_spec, n_par), table keys, params,
    fiducials dict, covariance (n_ell, n_spec, n_spec) or None) as stored."""
    fmt = spec.get("format", "npz")
    if fmt == "npz":
        with np.load(cfg.resolve(spec["file"]), allow_pickle=False) as d:
            ell = np.asarray(d["ell"], int)
            cls = np.asarray(d["cls"], float)
            der = np.asarray(d["derivatives"], float)
            keys = [str(k) for k in d["keys"]]
            params = [str(p) for p in d["params"]]
            fid = {}
            if "fiducials" in d.files and len(d["fiducials"]) == len(params):
                fid = dict(zip(params, map(float, d["fiducials"])))
            cov = np.asarray(d["covariance"], float) if "covariance" in d.files else None
        if spec.get("covariance_file"):
            cov = np.load(cfg.resolve(spec["covariance_file"]))
        return ell, cls, der, keys, params, fid, cov
    # hi_class products
    table = np.loadtxt(cfg.resolve(spec["cl_file"]))
    ell_cl = table[:, 0].astype(int)
    from .config import expand_fields
    keys = list(spec.get("keys") or grids.get_keys(expand_fields(spec["fields"]) if spec.get("fields") else fields))
    if table.shape[1] != len(keys) + 1:
        raise ValueError(f"{spec['cl_file']}: {table.shape[1] - 1} spectra, the keys list {len(keys)}")
    raw = np.load(cfg.resolve(spec["derivatives_file"]))
    ell_d = np.loadtxt(cfg.resolve(spec["ells_file"])).astype(int)
    rename = spec.get("rename", {})
    params = [rename.get(p, p) for p in spec["parameter_names"]]
    if raw.shape != (len(params), len(keys), len(ell_d)):
        raise ValueError(f"{spec['derivatives_file']}: shape {raw.shape}, expected (parameter, spectrum, ell) "
                         f"= ({len(params)}, {len(keys)}, {len(ell_d)})")
    common = np.intersect1d(ell_cl, ell_d)
    rows_cl = np.searchsorted(ell_cl, common)
    rows_d = np.searchsorted(ell_d, common)
    cls = table[rows_cl, 1:]
    der = np.transpose(raw[:, :, rows_d], (2, 1, 0))
    cov = None
    if spec.get("covariance_file"):
        cov = np.transpose(np.load(cfg.resolve(spec["covariance_file"]))[:, :, rows_d], (2, 0, 1))
    return common, cls, der, keys, params, {}, cov


def table_fiducials(cfg, spec) -> dict:
    """The fiducials stored with the tables ({} if none)."""
    return _raw(cfg, spec, cfg.all_fields)[5]


def load_tables(cfg, fields, parameters):
    """(cls dict indexed by ell, cube (ell, key, parameter), quality rows, covariance or None)
    for the spectra of ``fields``, in ``grids.get_keys(fields)`` order."""
    spec = cfg.theory["cl_tables"]
    ell, cls_t, der_t, tkeys, tparams, _, cov_t = _raw(cfg, spec, fields)
    if not np.array_equal(ell, np.arange(ell[0], ell[0] + len(ell))):
        raise ValueError("cl_tables: the multipoles must be consecutive")
    keys = grids.get_keys(fields)
    cols = [_column(tkeys, k) for k in keys]
    n_ell = int(ell[-1]) + 1
    cls = {"ls": np.arange(n_ell)}
    for k, c in zip(keys, cols):
        arr = np.zeros(n_ell)
        arr[ell] = cls_t[:, c]
        cls[k] = arr
    cube = np.zeros((n_ell, len(keys), len(parameters)))
    quality = []
    for j, p in enumerate(parameters):
        if p in tparams:
            cube[ell, :, j] = der_t[:, cols, tparams.index(p)]
            quality.append({"parameter": p, "source": "cl_tables"})
    covariance = None
    if cov_t is not None:
        covariance = np.zeros((n_ell, len(keys), len(keys)))
        covariance[ell] = cov_t[:, cols][:, :, cols]
    if not np.all(np.isfinite(cube)):
        raise ValueError("cl_tables: non-finite derivative")
    return cls, cube, quality, covariance
