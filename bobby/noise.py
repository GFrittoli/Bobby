"""Noise power spectrum of every field, from the ``noise`` block of each probe.

Methods (all dimensionless C_ell, like the spectra of the grid):

file   a plain curve file: .txt / .dat (columns: ell, N  — or ell, N_1, …, N_n, one per field)
       or .npy (N indexed by ell, or an array (n_ell, n_fields)), no "block" needed::

         {"method": "file", "file": "my_noise.txt"}
       or an .npz holding one dict per block ('planck', 'SO', 'S4',
       'euclid', ...), each mapping a name to an array indexed by ell::

         {"method": "file", "file": "...", "block": "SO",
          "keys": {"T": "T-T", "E": "E-E", "P": "phi-phi"}}           (CMB)
         {"method": "file", "file": "...", "block": "euclid",
          "key": "G1-G1"}                          (same noise for every bin)
         {"method": "file", ..., "key_pattern": "G{i}-G{i}"}   (bin i, from 1)
         {"method": "file", ..., "key_pattern": "G{i0}-G{i0}"} (bin i0, from 0: the
                                   per-bin keys G0..G12, L0..L12)
       Arrays are indexed by ell; add "first_ell": 2 if a file starts at ell = 2.

shot   galaxy shot noise 1/n_i, n_i the number density of bin i per steradian::
         {"method": "shot", "n_gal_arcmin2": 30}   (split equally over the bins)
         {"method": "shot", "n_gal_arcmin2_per_bin": [...]}

shape  weak-lensing shape noise sigma_e^2 / n_i::
         {"method": "shape", "n_gal_arcmin2": 30, "sigma_e": 0.3}

white  CMB temperature/polarisation white noise with a Gaussian beam,
       N_ell = (Delta / T_cmb)^2 exp(ell(ell+1) theta^2 / (8 ln 2))::
         {"method": "white", "T_uK_arcmin": 6, "P_uK_arcmin": 8.5,
          "beam_fwhm_arcmin": 1.4}                 (T_cmb = 2.7255e6 uK)
       (the lensing field P needs a reconstruction-noise file)

constant  the same value at every ell, in steradian (e.g. a shot noise 1/n
          taken from a paper):
         {"method": "constant", "value": 4.5311138e-8}      (every field)
         {"method": "constant", "value": [...]}             (one per field)

zero   no noise.

Any method: "factor": 2.0 multiplies the noise (e.g. a pessimistic lensing noise).
"""
from __future__ import annotations

import numpy as np

ARCMIN2_PER_SR = (180.0 * 60.0 / np.pi) ** 2
T_CMB_UK = 2.7255e6


def _file_block(cfg, spec):
    with np.load(cfg.resolve(spec["file"]), allow_pickle=True, encoding="latin1") as data:
        if spec["block"] not in data.files:
            raise KeyError(f"noise file {spec['file']} has no block {spec['block']!r}; "
                           f"it has {data.files}")
        return data[spec["block"]].item()


def _fit(values, n_ell, what, first_ell=0):
    values = np.asarray(values, float)
    if first_ell:                      # the file starts at ell = first_ell: pad with zeros
        values = np.concatenate((np.zeros(int(first_ell)), values))
    if len(values) < n_ell:
        raise ValueError(f"noise {what} stops at ell={len(values) - 1}, ell={n_ell - 1} is needed")
    return values[:n_ell]


def probe_noise(cfg, probe, n_ell: int) -> dict:
    """{field: N_ell} for the fields of one probe (times ``factor``, default 1)."""
    factor = float(probe.spec["noise"].get("factor", 1.0))
    out = _probe_noise(cfg, probe, n_ell)
    return out if factor == 1.0 else {f: factor * v for f, v in out.items()}


def _probe_noise(cfg, probe, n_ell: int) -> dict:
    spec = probe.spec["noise"]
    method = spec["method"]
    fields = probe.fields
    ell = np.arange(n_ell, dtype=float)
    if method == "zero":
        return {f: np.zeros(n_ell) for f in fields}
    if method == "file" and "block" not in spec:
        return _curve_file(cfg, spec, fields, n_ell, probe.name)
    if method == "file":
        block = _file_block(cfg, spec)
        out = {}
        for i, f in enumerate(fields, start=1):
            if probe.kind == "cmb":
                key = spec["keys"][f]
            elif "key_pattern" in spec:
                key = spec["key_pattern"].format(i=i, i0=i - 1)
            else:
                key = spec["key"]
            if key not in block:
                raise KeyError(f"noise block {spec['block']!r} has no {key!r}")
            out[f] = _fit(block[key], n_ell, f"{spec['block']}/{key}", spec.get("first_ell", 0))
        return out
    if method == "constant":
        values = spec["value"]
        values = [values] * len(fields) if np.isscalar(values) else list(values)
        if len(values) != len(fields):
            raise ValueError(f"probe {probe.name}: {len(values)} noise values for {len(fields)} fields")
        return {f: np.full(n_ell, float(v)) for f, v in zip(fields, values)}
    if method in ("shot", "shape"):
        if "n_gal_arcmin2_per_bin" in spec:
            n_bin = np.asarray(spec["n_gal_arcmin2_per_bin"], float)
            if len(n_bin) != len(fields):
                raise ValueError(f"probe {probe.name}: {len(n_bin)} densities for {len(fields)} bins")
        else:
            n_bin = np.full(len(fields), float(spec["n_gal_arcmin2"]) / len(fields))
        n_sr = n_bin * ARCMIN2_PER_SR
        factor = float(spec["sigma_e"]) ** 2 if method == "shape" else 1.0
        return {f: np.full(n_ell, factor / n) for f, n in zip(fields, n_sr)}
    if method == "white":
        theta = np.radians(float(spec.get("beam_fwhm_arcmin", 0.0)) / 60.0)
        beam = np.exp(ell * (ell + 1.0) * theta ** 2 / (8.0 * np.log(2.0)))
        out = {}
        for f in fields:
            if f == "P":
                raise ValueError(f"probe {probe.name}: white noise is for T and E; "
                                 "give the lensing reconstruction noise of P with a file")
            depth = spec["T_uK_arcmin"] if f == "T" else spec.get("P_uK_arcmin", np.sqrt(2) * spec["T_uK_arcmin"])
            delta = np.radians(float(depth) / 60.0) / T_CMB_UK
            out[f] = delta ** 2 * beam
        return out
    raise ValueError(f"unknown noise method {method!r}")


def _curve_file(cfg, spec, fields, n_ell, probe):
    """Noise from a plain curve file: the same curve for every field, or one column per field."""
    path = cfg.resolve(spec["file"])
    if path.suffix == ".npy":
        arr = np.load(path)
        ell = None
    else:
        table = np.loadtxt(path)
        table = table[:, None] if table.ndim == 1 else table
        if table.shape[1] >= 2:
            ell, arr = table[:, 0].astype(int), table[:, 1:]
        else:
            ell, arr = None, table[:, 0]
    arr = np.asarray(arr, float)
    arr = arr[:, None] if arr.ndim == 1 else arr
    if ell is not None:                          # put the rows at their multipoles
        full = np.zeros((int(ell.max()) + 1, arr.shape[1]))
        full[ell] = arr
        arr = full
    if arr.shape[1] not in (1, len(fields)):
        raise ValueError(f"probe {probe}: {path.name} has {arr.shape[1]} noise columns for {len(fields)} fields")
    out = {}
    for i, f in enumerate(fields):
        out[f] = _fit(arr[:, 0 if arr.shape[1] == 1 else i], n_ell, f"{path.name}", spec.get("first_ell", 0))
    return out


def field_noise(cfg, field_probe, n_ell: int) -> np.ndarray:
    """Noise of every (field, probe) of a case, shape (n_fields, n_ell)."""
    cache = {}
    rows = []
    for f, probe in field_probe:
        if probe.name not in cache:
            cache[probe.name] = probe_noise(cfg, probe, n_ell)
        rows.append(cache[probe.name][f])
    return np.asarray(rows)
