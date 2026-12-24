"""Supernova (Hubble diagram) Fisher matrix.

Observable: apparent magnitude m(z) = 5 log10(d_L(z)/Mpc) + 25 + M, with M an
absolute-magnitude offset (a nuisance parameter).

    F_ij = (dm/dtheta_i)^T C^-1 (dm/dtheta_j)

Sample (``sample.survey``):

des       DES-SN5YR: HD table + systematic covariance; C = C_sys + diag(MUERR_FINAL^2)
          (the released 'STAT+SYS' file holds the systematic part only).
          Keys: dir, muerr_cut (default 0.5).
pantheon  Pantheon+SH0ES: the released STAT+SYS covariance already includes the
          statistical term. Keys: dir, zmin (0.01), drop_calibrators (true).
          For rescaling, C_stat is read from the STATONLY file and C_sys = C - C_stat.
custom    {"survey": "custom", "z": [...] or "file.npy", "covariance": "cov.npy"}
          or "sigma_mu": 0.15 (diagonal), optional "systematic": "csys.npy".

Rescaling to a larger survey (``rescale``, optional), N_target supernovae:

stat      C = C_sys + (N/N_target) C_stat   statistical errors average down (default)
fisher    F = (N_target/N) F(C_sys + C_stat)  everything averages down (optimistic)
statonly  C = (N/N_target) C_stat           no systematics

Derivatives: cosmological parameters from the d_L stencil (``theory.sn_grid``:
one .npy per parameter, (n_eps, n_sn)); dm/dM = 1; with ``analytic_H0``
dm/dH0 = -5/(ln 10 H0) (d_L ~ 1/H0 at fixed Omega_m). Parameters that do not
have no d_L file get a zero derivative (reported); ``null_parameters`` forces
a zero derivative even where a file exists (e.g. Omega_b, sigma8, n_s, whose
d_L columns are round-off).
"""
from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import derivatives as dv
from . import grids


@dataclass
class Sample:
    name: str
    z: np.ndarray
    cov: np.ndarray              # total covariance as observed
    c_sys: np.ndarray | None     # systematic part (for rescaling)
    stat_var: np.ndarray | None  # diagonal statistical variance, if that is its form
    c_stat: np.ndarray | None    # full statistical covariance (Pantheon+)
    notes: list = field(default_factory=list)

    @property
    def n(self):
        return len(self.z)


def _read_flat(path, gz=False):
    opener = gzip.open if gz else open
    with opener(path, "rt") as fh:
        n = int(fh.readline())
        flat = np.array([float(line) for line in fh])
    if flat.size != n * n:
        raise ValueError(f"{path}: header says {n}x{n}, found {flat.size} entries")
    return flat.reshape(n, n)


def load_sample(cfg, spec) -> Sample:
    survey = spec["survey"]
    if survey == "des":
        d = cfg.resolve(spec["dir"])
        csv = pd.read_csv(d / "DES-SN5YR_HD+MetaData.csv")
        csys = _read_flat(d / "STAT+SYS.txt.gz", gz=True)
        ordered = csv.sort_values(by="zHD", ascending=True)
        cut = spec.get("muerr_cut", 0.5)
        if cut is not None:
            ordered = ordered[ordered["MUERR_FINAL"] <= cut]
        idx = ordered.index.values
        c_sys = csys[idx, :][:, idx]
        stat = ordered["MUERR_FINAL"].values ** 2
        return Sample("DES-SN5YR", ordered["zHD"].values, c_sys + np.diag(stat), c_sys, stat, None,
                      [f"{len(csv)} SNe released, {len(idx)} used (MUERR_FINAL <= {cut})",
                       "C = C_sys(released) + diag(MUERR_FINAL^2)"])
    if survey == "pantheon":
        d = cfg.resolve(spec["dir"])
        df = pd.read_csv(d / "Pantheon+SH0ES.dat", sep=r"\s+")
        full = _read_flat(d / "Pantheon+SH0ES_STAT+SYS.cov")
        full = 0.5 * (full + full.T)
        keep = np.ones(len(df), bool)
        if spec.get("drop_calibrators", True):
            keep &= df["IS_CALIBRATOR"].values.astype(int) == 0
        zmin = spec.get("zmin", 0.01)
        if zmin is not None:
            keep &= df["zHD"].values > zmin
        idx = np.flatnonzero(keep)
        idx = idx[np.argsort(df["zHD"].values[idx])]
        cov = full[np.ix_(idx, idx)]
        c_stat = c_sys = None
        stat_file = d / "Pantheon+SH0ES_STATONLY.cov"
        if spec.get("rescalable", True) and stat_file.exists():
            st = _read_flat(stat_file)
            c_stat = 0.5 * (st + st.T)[np.ix_(idx, idx)]
            c_sys = cov - c_stat
        return Sample("Pantheon+", df["zHD"].values[idx], cov, c_sys, None, c_stat,
                      [f"{len(df)} SNe released, {len(idx)} used (no calibrators, z > {zmin})",
                       "C = STAT+SYS as released"])
    if survey == "custom":
        z = np.load(cfg.resolve(spec["z"])) if isinstance(spec["z"], str) else np.asarray(spec["z"], float)
        if "covariance" in spec:
            cov = np.load(cfg.resolve(spec["covariance"]))
            stat_var, c_sys = None, None
        else:
            stat_var = np.full(len(z), float(spec["sigma_mu"]) ** 2)
            c_sys = np.load(cfg.resolve(spec["systematic"])) if "systematic" in spec else np.zeros((len(z), len(z)))
            cov = c_sys + np.diag(stat_var)
        return Sample("custom", z, cov, c_sys, stat_var, None, ["custom sample"])
    raise ValueError(f"unknown SN survey {survey!r}")


def rescaled(sample: Sample, spec):
    """(covariance, Fisher multiplier) for the ``rescale`` block, or as observed."""
    if not spec:
        return sample.cov, 1.0
    n_t, mode = int(spec["n_target"]), spec["mode"]
    k = float(spec.get("sys_factor", 1.0))
    ratio = sample.n / n_t
    if sample.stat_var is not None:
        stat = np.diag(sample.stat_var)
    elif sample.c_stat is not None:
        stat = sample.c_stat
    else:
        raise ValueError(f"{sample.name}: rescaling needs the statistical and systematic parts")
    if mode == "statonly":
        return ratio * stat, 1.0
    if mode == "fisher":
        return sample.c_sys * k + stat, n_t / sample.n
    return sample.c_sys * k + ratio * stat, 1.0


def magnitude_derivatives(cfg, probe, sample, parameters):
    """dm/dtheta for every parameter, rows in ``parameters`` order. Returns (D, sources)."""
    spec = probe.spec
    fid = cfg.fiducials
    offset = spec["magnitude_offset"]["name"]
    grid_cfg = cfg.theory.get("sn_grid", {})
    files = grid_cfg.get("files", {})
    null = spec["null_parameters"]
    D = np.zeros((len(parameters), sample.n))
    sources = {}
    for i, p in enumerate(parameters):
        if p == offset:
            D[i] = 1.0
            sources[p] = "analytic: dm/dM = 1"
            continue
        if p == "H0" and spec["analytic_H0"]:
            D[i] = -5.0 / (np.log(10.0) * fid["H0"])
            sources[p] = "analytic: dm/dH0 = -5/(ln10 H0)"
            continue
        if p in null:
            sources[p] = "null_parameters: derivative set to 0"
            continue
        stencil = None
        if grid_cfg:
            stencil = grids.load_dl_stencil(cfg.resolve(grid_cfg["path"]), files.get(p, p), sample.z)
        if stencil is None:
            sources[p] = "no d_L file: derivative 0"
            continue
        mag = 5.0 * np.log10(stencil) + 25.0 + float(spec["magnitude_offset"]["fiducial"])
        eps_p, is_abs = grids.param_steps(grid_cfg, p)
        d, r2 = dv.stencil_derivative(mag, fid[p], eps_p, cfg.derivatives, absolute=is_abs)
        D[i] = d
        extra = f", median R2 {np.median(r2):.6f}" if r2 is not None else ""
        sources[p] = f"d_L grid ({cfg.derivatives['method']}{extra})"
    return D, sources


def sn_fisher(cfg, probe, parameters):
    """Fisher matrix of one SN probe in ``parameters`` order, plus a report dict."""
    sample = load_sample(cfg, probe.spec["sample"])
    D, sources = magnitude_derivatives(cfg, probe, sample, parameters)
    cov, multiplier = rescaled(sample, probe.spec["rescale"])
    F = D @ np.linalg.inv(cov) @ D.T * multiplier
    F = 0.5 * (F + F.T)
    n_target = probe.spec["rescale"]["n_target"] if probe.spec["rescale"] else sample.n
    return F, {"sample": sample.name, "n_observed": sample.n, "n_forecast": n_target,
               "rescale": probe.spec["rescale"], "notes": sample.notes, "derivatives": sources,
               "z": sample.z, "D": D, "sigma_observed": np.sqrt(np.diag(sample.cov)),
               "sigma_forecast": np.sqrt(np.diag(cov) / multiplier)}
