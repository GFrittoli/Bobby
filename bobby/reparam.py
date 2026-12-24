"""Change of parameter basis of a Fisher matrix with a Jacobian.

A grid made in the code's own inputs (gridmaker ``"basis": "camb"``)

    p = (ombh2, omch2, H0 or theta = 100 theta_MC, As, ns, tau, <model>, <nuisances>, M, ...)

gives F_p. The standard basis is

    q = (Omegab, Omegam, H0, sigma8, ns, tau, <model>, <nuisances>, M, ...)

with Omegab = ombh2 / h^2, Omegam = (ombh2 + omch2 [+ omnuh2]) / h^2, h = H0 / 100, sigma8 = sigma8(p) and,
in the theta basis, H0 = H0(p) (ombh2, omch2, theta and model parameters such as eps2_0 move it)
(every p that changes the linear amplitude: As, ombh2, omch2, H0, ns, and model parameters such as eps2_0).
Every other parameter maps to itself. With K = dq/dp at the fiducial,

    F_q = K^-T F_p K^-1        (the chain rule on the derivatives, dC/dq = dC/dp dp/dq)

This is exact for a Fisher matrix (only first derivatives at the fiducial enter). Marginalised errors of
a parameter that is the same function in both bases (H0, ns, tau, eps2_0, ...) do not change; conditional
("others fixed") errors and fixing do, because "fixed sigma8" and "fixed A_s" are different directions:
fix parameters after the change of basis, in the basis you report.

dsigma8/dp comes from the sigma8 of every grid point (grid_meta.json "derived"), fitted like the spectra:
a quadratic in eps through the 9 points, slope at eps = 0 divided by the fiducial of p.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

NU_MASS_OVER_OMEGA_H2 = 93.14
RENAME = {"ombh2": "Omegab", "omch2": "Omegam", "As": "sigma8", "theta": "H0"}


def derived_gradient(grid_dir, quantity: str = "sigma8") -> dict:
    """{p: d quantity / dp} at the fiducial (quantity sigma8 or H0), from grid_meta.json "derived" (points with NaN
    left out): a quadratic in eps through the points, slope at eps = 0 (divided by the fiducial of p unless the
    steps of p are absolute)."""
    meta = json.loads((Path(grid_dir) / "grid_meta.json").read_text())
    out = {}
    for p, d in meta.get("derived", {}).get(quantity, {}).items():
        eps, y = np.asarray(d["eps"], float), np.asarray(d[quantity], float)
        ok = np.isfinite(y)
        if ok.sum() < 3:
            if quantity == "H0":
                continue
            raise ValueError(f"{quantity} of the grid points of {p}: fewer than 3 points")
        c = np.polyfit(eps[ok], y[ok], 2)
        out[p] = float(c[1]) if d.get("absolute") else float(c[1]) / float(d["value"])
    return out


def sigma8_gradient(grid_dir) -> dict:
    return derived_gradient(grid_dir, "sigma8")


def camb_to_standard(params, fid: dict, ds8: dict, mnu: float = 0.06, omegam_includes_nu: bool = True,
                     dh0: dict | None = None, h0_fid: float | None = None):
    """(new parameter names, new fiducials, K = dq/dp) for the parameter list ``params`` of a camb-basis Fisher.

    p: ombh2, omch2, H0 or theta (100 theta_MC; H0 then derived), As, ...  ->  q: Omegab, Omegam, H0, sigma8, ...
    fid: fiducials of p; ds8: {p: dsigma8/dp} with ds8["_fid"] the fiducial sigma8; dh0: {p: dH0/dp} (theta basis)
    and h0_fid. With g = dH0/dp (the unit vector of H0 in the H0 basis):
        dOmegab = d ombh2 / h^2 - 2 Omegab g / H0,   dOmegam = (d ombh2 + d omch2) / h^2 - 2 Omegam g / H0."""
    params = list(params)
    n = len(params)
    theta_basis = "theta" in params
    for need in ("ombh2", "omch2", "As", "theta" if theta_basis else "H0"):
        if need not in params:
            raise ValueError(f"camb basis needs {need} in the Fisher matrix")
    i = {p: k for k, p in enumerate(params)}
    if theta_basis:
        if dh0 is None or h0_fid is None:
            raise ValueError("theta basis: dH0/dp of the grid points is needed (grid_meta derived.H0)")
        H0 = float(h0_fid)
        g = np.zeros(n)
        for q, v in dh0.items():
            if q in i:
                g[i[q]] = v
    else:
        H0 = fid["H0"]
        g = np.zeros(n)
        g[i["H0"]] = 1.0
    h = H0 / 100.0
    onu = mnu / NU_MASS_OVER_OMEGA_H2 if omegam_includes_nu else 0.0
    wb, wc = fid["ombh2"], fid["omch2"]
    Ob, Om = wb / h ** 2, (wb + wc + onu) / h ** 2
    K = np.eye(n)
    new, newfid = [], []
    for k, p in enumerate(params):
        if p == "ombh2":                          # Omegab = ombh2 / h^2
            K[k] = -2 * Ob * g / H0
            K[k, i["ombh2"]] += 1 / h ** 2
            new.append("Omegab"); newfid.append(Ob)
        elif p == "omch2":                        # Omegam = (ombh2 + omch2 + omnuh2) / h^2
            K[k] = -2 * Om * g / H0
            K[k, i["ombh2"]] += 1 / h ** 2
            K[k, i["omch2"]] += 1 / h ** 2
            new.append("Omegam"); newfid.append(Om)
        elif p in ("H0", "theta"):                # H0 (derived in the theta basis)
            K[k] = g
            new.append("H0"); newfid.append(H0)
        elif p == "As":                           # sigma8 = sigma8(p)
            K[k] = 0.0
            for q, v in ds8.items():
                if q in i:
                    K[k, i[q]] = v
            new.append("sigma8"); newfid.append(ds8["_fid"])
        else:
            new.append(p); newfid.append(fid[p])
    return new, np.asarray(newfid), K


def transform(F, K):
    """F_q = K^-T F_p K^-1."""
    Ki = np.linalg.inv(K)
    return Ki.T @ F @ Ki


def convert_run(run_dir, grid_dir, out_name: str = "fishers_standard", fix=()):
    """Every fishers/<case>.npz of a Bobby run (made on a camb-basis grid) -> <out_name>/<case>.npz in the
    standard basis (Fish_tot, Fish_prior, Fish_cl, Fish_sn transformed; the prior is transformed too) and
    <out_name>/sigma_summary.csv. Parameters fixed in the run are put back at the fiducial (rows/columns of the
    full matrix are kept by Bobby), the change of basis is done on the full matrix, then ``fix`` (names in
    the standard basis, default: the run's fixed list renamed) is applied."""
    run_dir, grid_dir = Path(run_dir), Path(grid_dir)
    meta = json.loads((grid_dir / "grid_meta.json").read_text())
    ds8 = sigma8_gradient(grid_dir)
    ds8["_fid"] = meta["cosmology"]["sigma8_fid"]
    dh0 = derived_gradient(grid_dir, "H0") if meta["cosmology"].get("theta_mc") is not None else None
    out = run_dir / out_name
    out.mkdir(exist_ok=True)
    rows = []
    for f in sorted((run_dir / "fishers").glob("*.npz")):
        d = np.load(f, allow_pickle=False)
        params = [str(p) for p in d["params"]]
        fid = dict(zip(params, d["fiducials"].astype(float)))
        new, newfid, K = camb_to_standard(params, fid, ds8, meta["cosmology"].get("mnu", 0.0),
                                          meta["cosmology"].get("omegam_includes_nu", True),
                                          dh0=dh0, h0_fid=meta["cosmology"]["H0"])
        mats = {k: transform(d[k], K) for k in ("Fish_tot", "Fish_prior", "Fish_cl", "Fish_sn") if k in d.files}
        fixed = list(fix) if fix else [RENAME.get(str(p), str(p)) for p in d["fixed"]]
        free = [k for k, p in enumerate(new) if p not in fixed]
        M = (mats["Fish_tot"] + mats.get("Fish_prior", 0))[np.ix_(free, free)]
        live = [k for k in range(len(free)) if M[k, k] > 0]
        cov = np.linalg.inv(M[np.ix_(live, live)])
        sig = dict.fromkeys(new, np.nan)
        for j, k in enumerate(live):
            sig[new[free[k]]] = float(np.sqrt(cov[j, j]))
        np.savez(out / f.name, params=np.asarray(new), fiducials=newfid, K=K, fixed=np.asarray(fixed, dtype=str),
                 basis_from=np.asarray(params), **mats)
        rows.append((f.stem, sig))
    names = rows[0][1].keys() if rows else []
    with open(out / "sigma_summary.csv", "w") as fh:
        fh.write("case," + ",".join(names) + "\n")
        for case, sig in rows:
            fh.write(case + "," + ",".join(f"{sig[p]:.6g}" for p in names) + "\n")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", help="Bobby output folder of a run on a camb-basis grid")
    ap.add_argument("grid_dir", help="the grid (its grid_meta.json has the sigma8 of every point)")
    ap.add_argument("--fix", nargs="*", default=(), help="parameters to fix, in the standard basis")
    ap.add_argument("--out", default="fishers_standard")
    a = ap.parse_args()
    print(convert_run(a.run_dir, a.grid_dir, a.out, a.fix))
