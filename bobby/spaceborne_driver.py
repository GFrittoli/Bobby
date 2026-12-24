"""Run Spaceborne and save what Bobby needs for ssc.s_method "spaceborne_full".

Runs in the Spaceborne environment (not imported by Bobby):

    python spaceborne_driver.py '{"main": ".../Spaceborne/main.py", "config": "run.yaml", "out": "x.npz",
                                  "tol": 1e-10, "cmb_lensing": true, "z_source": 1100}'

Spaceborne's own main.py is run unchanged; its module-level arrays are then read:

* d2C^AB/dV ddelta_b (ell, z) for LL, GL, GG (Spaceborne's halo-model or separate-universe
  responses of P(k) times its CCL kernels, at the ell nodes of the binning);
* sigma2_b(z1, z2) of the survey footprint, and the weights of the z integral
  w(z) = (dr/dz / r^2) x Simpson weight x dz.

Spaceborne's SSC covariance is

    Cov(C^AB_l, C^CD_l') = sum_{z,z'} D^AB_l(z) w(z) sigma2_b(z,z') w(z') D^CD_l'(z').

With M = w^1/2 sigma2_b w^1/2 = V L V^T (symmetric, positive) and B = w^1/2 V L^1/2 this is
E_l E_l'^T with E_l = D_l B. E is then compressed by an SVD over every (ell, spectrum),
keeping the modes with s^2 > tol s_max^2 (about 100 for 13+13 bins at tol 1e-9).
E (ell node, spectrum, mode) is saved with the spectrum names ("L1-L3",
'G2-L5', 'G1-G1', and with cmb_lensing 'phi-phi', 'phi-L3', 'phi-G2': CCL's CMB-lensing
convergence kernel with Spaceborne's dP/ddelta_b, same convention as its other kernels).
"""
import json
import os
import runpy
import sys

import numpy as np

from spaceborne import cov_harmonic_space, cov_ssc  # noqa: E402
from spaceborne import sb_lib as sl  # noqa: E402

import builtins  # noqa: E402
import time  # noqa: E402

_t0, _print = time.time(), builtins.print


def _timed_print(*args, **kwargs):                                  # elapsed time on every line of the log
    if kwargs.get("file") in (None, sys.stdout):
        args = (f"[{time.time() - _t0:7.1f} s]",) + args
    _print(*args, **kwargs)


builtins.print = _timed_print

a = json.loads(sys.argv[1])
sys.argv = [a["main"], "--config", a["config"]]
os.chdir(os.path.dirname(os.path.abspath(a["main"])))


class _Done(Exception):
    pass


# Bobby has its own Gaussian covariance: skip Spaceborne's (a 10-d array, tens of GB at
# Bobby's ell range), and stop main.py once the SSC is computed, keeping its variables
g = {}
cov_harmonic_space.CovHarmonicSpace.set_gauss_cov = lambda self, *args, **kwargs: None
_compute_ssc = cov_ssc.SpaceborneSSC.compute_ssc


def _compute_and_stop(self, *args, **kwargs):
    out = _compute_ssc(self, *args, **kwargs)
    g.update(sys._getframe(1).f_globals)
    raise _Done
    return out


cov_ssc.SpaceborneSSC.compute_ssc = _compute_and_stop
try:
    runpy.run_path(a["main"], run_name="__main__")
except _Done:
    pass
if not g:
    raise SystemExit("Spaceborne did not reach its SSC computation: set covariance.SSC true, SSC_code Spaceborne")

z = np.asarray(g["z_grid"])
ells = np.asarray(g["ell_grid"])
pref = np.asarray(g["cov_ssc_obj"].cl_integral_prefactor)
w = pref * np.asarray(sl.get_simpson_weights(z.size)) * np.diff(z)[0]

s2b_all = g["sigma2_b_dict"]
s2b = np.asarray(next(iter(s2b_all.values())))
for k, v in s2b_all.items():
    if not np.allclose(v, s2b, rtol=1e-10, atol=0):
        raise SystemExit(f"sigma2_b differs between probe blocks ({k}): give every probe the same mask")
sw = np.sqrt(w)
M = sw[:, None] * s2b * sw[None, :]
lam, V = np.linalg.eigh(0.5 * (M + M.T))
pos = lam > 1e-14 * lam.max()                                       # sigma2_b is positive: drop round-off
B = sw[:, None] * V[:, pos] * np.sqrt(lam[pos])[None, :]            # (z, mode)

zbins = g["zbins"]
LL, GL, GG = (np.asarray(g[k]) for k in ("d2CLL_dVddeltab", "d2CGL_dVddeltab", "d2CGG_dVddeltab"))
names, dens = [], []
for i in range(zbins):
    for j in range(i, zbins):
        names.append(f"L{i + 1}-L{j + 1}")
        dens.append(LL[:, i, j, :])
for i in range(zbins):
    for j in range(zbins):
        names.append(f"G{i + 1}-L{j + 1}")
        dens.append(GL[:, i, j, :])
for i in range(zbins):
    for j in range(i, zbins):
        names.append(f"G{i + 1}-G{j + 1}")
        dens.append(GG[:, i, j, :])
if a.get("cmb_lensing"):
    import pyccl as ccl
    cosmo = g["ccl_obj"].cosmo_ccl
    chi = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + z))
    kphi = np.asarray(ccl.CMBLensingTracer(cosmo, z_source=float(a.get("z_source", 1100))).get_kernel(chi))[0]
    dmm = np.asarray(g["dPmm_ddeltab_klimb"])                       # (ell, z)
    dgm = np.asarray(g["dPgm_ddeltab_klimb"])                       # (ell, z, bin)
    wl, wd, wm = (np.asarray(g[k]) for k in ("wf_lensing", "wf_delta", "wf_mu"))   # (z, bin)
    names.append("phi-phi")
    dens.append(kphi[None, :] ** 2 * dmm)
    for i in range(zbins):
        names.append(f"phi-L{i + 1}")
        dens.append(kphi[None, :] * wl[None, :, i] * dmm)
    for i in range(zbins):
        names.append(f"phi-G{i + 1}")
        dens.append(kphi[None, :] * (wd[None, :, i] * dgm[:, :, i] + wm[None, :, i] * dmm))
D = np.stack(dens, axis=1)                                          # (ell, spectrum, z)
E = np.einsum("lsz,zm->lsm", D, B)
# the covariance needs far fewer modes than sigma2_b has: SVD of E over every (ell, spectrum),
# keeping the right singular vectors with s^2 > tol s_max^2 (relative error of Cov ~ tol)
L_, S_, R_ = E.shape
_, sv, Vt = np.linalg.svd(E.reshape(L_ * S_, R_), full_matrices=False)
k = int(np.sum(sv ** 2 > float(a.get("tol", 1e-9)) * sv[0] ** 2))
E = E @ Vt[:k].T

# self-check: E E^T against the covariance Spaceborne computed (LL-LL block, every ell pair)
check = float("nan")
try:
    blocks = g["cov_ssc_obj"].cov_dict["ssc"]
    key = next(k for k in blocks if "".join(c for c in str(k) if c.isalpha()) == "LLLL")
    ref = np.asarray(blocks[key]["4d"])
    if g["which_sigma2_b"] == "full_curved_sky":
        ref = ref * g["fsky_max_abcd_dict"][key]                         # Spaceborne divided by f_sky after
    n_ll = zbins * (zbins + 1) // 2
    mine = np.einsum("lsm,ktm->lkst", E[:, :n_ll], E[:, :n_ll])
    check = float(np.max(np.abs(mine - ref)) / np.max(np.abs(ref)))
    print(f"[spaceborne_driver] E E^T vs Spaceborne's SSC covariance (LL-LL): max rel. difference {check:.2e}")
except Exception as err:                                            # noqa: BLE001
    print(f"[spaceborne_driver] self-check skipped: {err}")
cfg = g["cfg"]
np.savez(a["out"], ells=ells, names=np.array(names), E=E, singular_values=sv, n_modes=int(k),
         z=z, which_sigma2_b=str(g["which_sigma2_b"]),
         survey_area_deg2=float(cfg["mask"].get("survey_area_deg2") or np.nan),
         responses=str(cfg["covariance"]["which_pk_responses"]), check=check)
print(f"[spaceborne_driver] {len(names)} spectra, {E.shape[0]} ell nodes, {k} modes (of {R_} sigma2_b modes)")
