"""S matrix of the SSC from Spaceborne's background variance sigma2_b(z1, z2).

PySSC (the default, ``ssc.s_method: "pyssc"``) computes, for the kernel
products W_i(z) = W_A(z) W_B(z) of each spectrum,

    S_ij = Int dV1 dV2 W_i(z1) sigma2_b(z1, z2) W_j(z2) / (I_i I_j),
    I_i  = Int dV W_i,   dV = r^2 (dr/dz) dz        (PySSC convention 0),
    sigma2_b(z1, z2) = 1/(2 pi^2) Int k^2 dk P_lin(k) G(z1) G(z2) j0(k r1) j0(k r2)   (full sky).

With ``ssc.s_method: "spaceborne"`` the variance sigma2_b(z1, z2) comes from
Spaceborne (``spaceborne.cov_ssc.sigma2_z1z2_fft``, full curved sky, CCL
cosmology) and the kernel average above is done here, on the same kernels.
Everything else (responses, f_sky, the Fisher correction) is unchanged. The
two codes agree on sigma2_b to 0.5-8 % for these kernels (see ssc_pipeline).

Spaceborne needs its own environment (Python >= 3.12, JAX, CCL); it runs in a
subprocess with ``ssc.spaceborne_python`` (default: the ``spaceborne`` conda
environment next to the running one). The variance is cached in
``outputs/<run>/intermediates/``.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

# Spaceborne side: sigma2_b(z1, z2), r(z) and dr/dz for a CLASS-style cosmology
_SCRIPT = r"""
import json, sys
import numpy as np
import pyccl as ccl
from spaceborne.cov_ssc import sigma2_z1z2_fft

a = json.loads(sys.argv[1])
p = a["cosmo"]
z = np.maximum(np.load(a["z"]), 1e-4)
h = p["h"]
cosmo = ccl.Cosmology(Omega_c=p["Omega_cdm"], Omega_b=p["Omega_b"], h=h, A_s=p["A_s"], n_s=p["n_s"],
                      m_nu=p.get("m_ncdm", 0.06) if p.get("N_ncdm", 0) else 0.0,
                      transfer_function="boltzmann_camb")
s2 = sigma2_z1z2_fft(z, z, np.logspace(-5, 2.5, 3000), cosmo, "full_curved_sky",
                     cl_footp_norm_abcd=np.array([1.0]))
sc = 1.0 / (1.0 + z)
r = ccl.comoving_radial_distance(cosmo, sc)
drdz = 299792.458 / (100.0 * h * ccl.h_over_h0(cosmo, sc))
np.savez(a["out"], sigma2=s2, r=r, drdz=drdz)
"""


def spaceborne_python(cfg) -> str:
    """Python of the Spaceborne environment: ssc.spaceborne_python, or the conda env 'spaceborne'."""
    given = cfg.ssc.get("spaceborne_python")
    if given:
        return str(cfg.resolve(given))
    exe = Path(sys.executable)
    for envs in (exe.parents[2], exe.parents[1] / "envs"):        # .../envs/<env>/bin/python or <base>/bin
        cand = envs / "spaceborne" / "bin" / "python"
        if cand.exists():
            return str(cand)
    raise FileNotFoundError("ssc.s_method 'spaceborne' needs Spaceborne: install it in a conda env called "
                            "'spaceborne' or set ssc.spaceborne_python to that environment's python")


def sigma2(cfg, z, cosmo_params) -> dict:
    """{'sigma2': (nz, nz), 'r', 'drdz'} from Spaceborne, cached on (z, cosmology)."""
    tag = hashlib.sha1(np.asarray(z).tobytes() + json.dumps(cosmo_params, sort_keys=True).encode()).hexdigest()[:12]
    folder = cfg.output_dir / "intermediates"
    path = folder / f"sigma2b_spaceborne_{tag}.npz"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        zfile = folder / f"sigma2b_z_{tag}.npy"
        np.save(zfile, np.asarray(z, dtype=float))
        args = json.dumps({"z": str(zfile), "out": str(path), "cosmo": cosmo_params})
        run = subprocess.run([spaceborne_python(cfg), "-c", _SCRIPT, args], capture_output=True, text=True)
        if run.returncode != 0 or not path.exists():
            raise RuntimeError("Spaceborne failed:\n" + (run.stderr or run.stdout)[-2000:])
        zfile.unlink(missing_ok=True)
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def s_from_sigma2(kernel_prods, z, var) -> np.ndarray:
    """S_ij = Int dV1 dV2 W_i sigma2_b W_j / (I_i I_j), trapezoid in z (non-uniform grid)."""
    z = np.asarray(z, dtype=float)
    w = np.zeros_like(z)
    dz = np.diff(z)
    w[:-1] += dz / 2
    w[1:] += dz / 2
    dv = var["r"] ** 2 * var["drdz"] * w
    a = np.asarray(kernel_prods) * dv[None, :]
    norm = a.sum(axis=1)
    return (a @ var["sigma2"] @ a.T) / np.outer(norm, norm)


def get_S_matrix(pairs, kernels, z, cfg, cosmo_params) -> np.ndarray:
    prods = np.array([kernels[a] * kernels[b] for a, b in pairs])
    return s_from_sigma2(prods, z, sigma2(cfg, z, cosmo_params))
