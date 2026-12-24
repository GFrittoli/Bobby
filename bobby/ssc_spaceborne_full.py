"""Full Spaceborne SSC: ssc.s_method "spaceborne_full".

Unlike "pyssc" / "spaceborne" (a variance S between spectra times tabulated
responses R_l C_l, with the response taken outside the redshift integral),
here Spaceborne computes the SSC covariance itself: its responses of P(k)
(halo model or separate universe) sit inside the redshift integral,

    Cov(C^AB_l, C^CD_l') = Int dz1 dz2 d2C^AB_l/dVddelta_b(z1) sigma2_b(z1, z2) d2C^CD_l'/dVddelta_b(z2),

with Spaceborne's own kernels (n(z), galaxy and magnification bias, IA: its
config, ``ssc.spaceborne_config``) and the sigma2_b of the survey footprint.
Bobby adds the CMB-lensing densities (CCL's convergence kernel with
Spaceborne's dP/ddelta_b) and writes the covariance as E_l E_l'^T, one column
per eigenmode of sigma2_b (spaceborne_driver.py), which ssc.ssc_correction
uses in the same Woodbury formula as the other methods.

Spaceborne runs in its own environment (``ssc.spaceborne_python``) with its
``main.py`` (``ssc.spaceborne_main``: default $SPACEBORNE_DIR/main.py or
~/Spaceborne/main.py). Bobby writes the Spaceborne config from the template
with: the ell nodes (``ssc.spaceborne_nodes`` log-spaced, interpolated to every
ell), the survey area (from the f_sky of the galaxy probes), the cosmology
(from the forecast's fiducials, when the parameter names are known) and the
output paths. The result is cached in outputs/<run>/intermediates/spaceborne/.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "data" / "ssc" / "spaceborne" / "spaceborne.yaml"       # not shipped: the user's own
DRIVER = Path(__file__).resolve().parent / "spaceborne_driver.py"
FULL_SKY_DEG2 = 41252.96125
# forecast parameter -> Spaceborne cosmology key (and conversion)
COSMO = {"Omegam": ("Om", 1.0), "Om": ("Om", 1.0), "Omegab": ("Ob", 1.0), "Ob": ("Ob", 1.0),
         "H0": ("h", 0.01), "h": ("h", 1.0), "ns": ("ns", 1.0), "n_s": ("ns", 1.0), "sigma8": ("s8", 1.0),
         "s8": ("s8", 1.0), "mnu": ("m_nu", 1.0), "m_nu": ("m_nu", 1.0), "w0": ("wz", 1.0), "wa": ("wa", 1.0)}
FILE_KEYS = [("nz", "nz_sources_filename"), ("nz", "nz_lenses_filename"), ("C_ell", "gal_bias_table_filename"),
             ("C_ell", "mag_bias_table_filename"), ("intrinsic_alignment", "lumin_ratio_filename")]


def spaceborne_main(cfg) -> Path:
    given = cfg.ssc.get("spaceborne_main")
    cands = [cfg.resolve(given)] if given else []
    if os.environ.get("SPACEBORNE_DIR"):
        cands.append(Path(os.environ["SPACEBORNE_DIR"]) / "main.py")
    cands.append(Path.home() / "Spaceborne" / "main.py")
    for c in cands:
        if Path(c).exists():
            return Path(c)
    raise FileNotFoundError("ssc.s_method 'spaceborne_full' needs Spaceborne's main.py (a clone of the Spaceborne "
                            "repository): set ssc.spaceborne_main or $SPACEBORNE_DIR")


def galaxy_fsky(cfg) -> float:
    f = sorted({float(p.spec["fsky"]) for p in cfg.probes.values()
                if p.kind in ("galaxy_clustering", "weak_lensing")})
    return f[-1] if f else 0.36


def build_config(cfg, lmax: int) -> tuple[dict, np.ndarray]:
    """The Spaceborne config (dict) for this forecast, and the ell nodes."""
    import yaml
    template = cfg.resolve(cfg.ssc["spaceborne_config"]) if cfg.ssc.get("spaceborne_config") else TEMPLATE
    if not Path(template).exists():
        raise FileNotFoundError(f"no Spaceborne config at {template}: set ssc.spaceborne_config (see data/README.md)")
    sb = yaml.safe_load(Path(template).read_text())
    for block, key in FILE_KEYS:
        v = sb.get(block, {}).get(key)
        if isinstance(v, str) and v not in ("", "unused") and not Path(v).is_absolute():
            sb[block][key] = str((Path(template).parent / v).resolve())
    for p, v in cfg.fiducials.items():
        if p in COSMO:
            key, scale = COSMO[p]
            sb["cosmology"][key] = float(v) * scale
    c = sb["cosmology"]
    c["ODE"] = 1.0 - c["Om"] - c.get("Om_k0", 0.0)
    sb["mask"]["survey_area_deg2"] = galaxy_fsky(cfg) * FULL_SKY_DEG2
    n = int(cfg.ssc.get("spaceborne_nodes", 40))
    nodes = np.unique(np.round(np.geomspace(2, max(lmax, 3), n)))
    if cfg.ssc.get("spaceborne_responses"):
        sb["covariance"]["which_pk_responses"] = cfg.ssc["spaceborne_responses"]
    sb["binning"]["binning_type"] = "from_input"
    sb["covariance"].update({"SSC": True, "SSC_code": "Spaceborne", "cNG": False})
    sb["precision"]["cov_hs_g_ell_bin_average"] = False      # Spaceborne's Gaussian part is not used
    sb["misc"]["save_output_as_benchmark"] = True
    return sb, nodes


def run(cfg, lmax: int) -> Path:
    """Run Spaceborne (once per config and ell range) and return the saved E_l file."""
    import yaml
    from .ssc_spaceborne import spaceborne_python
    sb, nodes = build_config(cfg, lmax)
    tol = float(cfg.ssc.get("spaceborne_tol", 1e-9))
    key = hashlib.sha1((yaml.safe_dump(sb, sort_keys=True) + repr(nodes.tolist()) + repr(tol)
                        + DRIVER.read_text()).encode()).hexdigest()[:12]
    folder = cfg.output_dir / "intermediates" / "spaceborne" / key
    out = folder / "ssc_modes.npz"
    if out.exists():
        return out
    folder.mkdir(parents=True, exist_ok=True)
    hi = np.r_[nodes[1:], nodes[-1] + 1]
    np.savetxt(folder / "ells.txt", np.column_stack([nodes, hi - nodes, nodes, hi]),
               header="ell delta_ell ell_lower_edges ell_upper_edges")
    sb["binning"]["ell_bins_filename"] = str(folder / "ells.txt")
    sb["misc"]["output_path"] = str(folder / "spaceborne_output")
    sb["misc"]["bench_filename"] = str(folder / "spaceborne_output" / "bench")
    (folder / "spaceborne_output").mkdir(exist_ok=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(sb, sort_keys=False))
    args = json.dumps({"main": str(spaceborne_main(cfg)), "config": str(folder / "config.yaml"), "out": str(out),
                       "tol": tol, "cmb_lensing": True, "z_source": float(cfg.ssc.get("z_source", 1100))})
    log = folder / "spaceborne.log"
    with open(log, "w") as f:
        r = subprocess.run([spaceborne_python(cfg), str(DRIVER), args], stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0 or not out.exists():
        tail = log.read_text()[-2500:]
        raise RuntimeError(f"Spaceborne failed (log: {log}):\n{tail}")
    return out


def _canonical(a: str, b: str) -> str:
    """Spaceborne's spectrum name: phi first, then G, then L; bins in increasing order."""
    order = {"phi": (0, 0)}

    def rank(t):
        return order.get(t) or ({"G": 1, "L": 2}[t[0]], int(t[1:]))
    x, y = sorted((a, b), key=rank)
    return f"{x}-{y}"


class Modes:
    """E_l (spectrum, mode) of Spaceborne's SSC covariance at any ell (cubic in log ell)."""

    def __init__(self, path):
        from scipy.interpolate import CubicSpline
        with np.load(path, allow_pickle=False) as d:
            self.ells = np.asarray(d["ells"], dtype=float)
            self.names = [str(n) for n in d["names"]]
            E = np.asarray(d["E"], dtype=float)
            self.which_sigma2_b = str(d["which_sigma2_b"])
            self.n_modes = int(d["n_modes"])
            self.responses = str(d["responses"])
        self.index = {n: i for i, n in enumerate(self.names)}
        self._spline = CubicSpline(np.log(self.ells), E, axis=0)
        self._cache = {}

    def rows(self, pairs):
        missing = [f"{a}-{b}" for a, b in pairs if _canonical(a, b) not in self.index]
        if missing:
            raise ValueError(f"the Spaceborne config has no SSC for {missing[:5]}{' ...' if len(missing) > 5 else ''}: "
                             "its bins must be the grid's bins")
        return np.array([self.index[_canonical(a, b)] for a, b in pairs])

    def at(self, ell: int) -> np.ndarray:
        if not self.ells[0] <= ell <= self.ells[-1]:
            raise ValueError(f"Spaceborne's SSC was computed for {self.ells[0]:.0f} <= ell <= {self.ells[-1]:.0f}, "
                             f"not ell = {ell}")
        return self._spline(np.log(ell))


def load(cfg, lmax: int) -> Modes:
    return Modes(run(cfg, lmax))
