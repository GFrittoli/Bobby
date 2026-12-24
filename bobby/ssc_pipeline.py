"""
ssc_pipeline.py
===============

Bug-fixed SSC (super-sample covariance) Fisher pipeline.

All input .npy files use a single probe convention:

    Probes:    T, E, phi, L1..L13 (WL bins), G1..G13 (GC bins)
    Cl_list:   'phi-G1', 'L2-L2', ...
    canonical: T -> T, E -> E, phi -> kCMB, L<i> -> WL<i>, G<i> -> GC<i>

Implementation notes:

  (1) np.ix_(wh, wh) scatter of the per-ell I_db block (both triangles)
  (2) global 0.5*(M + M.T) symmetrisation of I_db after the ell loop
  (3) name-based cl_to_ref lookup for the U-vector
  (4) iteration over data.keys() instead of range(2, max_multipole)
  (5) explicit 0.5*(M + M.T) symmetrisation of dFish_SSC
  (6) parameter indices looked up by name (no hard-coded indices)
  (7) PER-ELL RESPONSE: u_ell = R(ell) * C_ell, not R(ell_ref) * C_ell.
      Earlier versions evaluated the response curves at the
      single reference multipole ell_ref and applied that value at every
      ell. The response file is per-ell (indexed [ell - 2]); the default
      response_mode='per_ell' now uses it that way. Pass
      response_mode='at_ref' to reproduce the legacy behaviour for
      regression comparisons.
  (8) load_responses() keeps the |R| > 5 whole-curve zeroing as the
      DEFAULT (mode='fabien', for comparability with earlier results) but
      makes the sanitizer selectable: mode='clip' (recommended; bounded,
      sign-preserving), 'entry' (per-entry zeroing), 'none'. Non-finite
      entries are always zeroed, and every modification is reported
      per key. Select via load_shared_resources(response_clean=...).
  (9) Positive-definiteness / sign validation of Fish_tot and dFish_SSC
      after every file (results stored under out['validation'] and
      surfaced in the run_batch summary). A non-PD Fish_tot or negative
      dFish_SSC diagonal means the SSC correction cannot be trusted for
      that file and previously failed *silently* downstream (the plot
      suite clips negative variances to zero).
  (10) FOURTH-ROOT f_sky RULE (matches the Gaussian covariance):
      pass fsky_per_probe={'phi': 0.7, 'G': 0.36, 'L': 0.36} (Planck;
      use phi=0.4 for SO/S4) and every spectrum AB is weighted by
      (f_A f_B)^(1/4) per leg, so SSC covariance elements scale as
      1/(f_A f_B f_C f_D)^(1/4) — the same geometric rule used by
      get_sigma(fsky_mode='geom') on the Gaussian side. The legacy
      behaviour (single scalar min-f_sky per ell, read from the file)
      applies when fsky_per_probe is None and OVERESTIMATES the
      phi-sector SSC by x1.94 (phiphi) / x1.39 (phi-W) for Planck and
      x1.11 / x1.05 for SO/S4.

  (11) PYSSC KERNEL CONVENTION. get_S_matrix() called PySSC.Sij with
      convention=1 (Cosmosis/Euclid, dX/dz = (dr/dz)/r^2) while the
      tabulated kernels are plain W(z) requiring convention=0
      (Lacasa & Grain, dX/dz = r^2 dr/dz). The mismatch is a factor r^4
      in the line-of-sight measure and made the LENSING windows
      divergent at z -> 0: S(L1-L1) = 4.0e-3 instead of ~1e-5, i.e. a
      super-sample rms of 6% rather than 0.3%. Clustering was untouched
      (GC kernels vanish at low z), so it was invisible in GG. The
      default is now convention=0, which converges and agrees with
      Spaceborne's independent sigma2_b to 0.5-8%. Pass convention=1 to
      reproduce older outputs.

Also provided:

  - verify_fisher_consistency(): the self-consistency check
  - subset_data() + keep_only_3x2(): 3x2pt extraction
  - chimera(): combine F_Gauss from one file with dFish_SSC from another

USAGE
-----
    from ssc_pipeline import load_shared_resources, compute_ssc_for_file

    shared = load_shared_resources('kernels_folder', 'responses.npz')

    out = compute_ssc_for_file('<file>.npy', **shared)
"""
from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Optional

import numpy as np


# ============================================================================
# Probe-name mapping
# ============================================================================

def probe_to_canonical(probe: str) -> str:
    """Map a probe name (L1, G1, phi) to its canonical name (WL1, GC1, kCMB).

    Mapping
    -------
        'T'        -> 'T'         (CMB temperature)
        'E'        -> 'E'         (CMB E-mode polarisation)
        'phi'      -> 'kCMB'      (CMB lensing convergence)
        'L<n>'     -> 'WL<n>'     (weak-lensing tomographic bin n)
        'G<n>'     -> 'GC<n>'     (galaxy-clustering tomographic bin n)

    Anything else raises ValueError.
    """
    if probe in ('T', 'E'):
        return probe
    if probe == 'phi':
        return 'kCMB'
    if probe.startswith('L') and probe[1:].isdigit():
        return f"WL{probe[1:]}"
    if probe.startswith('G') and probe[1:].isdigit():
        return f"GC{probe[1:]}"
    raise ValueError(
        f"unknown probe {probe!r}. Expected one of T, E, phi, L<n>, G<n>."
    )


def is_cmb_lensing(probe: str) -> bool:    return probe == 'phi'
def is_cmb_temp_or_pol(probe: str) -> bool: return probe in ('T', 'E')


def _probe_class(probe: str) -> str:
    """'G7' -> 'G', 'L13' -> 'L', 'phi' -> 'phi', 'T' -> 'T'."""
    if probe in ('T', 'E', 'phi'):
        return probe
    return probe[0]


def fsky_for_spectrum(obs_pair, fsky_per_probe: dict) -> float:
    """Effective f_sky of one spectrum AB under the fourth-root rule.

    Returns sqrt(f_A * f_B); dividing u_AB by its square root gives the
    per-leg (f_A f_B)^(1/4), so SSC covariance elements scale as
    1/(f_A f_B f_C f_D)^(1/4) — matching the Gaussian 'geom' convention.

    Lookup order per probe: exact name ('phi'), then class letter ('G',
    'L', 'T', 'E'). Raises KeyError listing what's missing.
    """
    fs = []
    for p in obs_pair:
        cls = _probe_class(p)
        if p in fsky_per_probe:
            fs.append(float(fsky_per_probe[p]))
        elif cls in fsky_per_probe:
            fs.append(float(fsky_per_probe[cls]))
        else:
            raise KeyError(
                f"fsky_per_probe has no entry for probe {p!r} "
                f"(tried {p!r} and {cls!r}); keys = "
                f"{sorted(fsky_per_probe)}")
    return float(np.sqrt(fs[0] * fs[1]))


def verify_convention(data: dict, sample_ell: Optional[int] = None) -> None:
    """Raise ValueError if any probe in the file isn't one of T/E/phi/L<n>/G<n>."""
    if sample_ell is None:
        ells = [k for k in data.keys() if isinstance(k, (int, np.integer))]
        if not ells:
            raise ValueError("no integer ell keys in data dict")
        sample_ell = max(ells, key=lambda e: len(data[e]['Cl_list']))
    probes = {p for pair in data[sample_ell]['Obs_list'] for p in pair}
    bad = []
    for p in probes:
        try:
            probe_to_canonical(p)
        except ValueError:
            bad.append(p)
    if bad:
        raise ValueError(
            f"unrecognised probes at ell={sample_ell}: {bad}. "
            f"All probes must be one of T, E, phi, L<n>, G<n>."
        )


# ============================================================================
# Numerical helpers
# ============================================================================

def precond_inverse(mat: np.ndarray) -> np.ndarray:
    """Jacobi-preconditioned inverse, stable for per-ell covariances.

    Raises ValueError on a non-positive diagonal entry (which would
    otherwise silently propagate inf/NaN through I_db and Y). An empty
    (0, 0) matrix — e.g. an ell entry with no active probes — is
    returned as-is.
    """
    if mat.size == 0:
        return mat.reshape(0, 0)
    diag = np.diag(mat)
    if np.any(~np.isfinite(diag)) or np.any(diag <= 0):
        bad = np.where(~np.isfinite(diag) | (diag <= 0))[0]
        raise ValueError(
            f"precond_inverse: non-positive/non-finite covariance diagonal "
            f"at rows {bad.tolist()} (values {diag[bad].tolist()})"
        )
    d = np.diag(1.0 / np.sqrt(diag))
    return d @ np.linalg.inv(d @ mat @ d) @ d


def _parabola(z: np.ndarray, z0: float = 1.0) -> np.ndarray:
    out = (-(z - z0) ** 2 + z0 ** 2) / z0 ** 2
    out[out < 0] = 0
    if out.max() > 0:
        out /= out.max()
    return out


# ============================================================================
# Shared-resource loaders
# ============================================================================

def _one(folder: Path, pattern: str) -> Path:
    """The single file of ``folder`` matching ``pattern``."""
    hits = sorted(Path(folder).glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"{folder}: expected one {pattern}, found {len(hits)} (see data/README.md)")
    return hits[0]


def load_kernels(kernels_dir) -> tuple:
    """Load the tabulated redshift kernels (kernels*.npy, keys*.npy, z.npy) and return a probe-keyed dict.

    Kernel-file layout:
        row 0          : CMB lensing kernel
        rows 1..N      : WL bins (canonical WL1..WLN)
        rows N+1..2N   : GC bins (canonical GC1..GCN)
        N = (keys.size - 1) // 2

    Returns
    -------
    kernels : dict mapping probe name -> kernel array (normalised to its max)
    z       : redshift grid (length n_kernels_z)
    """
    kernels_dir = Path(kernels_dir)
    arr  = np.load(_one(kernels_dir, 'kernels*.npy'))
    keys = np.load(_one(kernels_dir, 'keys*.npy'))
    z    = np.load(kernels_dir / 'z.npy')
    n_phot = (keys.size - 1) // 2

    # T/E SSC responses are zero by construction (set elsewhere); the kernel
    # shape is only used as a multiplicative placeholder, so a generic parabola
    # is fine.
    dummy = _parabola(z, 1.0)

    kernels: dict[str, np.ndarray] = {'T': dummy.copy(), 'E': dummy.copy()}
    kernels['phi'] = arr[0] / max(arr[0].max(), 1e-300)

    for i in range(1, n_phot + 1):
        wl = arr[i]          / max(arr[i].max(),          1e-300)
        gc = arr[n_phot + i] / max(arr[n_phot + i].max(), 1e-300)
        kernels[f'L{i}'] = wl
        kernels[f'G{i}'] = gc

    return kernels, z


def load_responses(responses_file, mode: str = 'fabien',
                   threshold: float = 5.0) -> dict:
    """Load the response curves and sanitize numerically unstable
    entries (R = dlnC/d(delta_b) diverges where C_ell crosses zero).

    Non-finite entries (NaN/inf) are always zeroed. On top of that:

    mode='fabien' (default) : zero the ENTIRE curve if any finite entry has
                              |R| > threshold — the original
                              prescription.
    mode='entry'            : zero only the entries with |R| > threshold.
    mode='clip'             : clip entries to [-threshold, +threshold].
                              Recommended alternative: it preserves the
                              sign and a bounded contribution instead of
                              discarding data, and where |R| legitimately
                              blows up C_ell ~ 0, so u = R*C is barely
                              affected by the cap.
    mode='none'             : no magnitude cut (non-finite zeroing only).

    A per-key report of what was modified is always printed.
    """
    if mode not in ('fabien', 'entry', 'clip', 'none'):
        raise ValueError(f"unknown response sanitizer mode {mode!r}")
    raw  = dict(np.load(responses_file, allow_pickle=True))
    corr = copy.deepcopy(raw)
    report = []
    for k, v in raw.items():
        nonfin = ~np.isfinite(v)
        finite = np.where(nonfin, 0.0, v)
        big    = np.abs(finite) > threshold
        cleaned = finite.copy()
        action = None
        if mode == 'fabien' and big.any():
            cleaned[:] = 0.0
            action = f"whole curve zeroed ({int(big.sum())} entries |R|>{threshold})"
        elif mode == 'entry' and big.any():
            cleaned[big] = 0.0
            action = f"{int(big.sum())} entries zeroed (|R|>{threshold})"
        elif mode == 'clip' and big.any():
            cleaned = np.clip(cleaned, -threshold, threshold)
            action = f"{int(big.sum())} entries clipped to +-{threshold}"
        if nonfin.any():
            action = ((action + "; ") if action else "") + \
                     f"{int(nonfin.sum())} non-finite entries zeroed"
        if action is not None:
            corr[k] = cleaned
            report.append((k, action))
    if report:
        print(f"[load_responses] mode={mode!r}, threshold={threshold}: "
              f"modified {len(report)} curve(s):")
        for k, action in report:
            print(f"   {k:<14} {action}")
    return corr


def build_response_map(
    Cl_list_ref: list,
    Obs_list_ref: list,
    responses: dict,
    n_resp_len: int,
) -> dict:
    """For every reference spectrum, look up the response array.

    Spectra involving T or E get a zero response (no curve provided).
    Spectra not present in the response file are also zeroed with a warning.
    """
    out: dict[str, np.ndarray] = {}
    for cl_name, (o1, o2) in zip(Cl_list_ref, Obs_list_ref):
        if is_cmb_temp_or_pol(o1) or is_cmb_temp_or_pol(o2):
            out[cl_name] = np.zeros(n_resp_len)
            continue
        a, b = probe_to_canonical(o1), probe_to_canonical(o2)
        if f"{a}-{b}" in responses:
            out[cl_name] = responses[f"{a}-{b}"]
        elif f"{b}-{a}" in responses:
            out[cl_name] = responses[f"{b}-{a}"]
        else:
            print(f"[response_map] missing response for {cl_name} ({a}-{b}) - zeroing")
            out[cl_name] = np.zeros(n_resp_len)
    return out


# ============================================================================
# Cosmology
# ============================================================================

DEFAULT_COSMO_PARAMS = {
    'Omega_b':       0.050014135052133354,
    'Omega_cdm':     0.2685781084958174,
    'tau_reio':      0.058,
    'A_s':           2.090524323509276e-09,
    'n_s':           0.966,
    'h':             0.6737,
    'N_ur':          2.0328,
    'N_ncdm':        1.0,
    'm_ncdm':        0.06,
    'output':        'mPk',
    'k_pivot':       0.05,
    'gauge':         'synchronous',
    'P_k_max_h/Mpc': 50.0,
}


def build_cosmo(params: Optional[dict] = None):
    """Build a CLASS instance.  Falls back to DEFAULT_COSMO_PARAMS if None."""
    from classy import Class
    cosmo = Class()
    cosmo.set(params if params is not None else DEFAULT_COSMO_PARAMS)
    cosmo.compute()
    return cosmo


# ============================================================================
# S matrix (PySSC) with caching
# ============================================================================

# PySSC kernel convention (PySSC.get_dX_dz). This selects the redshift measure
# used to normalise the windows, and MUST match how the kernels are defined:
#
#   0 = Lacasa & Grain 2019   dX/dz = r^2 dr/dz          (comoving volume element)
#   1 = Cosmosis / Euclid     dX/dz = (dr/dz) / r^2      (Limber projection factor)
#
# Convention 1 applies an INVERSE volume weighting and is only correct if the
# kernels already carry the compensating r^2 factors (as the Euclid-convention
# lensing kernel does, since it contains an explicit factor r and so vanishes
# linearly as r -> 0).
#
# The kernels loaded by load_kernels() are plain W(z) normalised
# to their maximum: they do NOT carry those factors. Used with convention 1 the
# lensing windows acquire a divergent r -> 0 tail — truncating below z = 0.02,
# where the lensing kernel product is only 2e-4 of its peak, changes S by a
# factor 18, and the result is still not converged at z = 0.2. Because a window
# with support at r ~ 0 has j_0(kr) ~ 1 for every k, *all* modes count as
# super-survey against it and sigma2_b runs away: S(L1-L1) came out 4.0e-3
# (sigma_b ~ 6%) instead of ~1e-5. Clustering was unaffected, since GC kernels
# are exactly zero at low z — which is why this stayed hidden.
#
# With convention 0 the same kernels give a convergent S (stable to 0.2% under
# low-z truncation) which agrees with Spaceborne's independently computed
# sigma2_b(z1,z2) to 0.5-8% for both lensing and clustering windows.
#
# Set to 1 only to reproduce older outputs; it is not physically correct here.
PYSSC_CONVENTION = 0


def cl_integrand_kernels(Obs_list_ref, kernels, z, cosmo, ell, gal_bias=None):
    r"""Kernels for the Cl-INTEGRAND window, to be used with convention=1.

    The window that actually weights the super-sample mode is not the bare
    kernel product but the Limber Cl integrand,

        c_AB(l,z) = [(dr/dz)/r^2] W_A(z) W_B(z) P_AB(k=(l+1/2)/r, z)
                    \_____________/ \_________________________________/
                      dX/dz, conv 1        the kernel PySSC needs

so the correct call is convention=1 with W_A W_B P, NOT convention=1 with
W_A W_B (which is divergent, because P(k=l/r) -> 0 as r -> 0 is precisely what
regulates the low-z tail) and NOT convention=0 with W_A W_B (convergent, but
weighting the line of sight by the wrong window).

Using the bare kernel product underestimates the LENSING super-sample variance
by a factor ~4-10 depending on l, because the lensing kernel is broad and the
P(k=l/r) factor concentrates the effective window considerably. Clustering
kernels are already narrow and the reweighting is only ~10%.

[Note] The returned kernels depend on `ell`, so the resulting S matrix does too.
That breaks the rank-n_Cl structure the Woodbury identity in
compute_ssc_for_file() relies on: with an l-dependent S the SSC covariance is no
longer low rank and the fast path no longer applies. Use this either at a single
representative `ell` (cheap, removes most of the bias) or as the basis for a full
non-separable calculation.

Requires a CLASS instance with NONLINEAR P(k) enabled ('non linear': 'halofit'
and a sufficient 'z_max_pk'); a linear P(k) gives a noticeably different window.
"""
    n_Cl = len(Obs_list_ref)
    r = np.array([cosmo.angular_distance(zi) * (1 + zi) for zi in z])
    out = np.zeros((n_Cl, z.size))
    h = cosmo.h()
    for i, (o1, o2) in enumerate(Obs_list_ref):
        w = kernels[o1] * kernels[o2]
        if gal_bias is not None:
            for o in (o1, o2):
                if _probe_class(o) == 'G':
                    w = w * gal_bias
        pk = np.array([cosmo.pk(min(max((ell + 0.5) / ri, 1e-5), 50.0 * h), zi)
                       for ri, zi in zip(r, z)])
        out[i] = w * pk
    return out


def get_S_matrix(
    Obs_list_ref: list,
    kernels: dict,
    z: np.ndarray,
    cosmo,
    S_cache: Optional[dict] = None,
    cache_extra: tuple = (),
    convention: int = PYSSC_CONVENTION,
) -> np.ndarray:
    """Compute or fetch PySSC.Sij for one Obs_list_ref.

    The cache key includes Obs_list_ref plus any cache_extra you pass
    (e.g. a cosmology identifier, to avoid using a stale S matrix when
    you change cosmology mid-batch). The convention is part of the cache
    key too, so switching it never returns a stale matrix.

    See PYSSC_CONVENTION above for why the default is 0.
    """
    import PySSC

    cache_key = (cache_extra, convention,
                 tuple(tuple(p) for p in Obs_list_ref))
    if S_cache is not None and cache_key in S_cache:
        return S_cache[cache_key]

    n_Cl = len(Obs_list_ref)
    kernel_prods = np.zeros((n_Cl, z.size))
    for i, (o1, o2) in enumerate(Obs_list_ref):
        kernel_prods[i] = kernels[o1] * kernels[o2]

    t0 = time.time()
    print(f"   [PySSC] computing S({n_Cl}x{n_Cl}) "
          f"[convention={convention}] ...", end=' ', flush=True)
    S = PySSC.Sij(z, kernel_prods, order=1, sky='full',
                  cosmo_Class=cosmo, convention=convention)
    print(f"done in {time.time()-t0:.0f}s")

    if S_cache is not None:
        S_cache[cache_key] = S
    return S


# ============================================================================
# Core SSC computation
# ============================================================================

def compute_ssc_for_file(
    path,
    kernels: dict,
    z: np.ndarray,
    responses: dict,
    cosmo,
    S_cache: Optional[dict] = None,
    cosmo_tag: str = 'default',
    return_intermediates: bool = False,
    verbose: bool = True,
    response_mode: str = 'per_ell',
    resp_ell_offset: int = 2,
    fsky_per_probe: Optional[dict] = None,
) -> dict:
    """Run the corrected SSC pipeline on one .npy file.

    Parameters
    ----------
    path                 : Path to the .npy file.
    kernels              : Output of load_kernels (probe-keyed dict).
    z                    : Redshift grid (from load_kernels).
    responses            : response dict.
    cosmo                : Pre-built CLASS instance.
    S_cache              : Dict to share across files (optional).
    cosmo_tag            : Identifier added to S_cache key — change it when
                           you change cosmo, to avoid reusing a stale S.
    return_intermediates : If True, also return I_db, Ymat, Smat (heavy).
    verbose              : Print per-file progress.
    response_mode        : 'per_ell'       — R(ell)*C_ell (correct; default).
                           'per_ell_clamp' — as above, but ells beyond the
                                             response grid reuse the last
                                             available entry (warns once).
                           'at_ref'        — legacy: R(ell_ref) applied at
                                             every ell. Only for regression
                                             comparison against old outputs.
    resp_ell_offset      : The response arrays are assumed indexed by
                           ell - resp_ell_offset (file starts at ell=2).
    fsky_per_probe       : Fourth-root f_sky rule (matches the Gaussian
                           'geom' covariance). E.g. Planck:
                               {'phi': 0.7, 'G': 0.36, 'L': 0.36}
                           SO/S4: same with 'phi': 0.4. Keys may be exact
                           probe names or class letters; T/E default is
                           irrelevant (zero response) but accepted.
                           If None (default), the legacy scalar f_sky
                           stored per ell in the file is used — which
                           overestimates the phi-sector SSC (see module
                           docstring, fix 10).

    The returned dict contains a ``validation`` sub-dict with
    positive-definiteness and sign checks of Fish_tot / dFish_SSC. A
    failed check is printed loudly but does not raise, so the output can
    still be inspected.
    """
    path   = Path(path)
    t_file = time.time()
    if verbose:
        print(f"\n>>> {path.name}")

    data = np.load(path, allow_pickle=True).item()
    if not isinstance(data, dict):
        raise TypeError(f"{path.name}: top-level object is {type(data).__name__}, not dict")
    if 'params' not in data:
        raise KeyError(f"{path.name}: no 'params' key")

    params   = list(data['params'])
    n_params = len(params)
    ells     = sorted(k for k in data.keys() if k != 'params')
    if not ells:
        raise ValueError(f"{path.name}: no ell entries")

    # Reference ell = the one with the longest Cl_list (full observable set)
    ell_ref      = max(ells, key=lambda e: len(data[e]['Cl_list']))
    Cl_list_ref  = list(data[ell_ref]['Cl_list'])
    Obs_list_ref = list(data[ell_ref]['Obs_list'])
    n_Cl_ref     = len(Cl_list_ref)
    cl_to_ref    = {c: i for i, c in enumerate(Cl_list_ref)}

    # Validate every probe is mappable (raises with diagnostic if not)
    verify_convention(data, sample_ell=ell_ref)

    if verbose:
        print(f"   n_params={n_params}  n_Cl_ref={n_Cl_ref}  "
              f"ell range [{ells[0]}, {ells[-1]}]  "
              f"n_ells={len(ells)}  ell_ref={ell_ref}")

    # ---- Response curves -------------------------------------------------
    # The response file is per-ell, indexed [ell - resp_ell_offset].
    # response_mode='per_ell' (default) uses R(ell) at every ell — this is the
    # physically correct weighting u_ell = R(ell) * C_ell.
    # 'at_ref' reproduces the legacy bug-compatible behaviour where R was
    # evaluated once at ell_ref and frozen across the whole ell range.
    if response_mode not in ('per_ell', 'per_ell_clamp', 'at_ref'):
        raise ValueError(f"unknown response_mode {response_mode!r}")

    n_resp_len = next(iter(responses.values())).size
    rmap       = build_response_map(Cl_list_ref, Obs_list_ref,
                                    responses, n_resp_len)
    lengths = {rmap[c].size for c in Cl_list_ref}
    if len(lengths) != 1:
        raise ValueError(f"response curves have inconsistent lengths: {lengths}")

    # (n_Cl_ref, n_resp_len) matrix of response curves, row-aligned with
    # Cl_list_ref so it can be indexed with the same `wh` as everything else.
    R_full   = np.vstack([rmap[c] for c in Cl_list_ref])
    R_at_ref = R_full[:, ell_ref - resp_ell_offset]

    # ells with at least one active spectrum (export may write empty tails)
    active_ells = [e for e in ells if len(data[e]['Cl_list']) > 0]
    max_needed  = max(active_ells) - resp_ell_offset
    clamped     = False
    if response_mode == 'per_ell' and max_needed > n_resp_len - 1:
        raise ValueError(
            f"response curves cover indices 0..{n_resp_len - 1} "
            f"(ell <= {n_resp_len - 1 + resp_ell_offset}) but the data needs "
            f"ell = {max(active_ells)}. Either the response file is too short "
            f"for these ell-cuts, or use response_mode='per_ell_clamp' to "
            f"reuse the last available entry beyond the grid."
        )

    # S matrix
    Smat = get_S_matrix(Obs_list_ref, kernels, z, cosmo,
                         S_cache=S_cache, cache_extra=(cosmo_tag,))

    # ---- Fused per-ell loop: Fish_Gauss, I_db, Y ----
    Fish_Gauss = np.zeros((n_params, n_params))
    I_db       = np.zeros((n_Cl_ref, n_Cl_ref))
    Ymat       = np.zeros((n_Cl_ref, n_params))

    t0 = time.time()
    for ell in ells:
        d        = data[ell]
        cl_list  = list(d['Cl_list'])
        if not cl_list:
            continue                      # empty tail entry — nothing active
        Cl       = d['Cl']
        icov     = precond_inverse(d['cov'])
        derivs   = d['derivs']

        Fish_Gauss += d['fish']

        # Name-based mapping from this-ell positions to ref positions
        try:
            wh = np.array([cl_to_ref[c] for c in cl_list], dtype=int)
        except KeyError as e:
            raise KeyError(f"ell={ell}: spectrum {e!r} not in Cl_list_ref")

        # Response at THIS ell (fix 7); legacy mode keeps the frozen value
        if response_mode == 'at_ref':
            R_this = R_at_ref[wh]
        else:
            ridx = ell - resp_ell_offset
            if ridx > n_resp_len - 1:     # only reachable in 'per_ell_clamp'
                ridx    = n_resp_len - 1
                clamped = True
            R_this = R_full[wh, ridx]

        # f_sky weighting:
        #   fourth-root rule (matches Gaussian 'geom'): u_AB / (f_A f_B)^(1/4)
        #   legacy: scalar per-ell f_sky from the file
        if fsky_per_probe is not None:
            f_arr = np.array([fsky_for_spectrum(pair, fsky_per_probe)
                              for pair in d['Obs_list']])
        else:
            f_arr = np.full(len(cl_list), d.get('f_sky', 1.0))

        u_vec = R_this * Cl / np.sqrt(f_arr)
        U     = np.diag(u_vec)
        I_blk = U @ icov @ U                     # symmetric by construction
        Y_blk = U @ icov @ derivs

        # Full-block scatter (Bug-1 fix): writes both triangles in one operation
        I_db[np.ix_(wh, wh)] += I_blk
        Ymat[wh, :]          += Y_blk

        if verbose and (ell + 1) % 500 == 0:
            print(f"   ell={ell+1}  ({time.time()-t0:.0f}s)")

    if clamped and verbose:
        print(f"   [warn] response grid ends at ell={n_resp_len - 1 + resp_ell_offset}; "
              f"higher ells reused the last entry (response_mode='per_ell_clamp')")

    # Global symmetrisation (Bug-2 fix): math is exactly symmetric, this
    # cleans up float drift only.
    Fish_Gauss = 0.5 * (Fish_Gauss + Fish_Gauss.T)
    I_db       = 0.5 * (I_db       + I_db.T)

    # SSC correction
    inv_term  = np.linalg.inv(np.eye(n_Cl_ref) + I_db @ Smat)
    dFish_SSC = Ymat.T @ Smat @ inv_term @ Ymat
    dFish_SSC = 0.5 * (dFish_SSC + dFish_SSC.T)   # Bug-5 fix

    Fish_tot = Fish_Gauss - dFish_SSC

    # ---- Validation (fix 9) ----------------------------------------------
    # SSC can only ADD covariance, so: dFish_SSC diagonal >= 0, Fish_tot
    # positive definite, and every marginal error must satisfy
    # sigma_tot >= sigma_Gauss. Violations indicate a broken input file or
    # a breakdown of the correction — and would otherwise fail silently
    # downstream (negative variances get clipped to zero in the plot suite).
    validation = {
        'fish_tot_posdef':   True,
        'min_eig_fish_tot':  None,
        'n_neg_dF_diag':     int(np.sum(np.diag(dFish_SSC) < 0)),
        'sigma_check':       None,   # min over params of (sigma_tot - sigma_G)
    }
    try:
        np.linalg.cholesky(Fish_tot)
    except np.linalg.LinAlgError:
        validation['fish_tot_posdef'] = False
    validation['min_eig_fish_tot'] = float(np.linalg.eigvalsh(Fish_tot)[0])

    if validation['fish_tot_posdef']:
        try:
            cov_G = np.linalg.inv(Fish_Gauss)
            cov_t = np.linalg.inv(Fish_tot)
            sig_G = np.sqrt(np.diag(cov_G))
            sig_t = np.sqrt(np.diag(cov_t))
            # most negative margin, in units of sigma_G (should be >= ~ -1e-10)
            validation['sigma_check'] = float(np.min((sig_t - sig_G) / sig_G))
        except np.linalg.LinAlgError:
            pass

    val_ok = (validation['fish_tot_posdef']
              and validation['n_neg_dF_diag'] == 0
              and (validation['sigma_check'] is None
                   or validation['sigma_check'] > -1e-8))
    validation['ok'] = bool(val_ok)
    if not val_ok:
        print(f"   *** VALIDATION FAILED for {path.name}: {validation}")
        print(f"   *** Fish_tot from this file should NOT be used for "
              f"forecasts until this is understood.")

    if verbose:
        diag_pct = 100 * np.diag(dFish_SSC) / np.diag(Fish_Gauss)
        print(f"   max |dF_ii / F_ii^G| = {np.max(np.abs(diag_pct)):.2f}%   "
              f"total {time.time()-t_file:.0f}s")

    out = {
        'Fish_Gauss':    Fish_Gauss,
        'dFish_SSC':     dFish_SSC,
        'Fish_tot':      Fish_tot,
        'params':        params,
        'n_params':      n_params,
        'ell_min':       int(ells[0]),
        'ell_max':       int(ells[-1]),
        'n_ells':        len(ells),
        'ell_ref':       int(ell_ref),
        'n_Cl_ref':      n_Cl_ref,
        'cosmo_tag':     cosmo_tag,
        'source_file':   path.name,
        'response_mode': response_mode,
        'fsky_per_probe': dict(fsky_per_probe) if fsky_per_probe else None,
        'validation':    validation,
    }
    if return_intermediates:
        out['I_db'] = I_db
        out['Ymat'] = Ymat
        out['Smat'] = Smat
        out['Cl_list_ref']  = Cl_list_ref
        out['Obs_list_ref'] = Obs_list_ref
    return out


# ============================================================================
# Sanity check: the self-consistency probe
# ============================================================================

def verify_fisher_consistency(path: Path, verbose: bool = True) -> dict:
    """Recompute F_G from derivs + icov and compare to sum_ell data[ell]['fish'].

    Reproduces the original cell 41 check: makes sure the precomputed per-ell
    Fishers in the data dict equal what you'd derive from the same dict's
    derivs and cov entries.
    """
    data    = np.load(path, allow_pickle=True).item()
    n_p     = len(data['params'])
    ells    = sorted(k for k in data.keys() if k != 'params')
    F_pre    = np.zeros((n_p, n_p))
    F_recomp = np.zeros((n_p, n_p))
    for ell in ells:
        d      = data[ell]
        if len(d['Cl_list']) == 0:
            continue                      # empty tail entry
        icov   = precond_inverse(d['cov'])
        derivs = d['derivs']
        F_pre    += d['fish']
        F_recomp += derivs.T @ icov @ derivs

    rel = np.abs(F_pre - F_recomp) / np.maximum(np.abs(F_pre), 1e-300)
    out = {
        'F_precomputed':  F_pre,
        'F_recomputed':   F_recomp,
        'max_abs_diff':   float(np.max(np.abs(F_pre - F_recomp))),
        'max_rel_diff':   float(np.max(rel)),
        'agree_machine':  bool(np.allclose(F_pre, F_recomp, rtol=1e-8)),
    }
    if verbose:
        print(f"verify_fisher_consistency({Path(path).name}):")
        print(f"   max abs diff = {out['max_abs_diff']:.3e}")
        print(f"   max rel diff = {out['max_rel_diff']:.3e}")
        print(f"   agree (rtol=1e-8) = {out['agree_machine']}")
    return out


# ============================================================================
# Subset extraction: 3x2-from-6x2 and similar
# ============================================================================

def subset_data(data: dict, keep_predicate) -> dict:
    """Return a NEW data dict filtered to spectra matching keep_predicate(obs1, obs2).

    Use for the 3x2-from-6x2 extraction (the original cells 62-67):

        from ssc_pipeline import subset_data, keep_only_3x2
        data_3x2 = subset_data(data, keep_only_3x2())

    Per-ell Cl/Cl_list/Obs_list/derivs/cov are sliced to the kept rows; the
    per-ell Fisher is recomputed from the kept derivs and kept cov (so the
    result is consistent and can be fed back through compute_ssc_for_file).
    """
    out = {'params': list(data['params'])}
    ells = sorted(k for k in data.keys() if k != 'params')

    for ell in ells:
        d    = data[ell]
        obs  = list(d['Obs_list'])
        keep = np.array([keep_predicate(o1, o2) for o1, o2 in obs], dtype=bool)
        if not keep.any():
            continue

        kept_obs    = [obs[i]            for i in range(len(obs)) if keep[i]]
        kept_cl_lst = [d['Cl_list'][i]   for i in range(len(obs)) if keep[i]]

        sub_cov    = d['cov'][np.ix_(keep, keep)]
        sub_derivs = d['derivs'][keep, :]
        icov_sub   = precond_inverse(sub_cov)
        sub_fish   = sub_derivs.T @ icov_sub @ sub_derivs
        sub_fish   = 0.5 * (sub_fish + sub_fish.T)

        out[ell] = {
            'fish':     sub_fish,
            'cov':      sub_cov,
            'derivs':   sub_derivs,
            'Cl':       d['Cl'][keep],
            'Cl_list':  kept_cl_lst,
            'Obs_list': kept_obs,
            'f_sky':    d.get('f_sky', 1.0),
        }
    return out


def keep_only_3x2():
    """keep_predicate that drops every spectrum involving CMB lensing or T/E."""
    def pred(o1, o2):
        return not (is_cmb_lensing(o1) or is_cmb_lensing(o2) or
                    is_cmb_temp_or_pol(o1) or is_cmb_temp_or_pol(o2))
    return pred


# ============================================================================
# Chimera
# ============================================================================

def chimera(gauss_from: dict, ssc_from: dict, label: str = 'chimera') -> dict:
    """Combine F_Gauss from one result with dFish_SSC from another.

    If the two parameter lists differ in order but have the same set, the
    ssc dF is permuted into the gauss order.  If the sets differ, raises.
    """
    p_g = list(gauss_from['params'])
    p_s = list(ssc_from  ['params'])
    if p_g != p_s:
        if set(p_g) != set(p_s):
            raise ValueError(f"chimera: parameter sets differ\n"
                             f"  gauss: {p_g}\n  ssc:   {p_s}")
        perm = [p_s.index(p) for p in p_g]
        dF   = ssc_from['dFish_SSC'][np.ix_(perm, perm)]
    else:
        dF = ssc_from['dFish_SSC']

    F_G = gauss_from['Fish_Gauss']
    F_t = F_G - dF
    return {
        'Fish_Gauss': F_G,
        'dFish_SSC':  dF,
        'Fish_tot':   F_t,
        'params':     p_g,
        'label':      label,
        'gauss_from': gauss_from.get('source_file'),
        'ssc_from':   ssc_from.get('source_file'),
    }


# ============================================================================
# Batch helpers
# ============================================================================

def run_batch(
    input_files,
    output_dir,
    kernels,
    z,
    responses,
    cosmo,
    S_cache: Optional[dict] = None,
    cosmo_tag: str = 'default',
    verbose: bool = True,
    response_mode: str = 'per_ell',
    fsky_per_probe=None,
) -> list:
    """Process a list of files; save <stem>_with_SSC.npy to output_dir per file.

    fsky_per_probe may be a dict (applied to every file) or a callable
    path -> dict, useful when one directory mixes Planck and SO/S4 files:

        def fsky_map(path):
            fP = 0.7 if 'planck' in path.name.lower() else 0.4
            return {'phi': fP, 'G': 0.36, 'L': 0.36, 'T': 1.0, 'E': 1.0}
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if S_cache is None:
        S_cache = {}

    summary = []
    for path in input_files:
        path = Path(path)
        fmap = fsky_per_probe(path) if callable(fsky_per_probe) else fsky_per_probe
        try:
            res = compute_ssc_for_file(
                path, kernels, z, responses, cosmo,
                S_cache=S_cache, cosmo_tag=cosmo_tag, verbose=verbose,
                response_mode=response_mode, fsky_per_probe=fmap,
            )
        except Exception as e:
            print(f"   ERROR processing {path.name}: {e!r}")
            summary.append({'file': path.name, 'status': f'ERROR: {e}'})
            continue

        out_path = output_dir / (path.stem + '_with_SSC.npy')
        np.save(out_path, res, allow_pickle=True)

        diag_ratio = np.diag(res['dFish_SSC']) / np.diag(res['Fish_Gauss'])
        val = res.get('validation', {})
        summary.append({
            'file':            path.name,
            'cosmo_tag':       res['cosmo_tag'],
            'response_mode':   res.get('response_mode', '?'),
            'n_params':        res['n_params'],
            'n_ells':          res['n_ells'],
            'max_dF_F_pct':    float(100 * np.max(np.abs(diag_ratio))),
            'fish_tot_posdef': val.get('fish_tot_posdef'),
            'sigma_check_min': val.get('sigma_check'),
            'output':          str(out_path),
            'status':          'OK' if val.get('ok', True) else 'VALIDATION FAILED',
        })
        if verbose:
            print(f"   -> {out_path.name}  ({out_path.stat().st_size / 1024:.1f} KB)")

    return summary


def load_shared_resources(
    kernels_dir,
    responses_file,
    cosmology_params: Optional[dict] = None,
    cosmo_tag: str = 'default',
    response_clean: str = 'fabien',
    response_threshold: float = 5.0,
) -> dict:
    """One-shot loader for everything that's shared across files.

    response_clean / response_threshold are forwarded to load_responses
    ('fabien' = legacy whole-curve zeroing, 'clip' recommended, 'entry',
    'none')."""
    kernels, z = load_kernels(kernels_dir)
    responses  = load_responses(responses_file, mode=response_clean,
                                threshold=response_threshold)
    cosmo      = build_cosmo(cosmology_params)
    return {
        'kernels':   kernels,
        'z':         z,
        'responses': responses,
        'cosmo':     cosmo,
        'cosmo_tag': cosmo_tag,
    }
