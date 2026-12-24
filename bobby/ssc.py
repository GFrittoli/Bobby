"""Super-sample covariance (SSC) correction to the Cl Fisher matrix.

Modes larger than the survey change the mean density inside it, and every
spectrum responds together:

    Cov_SSC(C^AB_ell, C^CD_ell') = R^AB_ell C^AB_ell  S_{AB,CD}  R^CD_ell' C^CD_ell'

R: response functions (``ssc.response_file``); S: variance of the background
mode seen through the tracers' redshift kernels (``ssc.kernels_dir``),
computed by PySSC. With the Gaussian blocks of ``covariance.case_blocks``

    F_tot = F_G - Y^T S (1 + I S)^-1 Y,
    I = sum_ell u^T P u,   Y = sum_ell u^T P (w dC/dtheta),

For ``geom`` and ``overall``, u = R C w / sqrt(f_AB), with
f_AB = sqrt(f_A f_B) or f_overall.  For ``min`` and ``overlap`` the
non-separable factor 1/f_sky(AB, CD) of the Gaussian covariance
(covariance.pair_fsky: 1/min(f_AB, f_CD), or f_ABCD/(f_AB f_CD)) is applied
directly to S.  For ``split`` every sky region gets its own correction, with
S/f_region, and the regions are summed: within the f_sky scaling of S the
background modes of disjoint regions are independent, as their Gaussian parts.

Only fields with an SSC tracer take part: each Cl probe names its tracer
('G' for galaxy clustering, 'L' for weak lensing, bins numbered from 1 in the
probe's field order; the CMB-lensing field P is 'phi'). T and E have no
response and drop out.
"""
from __future__ import annotations

import hashlib
import sys

import numpy as np

from . import covariance


def _pipeline(cfg):
    pyssc = cfg.ssc.get("pyssc_dir")
    if pyssc and str(cfg.resolve(pyssc)) not in sys.path:
        sys.path.insert(0, str(cfg.resolve(pyssc)))
    from . import ssc_pipeline
    if int(cfg.ssc.get("pyssc_convention", 0)) != ssc_pipeline.PYSSC_CONVENTION:
        raise ValueError("ssc.pyssc_convention must be 0 (see ssc_pipeline.PYSSC_CONVENTION)")
    return ssc_pipeline


def tracer_names(cfg, case):
    """{case-field index: SSC probe name} for the fields that have a tracer."""
    out = {}
    for idx, (f, probe) in enumerate(cfg.case_fields(case)):
        if probe.kind == "cmb":
            if f == "P":
                out[idx] = "phi"
            continue
        tracer = probe.spec.get("ssc_tracer")
        if tracer:
            out[idx] = f"{tracer}{probe.fields.index(f) + 1}"
    return out


def reference_spectra(cfg, case, all_fields, keys):
    """Spectra entering S: indices into keys, names 'G1-L3', probe pairs ['G1','L3']."""
    tracers = tracer_names(cfg, case)
    names_f = [f for f, _ in cfg.case_fields(case)]
    gidx = {f: i for i, f in enumerate(all_fields)}
    key_index = {k: i for i, k in enumerate(keys)}
    used = sorted(tracers)
    indices, names, pairs = [], [], []
    for n, a in enumerate(used):
        for b in used[n:]:
            fa, fb = names_f[a], names_f[b]
            k = f"{fa}x{fb}" if gidx[fa] <= gidx[fb] else f"{fb}x{fa}"
            indices.append(key_index[k])
            names.append(f"{tracers[a]}-{tracers[b]}")
            pairs.append([tracers[a], tracers[b]])
    return np.asarray(indices, int), names, pairs


def s_matrix(cfg, pairs, recompute=False):
    """S matrix for a list of probe pairs (cached in outputs/<run>/intermediates/).

    ssc.s_method: "pyssc" (PySSC on the redshift kernels, default), "spaceborne" (Spaceborne's
    sigma2_b(z1, z2) averaged over the same kernels, see ssc_spaceborne) or "file" (ssc.s_file:
    an .npz with "S" and the "pairs" it is ordered by, e.g. ["G1", "L3"]; any subset is taken).
    """
    method = cfg.ssc.get("s_method", "pyssc")
    if method == "file":
        with np.load(cfg.resolve(cfg.ssc["s_file"]), allow_pickle=True) as d:
            names = [tuple(str(x) for x in p) for p in d["pairs"]]
            S_all = np.asarray(d["S"], dtype=float)
        index = {p: i for i, p in enumerate(names)}
        index.update({(b, a): i for (a, b), i in list(index.items())})
        missing = [p for p in pairs if tuple(p) not in index]
        if missing:
            raise ValueError(f"ssc.s_file has no S for {missing[:5]}{' ...' if len(missing) > 5 else ''}")
        idx = [index[tuple(p)] for p in pairs]
        return S_all[np.ix_(idx, idx)]
    tag = hashlib.sha1(repr(pairs).encode()).hexdigest()[:12]
    path = cfg.output_dir / "intermediates" / (f"S_{len(pairs)}_{tag}.npy" if method == "pyssc"
                                               else f"S_{method}_{len(pairs)}_{tag}.npy")
    if path.exists() and not recompute:
        return np.load(path)
    sp = _pipeline(cfg)
    kernels, z = sp.load_kernels(cfg.resolve(cfg.ssc["kernels_dir"]))
    if method == "spaceborne":
        from . import ssc_spaceborne
        S = ssc_spaceborne.get_S_matrix(pairs, kernels, z, cfg, sp.DEFAULT_COSMO_PARAMS)
    elif method == "pyssc":
        cosmo = sp.build_cosmo()
        S = sp.get_S_matrix(pairs, kernels, z, cosmo, convention=int(cfg.ssc.get("pyssc_convention", 0)))
        try:
            cosmo.struct_cleanup()
            cosmo.empty()
        except Exception:
            pass
    else:
        raise ValueError(f"ssc.s_method must be pyssc, spaceborne, file or spaceborne_full, not {method!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, S)
    np.savez(path.with_suffix(".npz"), S=S, pairs=np.array(pairs))     # reusable as ssc.s_file
    return S


def load_responses(cfg):
    return _pipeline(cfg).load_responses(
        cfg.resolve(cfg.ssc["response_file"]), mode=cfg.ssc.get("response_cleaning", "fabien"),
        threshold=float(cfg.ssc.get("response_threshold", 5.0)))


def _reference_legs(cfg, case, ref_index, keys):
    field_probe = cfg.case_fields(case)
    local = {field: i for i, (field, _) in enumerate(field_probe)}
    field_fsky = np.asarray([float(probe.spec["fsky"]) for _, probe in field_probe])
    left, right = [], []
    for k in ref_index:
        a, b = keys[int(k)].split("x")
        left.append(local[a])
        right.append(local[b])
    return field_fsky, np.asarray(left, int), np.asarray(right, int), covariance.case_footprints(cfg, field_probe)


def _reference_fsky(cfg, case, ref_index, keys):
    """Effective f_AB for the reference spectra, in ``ref_index`` order."""
    field_fsky, left, right, footprints = _reference_legs(cfg, case, ref_index, keys)
    return covariance.spectrum_fsky(
        field_fsky, left, right, cfg.covariance["fsky_method"],
        cfg.covariance.get("fsky_overall"), footprints,
    )


def _reference_pair_fsky(cfg, case, ref_index, keys):
    """f_sky(AB, CD) between the reference spectra (Cov = Cov_full-sky / f_sky(AB, CD))."""
    field_fsky, left, right, footprints = _reference_legs(cfg, case, ref_index, keys)
    return covariance.pair_fsky(left, right, field_fsky, cfg.covariance["fsky_method"],
                                cfg.covariance.get("fsky_overall"), footprints)


STAGE = None          # optional f(text): what ssc_correction is doing (GUI progress bars)
_S_LABEL = {"pyssc": "S matrix with PySSC (CLASS; cached once computed)",
            "spaceborne": "S matrix: σ²_b from Spaceborne (cached once computed)", "file": "S matrix from the file"}


def _stage(text):
    if STAGE is not None:
        STAGE(text)


def ssc_correction(cfg, case, cube, cls, all_fields, keys, responses, fisher_gauss):
    """dFish_SSC and Fish_tot = Fish_Gauss - dFish_SSC for the Cl part of a case."""
    ref_index, names, pairs = reference_spectra(cfg, case, all_fields, keys)
    if len(ref_index) == 0:
        return None
    if cfg.ssc.get("s_method") == "spaceborne_full":
        _stage("Spaceborne's full SSC (minutes the first time, then cached)")
        return _spaceborne_full_correction(cfg, case, cube, cls, all_fields, keys, fisher_gauss,
                                           ref_index, pairs)
    _stage(_S_LABEL.get(cfg.ssc.get("s_method", "pyssc"), "S matrix"))
    S = s_matrix(cfg, pairs)
    if cfg.covariance["fsky_method"] in ("min", "overlap"):
        # The usual per-spectrum scaling gives 1/sqrt(f_AB f_CD).  These
        # conventions instead require 1/f_sky(AB, CD), which is not separable
        # and therefore has to be carried by the full S matrix.
        ref_fsky = _reference_fsky(cfg, case, ref_index, keys)
        S = S * np.sqrt(np.outer(ref_fsky, ref_fsky)) / _reference_pair_fsky(cfg, case, ref_index, keys)
    position = {int(k): i for i, k in enumerate(ref_index)}
    n_ref, n_par = len(ref_index), cube.shape[-1]

    sp = _pipeline(cfg)
    n_resp = next(iter(responses.values())).size
    rmap = sp.build_response_map(names, pairs, responses, n_resp)
    R = np.vstack([rmap[n] for n in names])            # (spectrum, ell - 2)
    field_mode = covariance.case_inversion(cfg, case)[0] == "field"   # the inversion this case really uses

    information, Y = {}, {}                             # per sky region ('split'; else one)
    _stage("SSC response terms, summed over ℓ")
    for b in covariance.case_blocks(cfg, case, cls, all_fields, keys):
        sel = np.array([int(k) in position for k in b.spectra])
        if not sel.any():
            continue
        if b.ell - 2 >= n_resp:
            raise ValueError(f"the responses stop at ell={n_resp + 1}; ell={b.ell} is needed")
        spectra = b.spectra[sel]
        rows = np.asarray([position[int(k)] for k in spectra])
        rc = R[rows, b.ell - 2] * np.asarray([cls[keys[k]][b.ell] for k in spectra])
        # u = R C w / f^(1/2); for 'field' w = f^(1/2) exactly, so u = R C
        u = rc if field_mode else rc * b.weight[sel] / np.sqrt(b.fsky_spectrum[sel])
        # I uses the block of the inverse covariance between responding spectra,
        # Y its full rows (non-responding spectra still carry information)
        P_rr = b.precision if sel.all() else b.precision[np.ix_(sel, sel)]
        P_rows = b.precision if sel.all() else b.precision[sel]
        I_r = information.setdefault(b.region, np.zeros((n_ref, n_ref)))
        Y_r = Y.setdefault(b.region, np.zeros((n_ref, n_par)))
        I_r[np.ix_(rows, rows)] += np.outer(u, u) * P_rr
        Y_r[rows, :] += u[:, None] * (P_rows @ (b.weight[:, None] * cube[b.ell, b.spectra, :]))

    correction = np.zeros((n_par, n_par))
    for r, I_r in information.items():
        I_r = 0.5 * (I_r + I_r.T)
        correction += Y[r].T @ S @ np.linalg.inv(np.eye(n_ref) + I_r @ S) @ Y[r]
    correction = 0.5 * (correction + correction.T)
    total = 0.5 * ((fisher_gauss - correction) + (fisher_gauss - correction).T)
    return {"dFish_SSC": correction, "Fish_tot": total, "n_Cl_ref": n_ref}


def _spaceborne_full_correction(cfg, case, cube, cls, all_fields, keys, fisher_gauss, ref_index, pairs):
    """The same correction with Spaceborne's covariance Cov_l,l' = E_l E_l'^T (ssc_spaceborne_full).

    Per block u = E w (one column per sigma2_b mode); with Spaceborne's footprint sigma2_b
    (which_sigma2_b != full_curved_sky) the partial sky is already in E, otherwise
    u = E w / f^(1/2) as for the other methods. Then I = sum_l u^T P u, Y = sum_l u^T P (w dC),
    dF = Y^T (1 + I)^-1 Y.
    """
    from . import ssc_spaceborne_full as sbf
    blocks = list(covariance.case_blocks(cfg, case, cls, all_fields, keys))
    modes = sbf.load(cfg, cube.shape[0] - 1)          # the grid's whole ell range: one run for every case
    full_sky = modes.which_sigma2_b == "full_curved_sky"
    if full_sky and cfg.covariance["fsky_method"] in ("min", "overlap"):
        raise ValueError(f"covariance.fsky_method '{cfg.covariance['fsky_method']}' is not separable: with "
                         "Spaceborne's full-sky sigma2_b use 'geom', 'overall' or 'split'")
    if not full_sky and cfg.covariance["fsky_method"] == "split":
        raise ValueError("covariance.fsky_method 'split' needs Spaceborne's full-sky sigma2_b (the footprint "
                         "sigma2_b is for the whole survey mask, not for each sky region)")
    sb_rows = modes.rows(pairs)
    # Spaceborne's densities are CCL C_ell, with the CMB-lensing kernel of the convergence kappa;
    # Bobby's phi legs follow theory.cl_grid.lensing (per leg: 1, 2/(l(l+1)) or 2/sqrt(l(l+1)))
    lensing = cfg.theory.get("cl_grid", {}).get("lensing", "potential")
    n_phi = np.array([[a, b].count("phi") for a, b in pairs])
    position = {int(k): i for i, k in enumerate(ref_index)}
    n_modes, n_par = modes.n_modes, cube.shape[-1]
    information, Y = {}, {}                             # per sky region ('split'; else one)
    for b in blocks:
        sel = np.array([int(k) in position for k in b.spectra])
        if not sel.any():
            continue
        rows = sb_rows[[position[int(k)] for k in b.spectra[sel]]]
        scale = b.weight[sel] / np.sqrt(b.fsky_spectrum[sel]) if full_sky else b.weight[sel]
        root = np.sqrt(b.ell * (b.ell + 1.0))
        leg = {"convergence": 1.0, "potential": 2.0 / root ** 2, "none": 2.0 / root}[lensing]
        scale = scale * leg ** n_phi[[position[int(k)] for k in b.spectra[sel]]]
        u = modes.at(b.ell)[rows] * scale[:, None]                    # (spectrum, mode)
        P_rr = b.precision if sel.all() else b.precision[np.ix_(sel, sel)]
        P_rows = b.precision if sel.all() else b.precision[sel]
        information[b.region] = information.get(b.region, 0) + u.T @ P_rr @ u
        Y[b.region] = Y.get(b.region, 0) + u.T @ (P_rows @ (b.weight[:, None] * cube[b.ell, b.spectra, :]))
    correction = np.zeros((n_par, n_par))
    for r, I_r in information.items():
        I_r = 0.5 * (I_r + I_r.T)
        correction += Y[r].T @ np.linalg.solve(np.eye(n_modes) + I_r, Y[r])
    correction = 0.5 * (correction + correction.T)
    total = 0.5 * ((fisher_gauss - correction) + (fisher_gauss - correction).T)
    return {"dFish_SSC": correction, "Fish_tot": total, "n_Cl_ref": len(ref_index), "n_modes": n_modes}
