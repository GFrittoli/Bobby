"""Gaussian covariance of the angular power spectra, and its inverse, ell by ell.

For spectra AB and CD at multipole ell

    Cov(C^AB, C^CD) = [C~^AC C~^BD + C~^AD C~^BC] / [(2 ell + 1) f_sky(AB, CD)],
    C~ = C + N  (signal plus noise).

f_sky (``covariance.fsky_method``):

geom     (f_A f_B f_C f_D)^(1/4), from the f_sky of each field's probe
overall  one value for everything: ``covariance.fsky_overall``
min      min(f_A, f_B, f_C, f_D)
overlap  f_AB f_CD / f_ABCD, with f_AB the sky common to the footprints of A
         and B and f_ABCD that common to all four (Saraf et al. 2021, Eq. 20):
         the covariance of spectra averaged over the area their maps share
split    the sky cut into regions seen by the same footprints (e.g. CMB and
         galaxies; CMB only): one Fisher per region, all its fields at f =
         its area, summed. Exact for independent regions; factorises.

Footprints (overlap, split): every Cl probe has its own footprint, of area its
f_sky, unless probes share a name in ``footprint``. Two footprints overlap by
``covariance.fsky_overlap`` ({"SO_lensing & euclid": 0.3}, probe or footprint
names) or, by default, are nested (overlap = the smaller area). The sky common
to three or more footprints is taken as the smallest pairwise overlap, exact
for nested footprints or for two of them.

Which spectra enter, at which multipoles (per case, see config.Case):

1. the fields of the case's probes, minus ``exclude_fields``;
2. the multipole range of every field (probe ``ell`` block), capped by the
   case's ``ell_cap``; the range of a spectrum from those of its two fields
   (``covariance.pair_rule``, see cuts.py);
3. ``spectrum_ell`` overrides the range of single spectra ({"TxE": [30, 1000]});
4. spectra dropped by ``exclude_crosses``, ``auto_only``, ``exclude_spectra``
   or not matched by ``only_spectra``. Patterns match either ordering and
   accept wildcards: "TxT", "W1xW14", "Tx*", "W*xP".

Inversion (``covariance.inversion``):

field    invert the covariance of the *fields* C~ (rescaled to unit diagonal)
         and build the inverse covariance of the spectra analytically,
         (2ell+1)[M^AC M^BD + M^AD M^BC]/(n_AB n_CD), M = C~^-1, n_AB = 2 for
         auto-spectra. Exact and fast, but only when the active spectra are
         all the pairs of the active fields (strict pair rule, no selection of
         single spectra) and f_sky factorises (geom or overall). Cases where
         it does not apply use ``covariance.fallback`` (default numpy_inv) and
         say so.
other    build the covariance of the active spectra and invert it with that
         method of linalg.py (numpy_inv, SFX_method, ...), with the
         ``precondition``, ``regularization`` and ``digits`` options.

Source (``covariance.source``): "gaussian" (above, the default) or "shipped":
the covariance that came with ``theory.cl_tables`` (e.g. the hi_class products),
restricted to the active spectra at every ell and inverted with
``covariance.fallback``; noise and f_sky are then those of the producer.

Saving the inverses (``covariance.cache``): inverting the covariance at every
ℓ can be slow (flint, SFX_method, mpmath, or the fallback used when single
spectra or cross-bins are removed from the data vector). The per-ℓ inverse
blocks are then saved to ``outputs/<run>/precision/<case>_<key>.npz`` and read
back the next time, by any stage and any run with the same output folder. The
key hashes everything they depend on: the spectra and noise of the case's
fields, the active spectra and their ℓ ranges, the f_sky values, and every
covariance option. A change of derivatives, parameters, priors or SSC
therefore reuses them. "auto" (default) saves when the inversion is not the
fast 'field' one; true always; false never. ``cache_max_gb`` (default 2)
skips saving a case whose blocks would be larger.

``PROGRESS`` (module attribute): if set to a function f(ell, ell_last), it is
called at every multipole of every case loop (used by the GUI's progress bars).

``case_blocks`` yields, at every multipole with active spectra, a ``Block``
whose inverse covariance is diag(w) P diag(w). For 'field' P carries no f_sky
and w = f_sky^(1/2) per spectrum; for the other inversions P is the full
inverse and w = 1. With 'split' there is one block per sky region at every
multipole (``Block.region``). The Fisher matrix, the SSC and the bias all loop
over it.
``case_covariances`` yields the covariance matrices themselves (to look at or
save them).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Iterator

import numpy as np

from . import cuts, linalg, noise

PROGRESS = None        # optional f(ell, ell_last), called in every case loop (GUI progress bars)


@dataclass
class Block:
    ell: int
    spectra: np.ndarray       # indices of the active spectra in the global key list
    left: np.ndarray          # case-field index of the first leg of each spectrum
    right: np.ndarray         # ... and of the second
    precision: np.ndarray     # P
    weight: np.ndarray        # w: inverse covariance = diag(w) P diag(w)
    fsky_spectrum: np.ndarray # effective f_AB per spectrum (used by the SSC)
    region: int = 0           # sky region of the block (fsky_method 'split'; else 0)


@dataclass
class Footprints:
    """Sky footprints of a case's fields, their overlaps and the regions they cut the sky into."""
    names: list               # footprint names
    of_field: np.ndarray      # footprint index of every case field
    area: np.ndarray          # f_sky of every footprint
    common: np.ndarray        # sky common to a set of footprints, indexed by its bitmask
    regions: list             # (fields seen there as a bool mask, area, footprint names)

    @property
    def field_bits(self):
        return 1 << self.of_field

    def field_overlap(self, left, right):
        """f_AB: sky common to the footprints of the fields left[i] and right[i]."""
        return self.common[self.field_bits[left] | self.field_bits[right]]

    def describe(self) -> dict:
        return {"names": list(self.names), "of_field": self.of_field.tolist(),
                "common": np.round(self.common, 12).tolist()}


def case_footprints(cfg, field_probe) -> Footprints:
    """Footprints of the fields of a case (see the module docstring)."""
    def footprint(probe):
        return probe.spec.get("footprint") or probe.name

    names, area = [], []
    for _, probe in field_probe:
        name = footprint(probe)
        if name not in names:
            names.append(name)
            area.append(float(probe.spec["fsky"]))
        elif abs(area[names.index(name)] - float(probe.spec["fsky"])) > 1e-12:
            raise ValueError(f"footprint {name!r}: its probes have different f_sky")
    of_field = np.array([names.index(footprint(p)) for _, p in field_probe], int)
    given = {}
    for key, value in (cfg.covariance.get("fsky_overlap") or {}).items():
        a, b = (x.strip() for x in key.split("&"))
        a, b = (footprint(cfg.probes[x]) if x in cfg.probes else x for x in (a, b))
        given[frozenset((a, b))] = float(value)
    n = len(names)

    def pair(i, j):
        if i == j:
            return area[i]
        return given.get(frozenset((names[i], names[j])), min(area[i], area[j]))

    common = np.zeros(1 << n)
    for mask in range(1, 1 << n):
        members = [i for i in range(n) if mask >> i & 1]
        common[mask] = min(pair(i, j) for i in members for j in members)
    regions = []
    for mask in range(1, 1 << n):
        # area seen by exactly these footprints (inclusion-exclusion over the larger sets)
        a = sum((-1) ** bin(sup ^ mask).count("1") * common[sup]
                for sup in range(mask, 1 << n) if sup & mask == mask)
        if a < -1e-9:
            raise ValueError(f"covariance.fsky_overlap: the overlaps of {names} are inconsistent "
                             f"(negative area for {[names[i] for i in range(n) if mask >> i & 1]})")
        if a > 1e-9:
            regions.append((np.isin(of_field, [i for i in range(n) if mask >> i & 1]), float(a),
                            [names[i] for i in range(n) if mask >> i & 1]))
    regions.sort(key=lambda r: -int(r[0].sum()))
    return Footprints(names, of_field, np.asarray(area), common, regions)


def spectrum_precision(field_cov, ell, left, right):
    """Inverse covariance of the spectra between the active fields (no f_sky)."""
    diagonal = np.diag(field_cov)
    if np.any(diagonal <= 0) or not np.all(np.isfinite(diagonal)):
        raise np.linalg.LinAlgError(f"ell={ell}: invalid field-covariance diagonal")
    scale = 1.0 / np.sqrt(diagonal)
    inverse = scale[:, None] * np.linalg.inv(field_cov * np.outer(scale, scale)) * scale[None, :]
    multiplicity = 1.0 + (left == right)
    precision = (2 * ell + 1) * (
        inverse[left[:, None], left[None, :]] * inverse[right[:, None], right[None, :]]
        + inverse[left[:, None], right[None, :]] * inverse[right[:, None], left[None, :]]
    ) / np.outer(multiplicity, multiplicity)
    return 0.5 * (precision + precision.T)


def pair_fsky(left, right, fsky, method, f_overall=None, footprints=None):
    """f_sky(AB, CD) of every pair of spectra (left[i], right[i]): Cov = Cov_full-sky / f_sky(AB, CD).

    For 'split' this is the overlap rule: the covariance of each spectrum averaged over
    the sky its two maps share (the Fisher itself uses the regions, see _compute_blocks).
    """
    left, right = np.asarray(left, int), np.asarray(right, int)
    A, B = left[:, None], right[:, None]
    C, D = left[None, :], right[None, :]
    if method == "geom":
        return (fsky[A] * fsky[B] * fsky[C] * fsky[D]) ** 0.25
    if method == "min":
        return np.minimum(np.minimum(fsky[A], fsky[B]), np.minimum(fsky[C], fsky[D]))
    if method in ("overlap", "split"):
        bits = footprints.field_bits[left] | footprints.field_bits[right]
        f_ab = footprints.common[bits]
        return np.outer(f_ab, f_ab) / footprints.common[np.bitwise_or.outer(bits, bits)]
    if f_overall is None:
        raise ValueError("fsky_overall is required with fsky_method 'overall'")
    return np.full((left.size, left.size), float(f_overall))


def spectrum_covariance(field_cov, ell, left, right, fsky, method, f_overall=None, footprints=None):
    """Gaussian covariance of the spectra (left[i], right[i]) at one ell."""
    A, B = left[:, None], right[:, None]
    C, D = left[None, :], right[None, :]
    cov = (field_cov[A, C] * field_cov[B, D] + field_cov[A, D] * field_cov[B, C]) / (2 * ell + 1)
    return cov / pair_fsky(left, right, fsky, method, f_overall, footprints)


def spectrum_fsky(field_fsky, left, right, method, f_overall=None, footprints=None):
    """Effective sky fraction f_AB of each spectrum AB.

    This is sqrt(f_A f_B) for ``geom``, min(f_A, f_B) for ``min``, the sky
    common to the two footprints for ``overlap`` and ``split``, and the
    configured scalar for ``overall``.  Keeping this definition in one place
    makes the Gaussian and SSC sky-fraction conventions agree.
    """
    field_fsky = np.asarray(field_fsky, float)
    left, right = np.asarray(left, int), np.asarray(right, int)
    if method == "geom":
        return np.sqrt(field_fsky[left] * field_fsky[right])
    if method == "min":
        return np.minimum(field_fsky[left], field_fsky[right])
    if method in ("overlap", "split"):
        return footprints.field_overlap(left, right)
    if f_overall is None:
        raise ValueError("fsky_overall is required with fsky_method 'overall'")
    return np.full(left.shape, float(f_overall))


def invert(cov, method, digits=50, precondition="auto", regularization=0.0):
    """Inverse of one covariance block (see linalg.py for the methods)."""
    return linalg.invert(cov, method, digits=digits, regularization=regularization,
                         precondition=linalg.wants_precondition(precondition, method, "covariance"))


def _matches(a: str, b: str, patterns) -> bool:
    return any(fnmatchcase(f"{a}x{b}", p) or fnmatchcase(f"{b}x{a}", p) for p in patterns)


def case_inversion(cfg, case) -> tuple[str, str]:
    """(inversion used for this case, reason if it is the fallback)."""
    if cfg.covariance.get("source") == "shipped":
        return cfg.covariance["fallback"], "shipped covariance"
    inv = cfg.covariance["inversion"]
    if inv != "field":
        return inv, ""
    reasons = []
    if cfg.covariance["pair_rule"] != "strict":
        reasons.append("pair_rule is not 'strict'")
    if cfg.covariance["fsky_method"] in ("min", "overlap"):
        reasons.append(f"fsky_method '{cfg.covariance['fsky_method']}' does not factorise over fields")
    if case.spectrum_level:
        reasons.append("the case selects single spectra")
    if reasons:
        return cfg.covariance["fallback"], "; ".join(reasons)
    return "field", ""


def case_setup(cfg, case, cls, all_fields):
    """Everything about a case that does not depend on ell."""
    field_probe = cfg.case_fields(case)
    names = [f for f, _ in field_probe]
    global_index = {f: i for i, f in enumerate(all_fields)}
    n_ell = len(cls["ls"])
    ell_max_grid = n_ell - 1
    signal = np.empty((len(names), len(names), n_ell))
    for a, fa in enumerate(names):
        for b in range(a, len(names)):
            fb = names[b]
            key = f"{fa}x{fb}" if global_index[fa] <= global_index[fb] else f"{fb}x{fa}"
            signal[a, b] = signal[b, a] = np.asarray(cls[key], float)
    lmin, lmax = cuts.field_ranges(field_probe, ell_max_grid)
    if case.ell_cap:
        lmin = np.maximum(lmin, case.ell_cap[0])
        lmax = np.minimum(lmax, case.ell_cap[1])

    # every spectrum of the case (upper triangle of the case fields, row by row)
    pairs = [(i, j) for i in range(len(names)) for j in range(i, len(names))]
    plo, phi = cuts.pair_ranges(names, lmin, lmax, cfg.covariance["pair_rule"])
    for pattern, (lo, hi) in case.spectrum_ell.items():
        for k, (i, j) in enumerate(pairs):
            if _matches(names[i], names[j], [pattern]):
                if lo is not None:
                    plo[k] = int(lo)
                if hi is not None:
                    phi[k] = min(int(hi), ell_max_grid)
    keep = np.ones(len(pairs), bool)
    probe_of = [p.name for _, p in field_probe]
    for k, (i, j) in enumerate(pairs):
        a, b = names[i], names[j]
        if i != j and any({probe_of[i], probe_of[j]} == {pa, pb} and pa != pb
                          for pa, pb in case.exclude_crosses):
            keep[k] = False
        if i != j and probe_of[i] == probe_of[j] and probe_of[i] in case.auto_only:
            keep[k] = False
        if case.exclude_spectra and _matches(a, b, case.exclude_spectra):
            keep[k] = False
        if case.only_spectra and not _matches(a, b, case.only_spectra):
            keep[k] = False
    keep &= plo <= phi
    return dict(field_probe=field_probe, names=names,
                noise=noise.field_noise(cfg, field_probe, n_ell),
                signal=signal, lmin=lmin, lmax=lmax, pairs=pairs, plo=plo, phi=phi, keep=keep,
                fsky=np.asarray([float(p.spec["fsky"]) for _, p in field_probe]),
                footprints=case_footprints(cfg, field_probe),
                global_index=global_index, n_ell=n_ell)


def case_spectra(cfg, case, cls, all_fields) -> list[tuple[str, int, int]]:
    """(spectrum, lmin, lmax) of every spectrum the case uses."""
    s = case_setup(cfg, case, cls, all_fields)
    names = s["names"]
    return [(f"{names[i]}x{names[j]}", int(lo), int(hi))
            for (i, j), lo, hi, k in zip(s["pairs"], s["plo"], s["phi"], s["keep"]) if k]


def _global_keys(s, keys):
    names, gidx = s["names"], s["global_index"]
    key_index = {k: i for i, k in enumerate(keys)}
    return np.array([key_index[f"{names[i]}x{names[j]}" if gidx[names[i]] <= gidx[names[j]]
                               else f"{names[j]}x{names[i]}"] for i, j in s["pairs"]])


def _fsky(cfg, s):
    if cfg.covariance["fsky_method"] == "overall":
        return np.full(len(s["names"]), float(cfg.covariance["fsky_overall"]))
    return s["fsky"]


def case_covariances(cfg, case, cls, all_fields, keys, ells=None):
    """(ell, spectrum names, covariance) at every multipole with active spectra
    (or at ``ells``): the matrices the inversion sees. For 'split', whose Fisher
    uses each sky region apart, the covariance of the spectra averaged over the
    sky their maps share (the overlap rule)."""
    s = case_setup(cfg, case, cls, all_fields)
    gkey = _global_keys(s, keys)
    pi = np.array([p[0] for p in s["pairs"]])
    pj = np.array([p[1] for p in s["pairs"]])
    fsky = _fsky(cfg, s)
    for ell in (range(2, s["n_ell"]) if ells is None else ells):
        act = np.flatnonzero(s["keep"] & (s["plo"] <= ell) & (ell <= s["phi"]))
        if act.size == 0:
            continue
        field_cov = s["signal"][:, :, ell].copy()
        field_cov.flat[:: len(s["names"]) + 1] += s["noise"][:, ell]
        cov = spectrum_covariance(field_cov, ell, pi[act], pj[act], fsky, cfg.covariance["fsky_method"],
                                  cfg.covariance.get("fsky_overall"), s["footprints"])
        yield ell, [keys[k] for k in gkey[act]], cov


def case_variances(cfg, case, cls, all_fields, keys):
    """(ell, spectrum indices, Var[C]) at every multipole with active spectra: the
    diagonal of the covariance (Gaussian, or the shipped one)."""
    s = case_setup(cfg, case, cls, all_fields)
    gkey = _global_keys(s, keys)
    pi = np.array([p[0] for p in s["pairs"]])
    pj = np.array([p[1] for p in s["pairs"]])
    fsky = _fsky(cfg, s)
    shipped = cls.get("_covariance") if cfg.covariance.get("source") == "shipped" else None
    for ell in range(2, s["n_ell"]):
        act = np.flatnonzero(s["keep"] & (s["plo"] <= ell) & (ell <= s["phi"]))
        if act.size == 0:
            continue
        if shipped is not None:
            yield ell, gkey[act], shipped[ell][gkey[act], gkey[act]]
            continue
        t = s["signal"][:, :, ell].copy()
        t.flat[:: len(s["names"]) + 1] += s["noise"][:, ell]
        a, b = pi[act], pj[act]
        f = spectrum_fsky(fsky, a, b, cfg.covariance["fsky_method"], cfg.covariance.get("fsky_overall"),
                          s["footprints"])
        yield ell, gkey[act], (t[a, a] * t[b, b] + t[a, b] ** 2) / ((2 * ell + 1) * f)


def _cache_key(cfg, s, gkey, inversion, shipped) -> str:
    h = hashlib.sha1()
    for arr in (s["signal"], s["noise"], s["keep"], s["plo"], s["phi"], s["lmin"], s["lmax"], s["fsky"], gkey):
        h.update(np.ascontiguousarray(arr).tobytes())
    if shipped is not None:
        h.update(np.ascontiguousarray(shipped[:, gkey][:, :, gkey]).tobytes())
    opts = {k: cfg.covariance.get(k) for k in ("source", "fsky_method", "fsky_overall", "pair_rule",
                                                "precondition", "regularization", "digits")}
    if opts["fsky_method"] in ("overlap", "split"):
        opts["footprints"] = s["footprints"].describe()
    h.update(json.dumps({**opts, "inversion": inversion, "names": s["names"]}, sort_keys=True).encode())
    return h.hexdigest()[:16]


def _wants_cache(cfg, inversion) -> bool:
    setting = cfg.covariance.get("cache", "auto")
    return bool(setting) if setting != "auto" else inversion != "field" or cfg.covariance.get("source") == "shipped"


def _load_blocks(path):
    with np.load(path) as d:
        ells, n = d["ells"], d["sizes"]
        start = np.concatenate([[0], np.cumsum(n)])
        pstart = np.concatenate([[0], np.cumsum(n ** 2)])
        cols = {k: d[k] for k in ("spectra", "left", "right", "weight", "fsky_spectrum", "precision")}
        region = d["region"] if "region" in d.files else np.zeros(len(ells), int)
    for k, ell in enumerate(ells):
        a, b = start[k], start[k + 1]
        yield Block(int(ell), cols["spectra"][a:b], cols["left"][a:b], cols["right"][a:b],
                    cols["precision"][pstart[k]:pstart[k + 1]].reshape(n[k], n[k]),
                    cols["weight"][a:b], cols["fsky_spectrum"][a:b], int(region[k]))


def _save_blocks(path, blocks):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, ells=np.array([b.ell for b in blocks]), sizes=np.array([len(b.spectra) for b in blocks]),
             spectra=np.concatenate([b.spectra for b in blocks]), left=np.concatenate([b.left for b in blocks]),
             right=np.concatenate([b.right for b in blocks]), weight=np.concatenate([b.weight for b in blocks]),
             fsky_spectrum=np.concatenate([b.fsky_spectrum for b in blocks]),
             precision=np.concatenate([b.precision.ravel() for b in blocks]),
             region=np.array([b.region for b in blocks]))
    tmp.replace(path)


def case_blocks(cfg, case, cls, all_fields, keys) -> Iterator[Block]:
    """A ``Block`` for every multipole with at least one active spectrum (read from the
    saved inverses when they exist, see ``covariance.cache``)."""
    s = case_setup(cfg, case, cls, all_fields)
    inversion, _ = case_inversion(cfg, case)
    shipped = cls.get("_covariance") if cfg.covariance.get("source") == "shipped" else None
    used = s["keep"] & (s["plo"] <= s["phi"])
    last = int(min(s["n_ell"] - 1, s["phi"][used].max() if used.any() else s["n_ell"] - 1))   # for PROGRESS
    if not _wants_cache(cfg, inversion):
        for b in _compute_blocks(cfg, case, cls, keys, s):
            if PROGRESS is not None:
                PROGRESS(b.ell, last)
            yield b
        return
    gkey = _global_keys(s, keys)
    path = cfg.output_dir / "precision" / f"{case.name}_{_cache_key(cfg, s, gkey, inversion, shipped)}.npz"
    if path.exists():
        for b in _load_blocks(path):
            if PROGRESS is not None:
                PROGRESS(b.ell, last)
            yield b
        return
    limit = float(cfg.covariance.get("cache_max_gb", 2.0)) * 1e9
    kept, size = [], 0
    for b in _compute_blocks(cfg, case, cls, keys, s):
        if PROGRESS is not None:
            PROGRESS(b.ell, last)
        if kept is not None:
            size += b.precision.nbytes
            if size <= limit:
                kept.append(b)
            else:
                kept = None
        yield b
    if kept:
        _save_blocks(path, kept)


def _compute_blocks(cfg, case, cls, keys, s) -> Iterator[Block]:
    names = s["names"]
    fmethod = cfg.covariance["fsky_method"]
    inversion, _ = case_inversion(cfg, case)
    options = dict(digits=cfg.covariance["digits"], precondition=cfg.covariance["precondition"],
                   regularization=cfg.covariance["regularization"])
    f_overall = cfg.covariance.get("fsky_overall")
    fsky = _fsky(cfg, s)
    gkey = _global_keys(s, keys)
    pi = np.array([p[0] for p in s["pairs"]])
    pj = np.array([p[1] for p in s["pairs"]])
    pair_pos = {p: k for k, p in enumerate(s["pairs"])}

    shipped = None
    if cfg.covariance.get("source") == "shipped":
        shipped = cls.get("_covariance")
        if shipped is None:
            raise ValueError("covariance.source 'shipped': the spectra carry no covariance "
                             "(theory.cl_tables covariance / covariance_file)")
    footprints = s["footprints"]
    # 'split': every sky region apart, its fields at f = its area; otherwise one region, the whole case
    regions = ([(fields_in, area) for fields_in, area, _ in footprints.regions] if fmethod == "split"
               else [(np.ones(len(names), bool), None)])
    in_region = [fields_in[pi] & fields_in[pj] for fields_in, _ in regions]
    layout = {}
    for ell in range(2, s["n_ell"]):
        if shipped is not None:
            act = np.flatnonzero(s["keep"] & (s["plo"] <= ell) & (ell <= s["phi"]))
            if act.size == 0:
                continue
            g = gkey[act]
            P = invert(shipped[ell][np.ix_(g, g)], inversion, **options)
            yield Block(ell, g, pi[act], pj[act], P, np.ones(act.size), np.ones(act.size))
            continue
        for r, (fields_in, area) in enumerate(regions):
            if inversion == "field":
                active_f = tuple(int(i) for i in np.flatnonzero((s["lmin"] <= ell) & (ell <= s["lmax"]) & fields_in))
                if not active_f:
                    continue
                if (r, active_f) not in layout:
                    loc_l, loc_r, gl, gr = [], [], [], []
                    for a, fi in enumerate(active_f):
                        for b, fj in enumerate(active_f[a:], start=a):
                            loc_l.append(a); loc_r.append(b); gl.append(fi); gr.append(fj)
                    gl, gr = np.asarray(gl), np.asarray(gr)
                    spectra = gkey[[pair_pos[(i, j)] for i, j in zip(gl, gr)]]
                    leg = (fsky[gl] * fsky[gr]) ** 0.25 if area is None else np.full(gl.size, area ** 0.5)
                    layout[r, active_f] = (np.asarray(loc_l), np.asarray(loc_r), gl, gr, spectra, leg)
                loc_l, loc_r, gl, gr, spectra, leg = layout[r, active_f]
                a = np.asarray(active_f)
                field_cov = s["signal"][:, :, ell][np.ix_(a, a)].copy()
                field_cov.flat[:: len(a) + 1] += s["noise"][a, ell]
                P = spectrum_precision(field_cov, ell, loc_l, loc_r)
                yield Block(ell, spectra, gl, gr, P, leg, leg ** 2, r)
            else:
                act = np.flatnonzero(s["keep"] & (s["plo"] <= ell) & (ell <= s["phi"]) & in_region[r])
                if act.size == 0:
                    continue
                field_cov = s["signal"][:, :, ell].copy()
                field_cov.flat[:: len(names) + 1] += s["noise"][:, ell]
                if area is None:
                    cov = spectrum_covariance(field_cov, ell, pi[act], pj[act], fsky, fmethod, f_overall, footprints)
                    fs = spectrum_fsky(s["fsky"], pi[act], pj[act], fmethod, f_overall, footprints)
                else:
                    cov = spectrum_covariance(field_cov, ell, pi[act], pj[act], fsky, "overall", area)
                    fs = np.full(act.size, area)
                P = invert(cov, inversion, **options)
                yield Block(ell, gkey[act], pi[act], pj[act], P, np.ones(act.size), fs, r)
