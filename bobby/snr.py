"""Signal-to-noise of the spectra of a case, overall and per probe pair.

The spectra are grouped by probe pair (e.g. GC×GC, GC×WL, WL×WL, P×GC, P×WL,
P×P; a CMB probe is split into its fields T, E, P). With the same Gaussian
covariance as the Fisher matrix (the blocks of ``covariance.case_blocks``),
at every multipole

    total       (S/N)^2 = sum_ell C^T Cov^-1 C                  all the spectra
    standalone  (S/N_g)^2 = sum_ell C_g^T (Cov_gg)^-1 C_g          group g alone
    amplitudes  F_gh = sum_ell (C ∘ 1_g)^T Cov^-1 (C ∘ 1_h)        Fisher matrix of one
                amplitude A_g per group, C_g -> A_g C_g (fiducial A_g = 1)

From the amplitude Fisher matrix: S/N_g with the other groups known,
sqrt(F_gg), and marginalised over their amplitudes, 1/sqrt((F^-1)_gg) (the
detection of g within the joint data vector, the other groups' signals free).
1^T F 1 is the total (S/N)^2.

Cov_gg is the block of the full covariance (Cov = (diag(w) P diag(w))^-1, from
the precision of the block, rescaled to unit diagonal before inverting). With
fsky 'split' each sky region is an independent block and the S/N^2 add.

The accumulator keeps the cumulative values at every multipole, so the S/N
up to any ℓ_max is available (and the GUI's ℓ_max slider applies to it).
"""
from __future__ import annotations

import numpy as np

SHORT = {"galaxy_clustering": "GC", "weak_lensing": "WL"}


def field_groups(cfg, case) -> tuple[list[str], np.ndarray]:
    """(group labels, group index of every case field). Tomographic probes are one token
    each (GC, WL, or the probe name if two probes share a kind); CMB probes one per field."""
    field_probe = cfg.case_fields(case)
    names = {p.name for _, p in field_probe}
    token = []
    for f, p in field_probe:
        if p.kind == "cmb":
            token.append(f)
        elif p.kind in SHORT and sum(cfg.probes[n].kind == p.kind for n in names) == 1:
            token.append(SHORT[p.kind])
        else:
            token.append(p.name)
    order = []
    for t in token:
        if t not in order:
            order.append(t)
    return order, np.array([order.index(t) for t in token], int)


class Accumulator:
    """Fed the blocks of the Fisher loop; ``result()`` gives the cumulative S/N arrays."""

    def __init__(self, cfg, case, cls, keys):
        self.tokens, self.field_group = field_groups(cfg, case)
        nt = len(self.tokens)
        pairs = [(a, b) for a in range(nt) for b in range(a, nt)]
        self.labels = [self.tokens[a] if a == b else f"{self.tokens[a]}×{self.tokens[b]}" for a, b in pairs]
        self.pair_index = {p: k for k, p in enumerate(pairs)}
        self.signal = np.stack([np.asarray(cls[k], float) for k in keys], axis=1)   # (ell, spectrum)
        G = len(pairs)
        self.F = np.zeros((G, G))
        self.alone = np.zeros(G)
        self.count = np.zeros(G, int)           # spectra per group (at the multipole where most are active)
        self.ells, self.F_cum, self.alone_cum = [], [], []

    def _groups(self, b):
        ga, gb = self.field_group[b.left], self.field_group[b.right]
        lo, hi = np.minimum(ga, gb), np.maximum(ga, gb)
        return np.array([self.pair_index[(int(x), int(y))] for x, y in zip(lo, hi)], int)

    def add(self, b):
        s = self.signal[b.ell, b.spectra]
        g = self._groups(b)
        G = len(self.labels)
        M = b.weight[:, None] * b.precision * b.weight[None, :]       # inverse covariance
        S = np.zeros((len(s), G))
        S[np.arange(len(s)), g] = s
        self.F += S.T @ M @ S
        # covariance of the block, from its inverse rescaled to unit diagonal
        d = np.sqrt(np.abs(np.diag(M)))
        d[d == 0] = 1.0
        try:
            cov = np.linalg.inv(M / np.outer(d, d)) / np.outer(d, d)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(M / np.outer(d, d)) / np.outer(d, d)
        for k in np.unique(g):
            m = g == k
            if m.all():
                self.alone[k] += s @ M @ s
            else:
                c = cov[np.ix_(m, m)]
                e = np.sqrt(np.abs(np.diag(c)))
                e[e == 0] = 1.0
                x = s[m] / e
                self.alone[k] += x @ np.linalg.solve(c / np.outer(e, e), x)
            self.count[k] = max(self.count[k], int(m.sum()))
        if self.ells and self.ells[-1] == b.ell:          # 'split': several sky regions at one ell
            self.ells.pop(), self.F_cum.pop(), self.alone_cum.pop()
        self.ells.append(b.ell)
        self.F_cum.append(0.5 * (self.F + self.F.T))
        self.alone_cum.append(self.alone.copy())

    def result(self) -> dict:
        used = self.count > 0
        idx = np.flatnonzero(used)
        G = len(idx)
        return dict(snr_labels=np.asarray([self.labels[k] for k in idx]),
                    snr_count=self.count[idx],
                    snr_ells=np.asarray(self.ells, int),
                    snr_amp_cum=(np.asarray(self.F_cum)[:, idx][:, :, idx] if self.ells
                                 else np.zeros((0, G, G))),
                    snr_alone_cum=(np.asarray(self.alone_cum)[:, idx] if self.ells else np.zeros((0, G))))


def subsample(ells, n=200):
    """Indices of about n multipoles spread over ``ells`` (always the first and the last)."""
    m = len(ells)
    if m <= n:
        return np.arange(m)
    lin = np.linspace(0, m - 1, n // 2)
    log = np.geomspace(1, m, n // 2) - 1
    return np.unique(np.concatenate([[0, m - 1], lin, log]).astype(int))


def table(snr: dict, lmax=None) -> list[dict]:
    """Rows {group, spectra, standalone, given others, marginalised} plus a 'total' row,
    using the multipoles up to ``lmax`` (all by default)."""
    if not snr or snr.get("snr_ells") is None or not len(snr["snr_ells"]):
        return []
    ells = np.asarray(snr["snr_ells"])
    k = len(ells) - 1 if lmax is None else int(np.searchsorted(ells, lmax, side="right")) - 1
    if k < 0:
        return []
    F = np.asarray(snr["snr_amp_cum"][k], float)
    alone = np.asarray(snr["snr_alone_cum"][k], float)
    labels = [str(x) for x in snr["snr_labels"]]
    live = np.flatnonzero(np.diag(F) > 0)
    marg = np.full(len(labels), np.nan)
    if live.size:
        sub = F[np.ix_(live, live)]
        d = np.sqrt(np.diag(sub))
        try:
            C = np.linalg.inv(sub / np.outer(d, d)) / np.outer(d, d)
            with np.errstate(invalid="ignore", divide="ignore"):
                marg[live] = 1.0 / np.sqrt(np.diag(C))
        except np.linalg.LinAlgError:
            pass
    rows = [{"group": lab, "spectra": int(n), "standalone": float(np.sqrt(max(a, 0.0))),
             "given others": float(np.sqrt(max(F[i, i], 0.0))), "marginalised": float(marg[i])}
            for i, (lab, n, a) in enumerate(zip(labels, snr["snr_count"], alone))]
    total = float(np.sqrt(max(F.sum(), 0.0)))
    rows.append({"group": "total", "spectra": int(np.sum(snr["snr_count"])), "standalone": total,
                 "given others": float("nan"), "marginalised": float("nan")})
    return rows


def cumulative_standalone(snr: dict):
    """(ells, {group: S/N standalone up to ell}, total S/N up to ell) for a plot."""
    ells = np.asarray(snr["snr_ells"])
    alone = np.sqrt(np.clip(np.asarray(snr["snr_alone_cum"], float), 0, None))
    total = np.sqrt(np.clip(np.asarray(snr["snr_amp_cum"], float).sum(axis=(1, 2)), 0, None))
    return ells, {str(l): alone[:, i] for i, l in enumerate(snr["snr_labels"])}, total


def compact(snr: dict, n=200) -> dict:
    """The S/N arrays at about n multipoles (to save with a Fisher matrix)."""
    if not snr or not len(snr.get("snr_ells", [])):
        return {}
    k = subsample(snr["snr_ells"], n)
    return {**snr, "snr_ells": np.asarray(snr["snr_ells"])[k], "snr_amp_cum": np.asarray(snr["snr_amp_cum"])[k],
            "snr_alone_cum": np.asarray(snr["snr_alone_cum"])[k]}


KEYS = ("snr_labels", "snr_count", "snr_ells", "snr_amp_cum", "snr_alone_cum")


def from_arrays(d) -> dict | None:
    """The S/N dict from a saved file's arrays (None when it has none)."""
    if not all(k in d for k in KEYS):
        return None
    return {k: np.asarray(d[k]) for k in KEYS}
