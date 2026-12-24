"""Figures of a forecast, chosen with ``plots.make`` in the JSON.

triangle        1- and 2-sigma Fisher ellipses (68% and 95%) of ``plots.parameters``,
                one colour per case of ``plots.cases``
errors          marginalised 1-sigma errors of every case, relative to the fiducial
                (bars, log scale); a black tick marks the Gaussian-only error when
                SSC is on
correlation     correlation matrix of the parameters, one figure per case
spectra         fiducial auto-spectra and noise of every Cl probe, with the
                multipole range used (faint outside it)
derivatives     logarithmic derivatives dln C / dln theta of the auto-spectra, per probe
derivative_methods
                how much the derivatives change with the method and stencil
                (``plots.derivative_methods``: list of derivative blocks to compare;
                default polyfit order 2, finite differences on 3/5/9 points, newton 9)
information     sigma(theta) as a function of the largest multipole included
                (Gaussian Cl part + SN + priors, no SSC)
covariance      correlation matrix of the spectra of each case at ``plots.covariance_ell``
ssc             sigma with SSC / Gaussian sigma, per parameter and case
bias            Fisher bias shift/sigma per parameter and case (needs the bias stage);
                with ``plots.triangle_bias`` the triangle also shows the shifted ellipses
sn_derivatives  response of the supernova magnitudes to each parameter, and the
                magnitude error of every supernova, vs redshift

``make_all(cfg, results, theory, bias)`` writes the requested figures to
``outputs/<run>/plots/`` and returns their paths. Every function also works on
its own (``fig = triangle(cfg, results)``), which is how the tutorial uses them.

Optional ``plots`` keys: ``parameters`` (default: the model parameters, up to
8), ``cases`` (default: all), ``format`` ("pdf", "png"), ``dpi``,
``labels`` ({"Omegam": "$\\Omega_m$"}), ``colors`` ({"3x2pt": "k"}).
"""
from __future__ import annotations

import re

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from . import cuts
from . import derivatives as dv
from . import fisher as fs
from . import noise as nz

STYLE = {"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.grid": False,
         "savefig.bbox": "tight"}

LABELS = {"Omegam": r"$\Omega_{\rm m}$", "Omegab": r"$\Omega_{\rm b}$", "Omegac": r"$\Omega_{\rm c}$",
          "sigma8": r"$\sigma_8$", "ns": r"$n_{\rm s}$", "H0": r"$H_0$", "h": r"$h$",
          "mnu": r"$\sum m_\nu$", "w0": r"$w_0$", "wa": r"$w_a$", "tau": r"$\tau$",
          "As": r"$A_{\rm s}$", "logAs": r"$\ln(10^{10}A_{\rm s})$", "Omegak": r"$\Omega_k$",
          "AIA": r"$A_{\rm IA}$", "epsIA": r"$\eta_{\rm IA}$", "betaIA": r"$\beta_{\rm IA}$",
          "M": r"$M$"}

# 2-parameter Delta chi^2 of the 68% and 95% regions
DCHI2 = {1: 2.2789, 2: 5.9915}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def label(cfg, p: str) -> str:
    user = (cfg.plots.get("labels") or {}).get(p)
    if user:
        return user
    if p in LABELS:
        return LABELS[p]
    m = re.fullmatch(r"shear_bias_(\d+)", p)
    if m:
        return rf"$m^{{\gamma}}_{{{m.group(1)}}}$"
    m = re.fullmatch(r"([A-Za-z]+?)(\d+)", p)
    if m:
        return rf"${m.group(1)}_{{{m.group(2)}}}$"
    return p


def _cases(cfg, results, cases=None):
    names = cases or cfg.plots.get("cases") or list(results)
    unknown = [c for c in names if c not in results]
    if unknown:
        raise KeyError(f"plots.cases: unknown cases {unknown}; the forecast has {list(results)}")
    return names


def _parameters(cfg, parameters=None):
    return list(parameters or cfg.plots.get("parameters") or list(cfg.parameters)[:8])


def _colors(cfg, names):
    user = cfg.plots.get("colors") or {}
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    return {c: user.get(c, cycle[i % len(cycle)]) for i, c in enumerate(names)}


def final_covariance(cfg, r, which="final"):
    """(parameter covariance, its parameter names) of one case.

    which: 'final' (SSC + priors, the default), 'with_ssc' (no priors) or 'gauss'.
    Parameters along an exact degeneracy have NaN rows and columns.
    """
    F = {"final": r["Fish_tot"] + r["Fish_prior"], "with_ssc": r["Fish_tot"],
         "gauss": r["Fish_Gauss"]}[which]
    live = r["live"]
    idx = [r["params"].index(p) for p in live]
    return fs.parameter_covariance(F[np.ix_(idx, idx)], cfg.fisher), live


def _ellipse(ax, mean, cov2, dchi2, **kw):
    w, v = np.linalg.eigh(cov2)
    w = np.clip(w, 0.0, None)
    angle = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    ax.add_patch(Ellipse(mean, 2 * np.sqrt(dchi2 * w[1]), 2 * np.sqrt(dchi2 * w[0]),
                         angle=angle, **kw))


def _auto(keys, field):
    return list(keys).index(f"{field}x{field}")


def _ell_factor(field, lensing):
    """y-axis factor: ell(ell+1)/2pi, and one more ell(ell+1) for the lensing potential."""
    def f(ell):
        base = ell * (ell + 1.0) / (2.0 * np.pi)
        return base * ell * (ell + 1.0) if (field == "P" and lensing == "potential") else base
    return f


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def triangle(cfg, results, parameters=None, cases=None, bias=None):
    """Ellipses of every case; with ``bias`` results also the ellipses centred on
    the biased parameters (dashed)."""
    params = _parameters(cfg, parameters)
    names = _cases(cfg, results, cases)
    colors = _colors(cfg, names)
    fid = cfg.fiducials
    n = len(params)
    covs = {c: final_covariance(cfg, results[c]) for c in names}

    # axis ranges: +-3.3 sigma of the widest case (and room for the biased ellipses)
    width = {}
    for p in params:
        s, w = [], []
        for c, (C, live) in covs.items():
            if p in live and np.isfinite(C[live.index(p), live.index(p)]):
                sig = np.sqrt(C[live.index(p), live.index(p)])
                s.append(sig)
                shift = (bias or {}).get(c, {}).get("delta_theta", {}).get(p)
                if shift is not None and np.isfinite(shift):
                    w.append(abs(shift) + 2.6 * sig)
        width[p] = max([3.3 * max(s)] + w) if s else None

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(n, n, figsize=(1.75 * n + 0.8, 1.75 * n + 0.8), squeeze=False)
        for i, pi in enumerate(params):
            for j, pj in enumerate(params):
                ax = axes[i, j]
                if j > i or width[pi] is None or width[pj] is None:
                    ax.axis("off")
                    continue
                for c in names:
                    C, live = covs[c]
                    if pi not in live or pj not in live:
                        continue
                    a, b = live.index(pi), live.index(pj)
                    if i == j:
                        s = np.sqrt(C[a, a])
                        if np.isfinite(s):
                            x = fid[pi] + np.linspace(-1, 1, 300) * width[pi]
                            ax.plot(x, np.exp(-0.5 * ((x - fid[pi]) / s) ** 2), color=colors[c], lw=1.3)
                            shift = (bias or {}).get(c, {}).get("delta_theta", {}).get(pi)
                            if shift is not None and np.isfinite(shift):
                                ax.plot(x, np.exp(-0.5 * ((x - fid[pi] - shift) / s) ** 2),
                                        color=colors[c], lw=1.0, ls="--")
                    else:
                        sub = C[np.ix_([b, a], [b, a])]
                        if np.all(np.isfinite(sub)):
                            for level, alpha in ((2, 0.18), (1, 0.45)):
                                _ellipse(ax, (fid[pj], fid[pi]), sub, DCHI2[level],
                                         facecolor=colors[c], alpha=alpha, lw=0)
                                _ellipse(ax, (fid[pj], fid[pi]), sub, DCHI2[level],
                                         facecolor="none", edgecolor=colors[c], lw=0.9)
                            shift = (bias or {}).get(c, {}).get("delta_theta", {})
                            if pi in shift and pj in shift and np.isfinite(shift[pi]) and np.isfinite(shift[pj]):
                                centre = (fid[pj] + shift[pj], fid[pi] + shift[pi])
                                for level in (1, 2):
                                    _ellipse(ax, centre, sub, DCHI2[level], facecolor="none",
                                             edgecolor=colors[c], lw=0.9, ls="--")
                                ax.plot(*centre, "x", color=colors[c], ms=4)
                ax.set_xlim(fid[pj] - width[pj], fid[pj] + width[pj])
                if i == j:
                    ax.set_ylim(0, 1.08)
                    ax.set_yticks([])
                else:
                    ax.set_ylim(fid[pi] - width[pi], fid[pi] + width[pi])
                if i == n - 1:
                    ax.set_xlabel(label(cfg, pj))
                    ax.tick_params(axis="x", labelrotation=45)
                else:
                    ax.set_xticklabels([])
                if j == 0 and i > 0:
                    ax.set_ylabel(label(cfg, pi))
                elif i != j:
                    ax.set_yticklabels([])
                ax.locator_params(nbins=3)
        handles = [plt.Line2D([], [], color=colors[c], lw=3) for c in names]
        labels = list(names)
        if bias:
            handles.append(plt.Line2D([], [], color="k", lw=1, ls="--"))
            labels.append("shifted by the Fisher bias")
        fig.legend(handles, labels, loc="upper right", frameon=False,
                   bbox_to_anchor=(0.98, 0.98), title="68% and 95% regions")
        fig.subplots_adjust(hspace=0.06, wspace=0.06)
    return fig


def errors(cfg, results, parameters=None, cases=None):
    params = _parameters(cfg, parameters)
    names = _cases(cfg, results, cases)
    colors = _colors(cfg, names)
    fid = cfg.fiducials
    with_ssc = any(np.any(results[c]["dFish_SSC"]) for c in names)
    width = 0.8 / len(names)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(max(5.0, 0.9 * len(params) * max(1, len(names) / 3)), 3.4))
        for k, c in enumerate(names):
            r = results[c]
            x = np.arange(len(params)) + (k - (len(names) - 1) / 2) * width
            scale = np.array([abs(fid[p]) if fid[p] else 1.0 for p in params])
            final = np.array([r["sigma_final"].get(p, np.nan) for p in params]) / scale
            ax.bar(x, final, width, color=colors[c], label=c)
            if with_ssc:
                gauss = np.array([r["sigma_gauss"].get(p, np.nan) for p in params]) / scale
                ax.scatter(x, gauss, marker="_", color="k", s=60, zorder=3,
                           label="Gaussian only" if k == 0 else None)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(params)))
        ax.set_xticklabels([label(cfg, p) + ("" if fid[p] else " (abs.)") for p in params])
        ax.set_ylabel(r"$\sigma(\theta)\,/\,|\theta_{\rm fid}|$")
        ax.legend(ncol=min(len(names) + with_ssc, 4), frameon=False, loc="upper left",
                  bbox_to_anchor=(0, 1.2))
        ax.grid(axis="y", which="major", alpha=0.3)
    return fig


def correlation(cfg, results, case):
    C, live = final_covariance(cfg, results[case])
    d = np.sqrt(np.diag(C))
    R = C / np.outer(d, d)
    n = len(live)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(0.32 * n + 2.2, 0.32 * n + 1.6))
        im = ax.imshow(np.ma.masked_invalid(R), cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels([label(cfg, p) for p in live], rotation=90)
        ax.set_yticklabels([label(cfg, p) for p in live])
        if n <= 16:
            for i in range(n):
                for j in range(n):
                    if np.isfinite(R[i, j]):
                        ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                                color="w" if abs(R[i, j]) > 0.6 else "k")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="correlation")
        ax.set_title(case)
    return fig


def spectra(cfg, theory):
    """{name: figure}: one for the CMB fields (all CMB probes' noise), one per LSS probe."""
    cls, ell = theory["cls"], np.asarray(theory["cls"]["ls"], float)
    n_ell, lmax_grid = len(ell), len(ell) - 1
    lensing = cfg.theory["cl_grid"]["lensing"]
    figs = {}
    with plt.rc_context(STYLE):
        cmb = [p for p in cfg.cl_probes if p.kind == "cmb"]
        cmb_fields = [f for f in ("T", "E", "P") if any(f in p.fields for p in cmb)]
        if cmb_fields:
            fig, axes = plt.subplots(1, len(cmb_fields), figsize=(3.3 * len(cmb_fields), 3.0), squeeze=False)
            for ax, f in zip(axes[0], cmb_fields):
                fac = _ell_factor(f, lensing)
                ax.loglog(ell[2:], fac(ell[2:]) * cls[f"{f}x{f}"][2:], "k", lw=1.2, label="signal")
                for k, p in enumerate(q for q in cmb if f in q.fields):
                    N = nz.probe_noise(cfg, p, n_ell)[f]
                    lo, hi = cuts.probe_ranges(p, lmax_grid)[f]
                    ls = ell[lo:hi + 1]
                    ax.loglog(ls, fac(ls) * N[lo:hi + 1], "--", color=f"C{k}", label=f"noise {p.name}")
                ax.set_xlabel(r"$\ell$")
                ax.set_title({"T": "TT", "E": "EE", "P": r"$\phi\phi$"}[f])
                ax.legend(frameon=False, fontsize=6.5)
            axes[0][0].set_ylabel(r"$\ell(\ell+1)C_\ell/2\pi$  ($\times\ell(\ell+1)$ for $\phi\phi$)")
            fig.tight_layout()
            figs["cmb"] = fig
        for p in cfg.cl_probes:
            if p.kind == "cmb":
                continue
            fig, ax = plt.subplots(figsize=(5.0, 3.4))
            N = nz.probe_noise(cfg, p, n_ell)
            ranges = cuts.probe_ranges(p, lmax_grid)
            colors = plt.cm.viridis(np.linspace(0, 0.95, len(p.fields)))
            fac = _ell_factor("W", lensing)
            for col, f in zip(colors, p.fields):
                lo, hi = ranges[f]
                y = fac(ell) * cls[f"{f}x{f}"]
                ax.loglog(ell[2:], y[2:], color=col, lw=0.6, alpha=0.3)
                ax.loglog(ell[lo:hi + 1], y[lo:hi + 1], color=col, lw=1.3, label=f)
                ax.loglog(ell[lo:hi + 1], (fac(ell) * N[f])[lo:hi + 1], ":", color=col, lw=1.0)
            ax.set_xlabel(r"$\ell$")
            ax.set_ylabel(r"$\ell(\ell+1)C_\ell/2\pi$")
            ax.set_title(f"{p.name}: auto-spectra (solid: range used), noise (dotted)")
            ax.legend(ncol=2 if len(p.fields) > 7 else 1, fontsize=6, frameon=False)
            fig.tight_layout()
            figs[p.name] = fig
    return figs


def derivatives(cfg, theory, parameters=None):
    """{probe: figure} of theta dC/dtheta / C of the auto-spectra, one panel per parameter."""
    cls, keys, cube = theory["cls"], theory["keys"], theory["cube"]
    ell = np.asarray(cls["ls"], float)
    lmax_grid = len(ell) - 1
    allp = cfg.all_parameters
    params = _parameters(cfg, parameters)
    fid = cfg.fiducials
    figs = {}
    groups = {}
    for p in cfg.cl_probes:
        groups.setdefault("cmb" if p.kind == "cmb" else p.name, []).append(p)
    with plt.rc_context(STYLE):
        for gname, probes in groups.items():
            fields, ranges = [], {}
            for p in probes:
                for f, rg in cuts.probe_ranges(p, lmax_grid).items():
                    if f not in ranges:
                        fields.append(f)
                    lo, hi = ranges.get(f, (rg[0], rg[1]))
                    ranges[f] = (min(lo, rg[0]), max(hi, rg[1]))
            shown = [q for q in params
                     if any(np.any(cube[:, _auto(keys, f), allp.index(q)]) for f in fields)]
            if not shown:
                continue
            ncol = min(3, len(shown))
            nrow = int(np.ceil(len(shown) / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.4 * nrow), squeeze=False, sharex=True)
            colors = plt.cm.viridis(np.linspace(0, 0.95, len(fields))) if gname != "cmb" \
                else [f"C{k}" for k in range(len(fields))]
            for ax, q in zip(axes.flat, shown):
                scale = fid[q] if fid[q] else 1.0
                for col, f in zip(colors, fields):
                    lo, hi = ranges[f]
                    c = cls[f"{f}x{f}"][lo:hi + 1]
                    d = cube[lo:hi + 1, _auto(keys, f), allp.index(q)]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ax.plot(ell[lo:hi + 1], scale * d / c, color=col, lw=1.0, label=f)
                ax.set_xscale("log")
                ax.axhline(0, color="0.6", lw=0.5)
                ax.set_title(r"$\partial\ln C_\ell/\partial\ln$" + label(cfg, q) if fid[q]
                             else r"$\partial\ln C_\ell/\partial$" + label(cfg, q), fontsize=8)
            for ax in axes.flat[len(shown):]:
                ax.axis("off")
            for ax in axes[-1]:
                ax.set_xlabel(r"$\ell$")
            axes.flat[0].legend(fontsize=5.5, ncol=2, frameon=False)
            fig.suptitle(f"{gname}: logarithmic derivatives of the auto-spectra", fontsize=9)
            fig.tight_layout()
            figs[gname] = fig
    return figs


def information(cfg, results, parameters=None, cases=None):
    """sigma(theta) vs the largest multipole: needs results[case]['information']."""
    params = _parameters(cfg, parameters)
    names = [c for c in _cases(cfg, results, cases) if results[c]["information"] is not None]
    if not names:
        raise ValueError("no per-ell information: run with 'information' in plots.make")
    colors = _colors(cfg, names)
    ncol = min(3, len(params))
    nrow = int(np.ceil(len(params) / ncol))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.4 * nrow), squeeze=False, sharex=True)
        for c in names:
            r = results[c]
            ells, cumulative = r["information"]
            live = [p for p in r["live"] if p in r["params"]]
            idx = [r["params"].index(p) for p in live]
            constant = (r["Fish_sn"] + r["Fish_prior"])[np.ix_(idx, idx)]
            sig = np.full((len(ells), len(params)), np.nan)
            for k in range(len(ells)):
                F = cumulative[k][np.ix_(idx, idx)] + constant
                d = np.diag(F)
                if np.any(d <= 0):
                    continue
                N = F / np.sqrt(np.outer(d, d))
                w = np.linalg.eigvalsh(N)
                if w.min() <= 1e-10 * w.max():
                    continue
                var = np.diag(np.linalg.inv(N)) / d
                for j, p in enumerate(params):
                    if p in live:
                        sig[k, j] = np.sqrt(var[live.index(p)])
            for ax, j in zip(axes.flat, range(len(params))):
                ax.plot(ells, sig[:, j], color=colors[c], lw=1.2, label=c)
        for ax, p in zip(axes.flat, params):
            ax.set_yscale("log")
            ax.set_xscale("log")
            ax.set_title(r"$\sigma($" + label(cfg, p) + r"$)$", fontsize=8)
        for ax in axes.flat[len(params):]:
            ax.axis("off")
        for ax in axes[-1]:
            ax.set_xlabel(r"largest $\ell$ included")
        axes.flat[0].legend(fontsize=6.5, frameon=False)
        fig.suptitle("Gaussian Cl information (+ SN + priors) as a function of $\\ell_{\\rm max}$", fontsize=9)
        fig.tight_layout()
    return fig


def ssc(cfg, results, parameters=None, cases=None):
    params = _parameters(cfg, parameters)
    names = [c for c in _cases(cfg, results, cases) if np.any(results[c]["dFish_SSC"])]
    if not names:
        raise ValueError("no case has an SSC correction (ssc.enabled is false?)")
    colors = _colors(cfg, names)
    width = 0.8 / len(names)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(max(5.0, 0.9 * len(params)), 3.2))
        for k, c in enumerate(names):
            r = results[c]
            ratio = [r["sigma_tot"].get(p, np.nan) / r["sigma_gauss"].get(p, np.nan) for p in params]
            ax.bar(np.arange(len(params)) + (k - (len(names) - 1) / 2) * width, ratio, width,
                   color=colors[c], label=c)
        ax.axhline(1, color="k", lw=0.6)
        ax.set_xticks(np.arange(len(params)))
        ax.set_xticklabels([label(cfg, p) for p in params])
        ax.set_ylabel(r"$\sigma_{\rm G+SSC}\,/\,\sigma_{\rm G}$")
        ax.set_ylim(bottom=0.95)
        ax.legend(frameon=False, fontsize=7, ncol=min(len(names), 4))
    return fig


def sn_derivatives(cfg, results):
    """{probe: figure}: theta dm/dtheta vs z, and the magnitude error of each SN."""
    reports = {}
    for r in results.values():
        reports.update(r["sn"])
    figs = {}
    fid = cfg.fiducials
    params = cfg.all_parameters
    with plt.rc_context(STYLE):
        for name, rep in reports.items():
            z, D = rep["z"], rep["D"]
            offset = cfg.probes[name].spec["magnitude_offset"]["name"]
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.0))
            order = np.argsort(z)
            for i, p in enumerate(params):
                if p == offset or not np.any(D[i]):
                    continue
                scale = fid[p] if fid[p] else 1.0
                a1.plot(z[order], scale * D[i][order], lw=1.3, label=label(cfg, p))
            a1.axhline(0, color="0.6", lw=0.5)
            a1.set_xlabel("$z$")
            a1.set_ylabel(r"$\theta\,\partial m/\partial\theta$  [mag]")
            a1.set_title(f"{name}: response of m(z) (dm/dM = 1)", fontsize=8)
            a1.legend(frameon=False, fontsize=7)
            a2.scatter(z, rep["sigma_observed"], s=3, color="0.5", label=f"observed ({rep['n_observed']} SNe)")
            if rep["rescale"]:
                a2.scatter(z, rep["sigma_forecast"], s=3, color="C3",
                           label=f"rescaled to {rep['n_forecast']} SNe ({rep['rescale']['mode']})")
            a2.set_yscale("log")
            a2.set_xlabel("$z$")
            a2.set_ylabel(r"$\sqrt{C_{ii}}$  [mag]")
            a2.set_title("magnitude error of each supernova", fontsize=8)
            a2.legend(frameon=True, framealpha=0.9, fontsize=7, markerscale=3, loc="lower right")
            fig.tight_layout()
            figs[name] = fig
    return figs


def bias_plot(cfg, bias, parameters=None, cases=None):
    """Horizontal bars of shift/sigma per parameter, one colour per case."""
    names = cases or list(bias)
    params = [p for p in _parameters(cfg, parameters) if any(p in bias[c]["ratio"] for c in names)]
    colors = _colors(cfg, names)
    height = 0.8 / len(names)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5.5, 0.45 * len(params) * max(1, len(names) / 2) + 1.2))
        for k, c in enumerate(names):
            y = np.arange(len(params)) + (k - (len(names) - 1) / 2) * height
            vals = [bias[c]["ratio"].get(p, np.nan) for p in params]
            ax.barh(y, vals, height, color=colors[c],
                    label=f"{c}  (chi2 {bias[c]['chi2_tot']:.3g}, {100 * bias[c]['f_expl']:.0f}% explained)")
        ax.axvspan(-1, 1, color="0.9", zorder=0)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(np.arange(len(params)))
        ax.set_yticklabels([label(cfg, p) for p in params])
        ax.invert_yaxis()
        ax.set_xlabel(r"$\Delta\theta\,/\,\sigma$")
        ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12 - 0.4 / len(params)))
    return fig


def covariance_plot(cfg, forecast_covariance, case, ell):
    """Correlation matrix of the spectra of one case at one multipole."""
    names, cov = forecast_covariance[ell]
    d = np.sqrt(np.diag(cov))
    R = cov / np.outer(d, d)
    n = len(names)
    with plt.rc_context(STYLE):
        size = min(9.0, 2.5 + 0.12 * n)
        fig, ax = plt.subplots(figsize=(size + 1.0, size))
        im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
        if n <= 45:
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(names, rotation=90, fontsize=5)
            ax.set_yticklabels(names, fontsize=5)
        else:
            ax.set_xlabel(f"{n} spectra (order of the case)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="correlation")
        ax.set_title(f"{case}: correlation of the spectra at $\\ell$ = {ell}")
    return fig


DEFAULT_ALTERNATIVES = [
    {"method": "polyfit", "polyfit_order": 2, "stencil": "all"},
    {"method": "polyfit", "polyfit_order": 3, "stencil": "all"},
    {"method": "finite_difference", "stencil": 3},
    {"method": "finite_difference", "stencil": 5},
    {"method": "finite_difference", "stencil": 9},
    {"method": "newton", "stencil": 9},
]


def derivative_methods(cfg, theory, parameters=None, alternatives=None):
    """Relative difference of each derivative method from the one of the JSON,
    median over the auto-spectra of each Cl probe, per parameter."""
    params = [p for p in _parameters(cfg, parameters) if p in cfg.parameters]
    alternatives = alternatives or cfg.plots.get("derivative_methods") or DEFAULT_ALTERNATIVES
    reference = {k: cfg.derivatives[k] for k in ("method", "polyfit_order", "stencil") if k in cfg.derivatives}
    if reference["method"] == "precomputed":
        raise ValueError("derivative_methods compares grid derivatives; the JSON uses precomputed ones")
    ref_label = dv.method_label(reference)
    ell = np.asarray(theory["cls"]["ls"], float)
    lmax_grid = len(ell) - 1
    ncol = min(3, len(params))
    nrow = int(np.ceil(len(params) / ncol))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.5 * nrow), squeeze=False, sharex=True)
        for ax, q in zip(axes.flat, params):
            for p in cfg.cl_probes:
                ranges = cuts.probe_ranges(p, lmax_grid)
                got = dv.compare_methods(cfg, q, p.fields, [reference] + list(alternatives))
                if not got:
                    continue
                ref = got[ref_label]
                lo = min(r[0] for r in ranges.values())
                hi = max(r[1] for r in ranges.values())
                for k, (lab, d) in enumerate(got.items()):
                    if lab == ref_label:
                        continue
                    # |d - d_ref| in units of the largest |d_ref| of each spectrum:
                    # robust where a derivative crosses zero
                    scale = np.max(np.abs(ref[lo:hi + 1]), axis=0)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rel = np.abs(d[lo:hi + 1] - ref[lo:hi + 1]) / scale
                    med = np.nanmedian(np.where(np.isfinite(rel), rel, np.nan), axis=1)
                    ax.plot(ell[lo:hi + 1], med, color=f"C{k}", lw=1.0,
                            ls=["-", "--", ":", "-."][cfg.cl_probes.index(p) % 4],
                            label=lab if cfg.cl_probes.index(p) == 0 else None)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(label(cfg, q), fontsize=8)
        for ax in axes.flat[len(params):]:
            ax.axis("off")
        for ax in axes[-1]:
            ax.set_xlabel(r"$\ell$")
        axes.flat[0].set_ylabel(r"median $|d - d_{\rm ref}|\,/\,\max_\ell|d_{\rm ref}|$")
        handles, labs = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labs, loc="lower center", ncol=3, frameon=False, fontsize=7,
                   bbox_to_anchor=(0.5, -0.02 - 0.03 * nrow))
        fig.suptitle(f"derivatives vs the JSON's ({ref_label}); line style = probe "
                     f"({', '.join(p.name for p in cfg.cl_probes)})", fontsize=8)
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
def make_all(cfg, results, theory, bias=None, progress=True):
    """Draw every figure of ``plots.make``; returns the list of files written."""
    out = cfg.output_dir / "plots"
    out.mkdir(parents=True, exist_ok=True)
    fmt = cfg.plots.get("format", "pdf")
    dpi = cfg.plots.get("dpi", 200)
    written = []

    def save(fig, stem):
        path = out / f"{stem}.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    has_cl = bool(cfg.cl_probes) and "cube" in theory
    for kind in cfg.plots["make"]:
        try:
            if kind == "triangle":
                save(triangle(cfg, results, bias=bias if cfg.plots.get("triangle_bias") else None), "triangle")
            elif kind == "errors":
                save(errors(cfg, results), "errors")
            elif kind == "correlation":
                for c in _cases(cfg, results):
                    save(correlation(cfg, results, c), f"correlation_{c}")
            elif kind == "spectra" and has_cl:
                for name, fig in spectra(cfg, theory).items():
                    save(fig, f"spectra_{name}")
            elif kind == "derivatives" and has_cl:
                for name, fig in derivatives(cfg, theory).items():
                    save(fig, f"derivatives_{name}")
            elif kind == "information" and has_cl:
                save(information(cfg, results), "information")
            elif kind == "derivative_methods" and has_cl:
                save(derivative_methods(cfg, theory), "derivative_methods")
            elif kind == "covariance" and has_cl:
                from .covariance import case_covariances
                ell = int(cfg.plots.get("covariance_ell", 100))
                for c in _cases(cfg, results):
                    case = cfg.case(c)
                    if not any(cfg.probes[p].is_cl for p in case.probes):
                        continue
                    got = {e: (n, m) for e, n, m in case_covariances(cfg, case, theory["cls"], theory["fields"],
                                                                     theory["keys"], [ell])}
                    if got:
                        save(covariance_plot(cfg, got, c, ell), f"covariance_{c}_ell{ell}")
            elif kind == "bias" and bias:
                save(bias_plot(cfg, bias), "bias")
            elif kind == "ssc":
                save(ssc(cfg, results), "ssc")
            elif kind == "sn_derivatives" and cfg.sn_probes:
                for name, fig in sn_derivatives(cfg, results).items():
                    save(fig, f"sn_{name}")
            elif progress:
                print(f"  plot '{kind}' skipped: nothing to show for this forecast")
        except ValueError as e:
            if progress:
                print(f"  plot '{kind}' skipped: {e}")
    if progress:
        print(f"{len(written)} figures -> {out}")
    return written
