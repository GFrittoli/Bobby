"""One grid point (or one sigma8 / capability probe), in its own process.

Self-contained on purpose: it imports only numpy and the Boltzmann code's Python
wrapper, so it runs under whatever Python that build was compiled for
(``code.python`` in the spec). The runner writes a job file and calls

    python worker.py job.json

job["mode"]:
  probe   what the code accepts (CAMB: IA keys; CLASS: dialect keys), printed as JSON
  sigma8  linear sigma8 of job["state"] (cheap run), printed as JSON
  point   the spectra (and supernova d_L) of job["state"]: with job["hold_sigma8"] = s8_ref,
          A_s is first rescaled so that sigma8 = s8_ref. Writes job["out"]["unlensed"],
          ["lensed"] (D_l, Bobby keys) and ["info"] (sigma8, A_s, seconds), and ["dl"].

Output convention (what bobby/grids.py reads): D_l = l(l+1) C_l / 2pi for every
spectrum, keys 'TxT', 'TxE', 'PxP', 'TxW1', 'W1xW14', ..., CMB lensing in CAMB's
convention (times [l(l+1)]^(p/2) for p legs of P), counts windows W1..W_Nc first, then
lensing W_{Nc+1}..; 'ls' = 2..lmax. Lensed file: TxT, ExE, BxB, TxE.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np


# ======================================================================== helpers
def _save(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + f".tmp{os.getpid()}.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _model_kwargs(state):
    """Code settings with the model parameters written in (key, or element 'index' of a list key)."""
    out = dict(state.get("settings", {}))
    for name, p in state.get("model", {}).items():
        key = p.get("key", name)
        if "index" in p:
            vals = [float(x) for x in str(out[key]).replace(",", " ").split()] if isinstance(out.get(key), str) \
                else list(out[key])
            vals[int(p["index"])] = p["value"]
            out[key] = ", ".join(repr(float(v)) for v in vals) if isinstance(out.get(key), str) else vals
        else:
            out[key] = p["value"]
    return out


# ======================================================================== CAMB / EFTCAMB
class Camb:
    def __init__(self, job):
        self.job = job
        if job.get("path"):
            sys.path.insert(0, os.path.realpath(job["path"]))
        import camb
        from camb.sources import SplinedSourceWindow
        self.camb, self.Window = camb, SplinedSourceWindow
        self.eft = job["code"] == "eftcamb"

    def _common(self, st, lmax):
        h = st["h"]
        kw = dict(lmax=lmax, As=st["As"], ns=st["ns"], H0=100 * h, ombh2=st["Omega_b"] * h ** 2,
                  omch2=st["Omega_cdm"] * h ** 2, mnu=st["mnu"], tau=st["tau"],
                  WantCls=True, WantTransfer=True, WantScalars=True)
        if st.get("theta_mc") is not None:               # 100 theta_MC given: CAMB solves for H0
            kw.pop("H0")
            kw.update(ombh2=st["ombh2"], omch2=st["omch2"], cosmomc_theta=st["theta_mc"] / 100.0)
        if st.get("w0", -1.0) != -1.0 or st.get("wa", 0.0) != 0.0:
            kw.update(w=st.get("w0", -1.0), wa=st.get("wa", 0.0), dark_energy_model="ppf")
        kw.update(_model_kwargs(st))
        if self.eft:
            kw.setdefault("EFTflag", 0)
        return kw

    def probe(self):
        out = {"version": self.camb.__version__, "ia": True}
        try:
            self.camb.set_params(AIA=1.0, epsIA=0.0, lmax=10)
        except Exception:                                        # noqa: BLE001
            out["ia"] = False
        return out

    def sigma8(self, st):
        pars = self.camb.set_params(**self._common(st, self.job["lmax"]), NonLinear="NonLinear_none")
        self.last_H0 = float(pars.H0)
        pars.Accuracy.AccuracyBoost = 1
        res = self.camb.get_results(pars)
        return float(res.get_sigmaR(8, z_indices=[-1], hubble_units=True, return_R_z=False)[0])

    def pk_lin(self, st, zs):
        """Linear matter power spectrum (k [h/Mpc], z, P [(Mpc/h)^3]) of the state, with the model's own growth."""
        pars = self.camb.set_params(**self._common(st, self.job["lmax"]), NonLinear="NonLinear_none")
        pars.set_matter_power(redshifts=list(np.asarray(zs)[::-1]), kmax=50.0)
        k, z, pk = self.camb.get_results(pars).get_matter_power_spectrum(minkh=1e-4, maxkh=30.0, npoints=1500)
        return np.asarray(k), np.asarray(z), np.asarray(pk)

    def _ia_growth_warmup(self, st, lmax, windows):
        """Some EFTCAMB builds compute the IA growth D(z) for the first cosmology of the process and reuse it
        (results.f90, CAMBdata_DmatterApproxofz, 'save'): a background run of ``st`` first fixes it to st's,
        as in a grid made in one process starting from the fiducial. Builds without the cache are unaffected."""
        pars = self.camb.set_params(**self._common(st, lmax))
        pars.SourceWindows = windows
        pars.SourceTerms.lensing_IA = True
        self.camb.get_background(pars)

    def point(self, st):
        job = self.job
        lmax = job["lmax"]
        # EFTCAMB's IA reads ./scaledmeanlum-E2Sa.dat (a missing file is created empty and the run dies):
        # run in the point's work folder with the table there
        os.makedirs(job["work"], exist_ok=True)
        os.chdir(job["work"])
        lum = job.get("ia_luminosity_file")
        if lum and os.path.exists(lum) and not os.path.exists("scaledmeanlum-E2Sa.dat"):
            try:
                os.symlink(os.path.abspath(lum), "scaledmeanlum-E2Sa.dat")
            except OSError:                              # no symbolic links (exFAT/NTFS drives): copy it
                import shutil
                shutil.copyfile(lum, "scaledmeanlum-E2Sa.dat")
        kw = self._common(st, lmax)
        nl = job.get("nonlinear", {"model": "mead2016"})
        if nl.get("model", "none") != "none":
            kw.update(NonLinear="NonLinear_both", halofit_version=nl["model"])
            if "logT_AGN" in st and "feedback" in nl["model"]:
                kw["HMCode_logT_AGN"] = st["logT_AGN"]
        tr = job.get("tracers")
        ia = tr is not None and job["capabilities"].get("ia") and len(tr["n_wl"])
        if ia:
            kw.update({k: st[k] for k in ("AIA", "epsIA", "betaIA") if k in st})
        pars = self.camb.set_params(**kw)
        self.last_H0 = float(pars.H0)                    # derived when theta_mc is the input
        for k, v in (job.get("precision") or {"AccuracyBoost": 1.5}).items():
            setattr(pars.Accuracy, k, v)
        windows = []
        if tr is not None:
            z = np.asarray(tr["z"])
            for i, n in enumerate(tr["n_gc"]):
                if tr["bias"]["model"] == "polynomial":
                    windows.append(self.Window(source_type="counts", bias_z=np.asarray(tr["bias"]["bz"]), z=z,
                                               W=np.asarray(n), dlog10Ndm=float(tr["s"][i])))
                else:
                    windows.append(self.Window(source_type="counts", bias=float(tr["bias"]["values"][i]), z=z,
                                               W=np.asarray(n), dlog10Ndm=float(tr["s"][i])))
            # IA growth: eftcamb_SN (2026-11-09) divides the IA term by the model's own D(z) in both branches;
            # older EFTCAMB builds multiply it by the lensing window's bias in the EFT branch (no 1/D here).
            # per-bin IA amplitude (eftcamb_SN IA_window_amplitude = 1): the lensing window's bias multiplies its IA
            ia_bins = st.get("ia_bins") or {}
            for b, n in zip(tr["wl_bins"], tr["n_wl"]):
                if st.get("ia_per_bin"):
                    windows.append(self.Window(source_type="lensing", z=z, W=np.asarray(n),
                                               bias=float(ia_bins.get(str(b), 1.0))))
                else:
                    windows.append(self.Window(source_type="lensing", z=z, W=np.asarray(n)))
        pars.SourceWindows = windows
        if ia and job.get("ia_growth_state"):
            self._ia_growth_warmup(job["ia_growth_state"], lmax, windows)
        terms = {"limber_windows": True, "limber_phi_lmin": 100, "counts_density": True, "counts_redshift": True,
                 "counts_lensing": True, "counts_velocity": True, "counts_timedelay": False, "counts_ISW": False,
                 "counts_potential": False}
        if ia:
            terms["lensing_IA"] = True
        terms.update(job.get("source_terms", {}))
        for k, v in terms.items():
            setattr(pars.SourceTerms, k, v)
        res = self.camb.get_results(pars)
        unl = res.get_cmb_unlensed_scalar_array_dict(lmax=lmax, CMB_unit=None, raw_cl=False)
        lens = res.get_lensed_scalar_cls(lmax=lmax, CMB_unit=None, raw_cl=False)
        ls = np.arange(2, lmax + 1)
        unlensed = {"ls": ls, **{k: np.asarray(v)[2:lmax + 1] for k, v in unl.items()}}
        lensed = {"ls": ls, **{k: lens[2:lmax + 1, j] for j, k in enumerate(("TxT", "ExE", "BxB", "TxE"))}}
        dl = None
        if job.get("sn_z"):
            dl = np.asarray(res.luminosity_distance(np.load(job["sn_z"])))
        return unlensed, lensed, float(res.get_sigma8_0()), dl


# ======================================================================== CLASS / hi_class (classy)
IA_KEYS = {"AIA": "A_IA", "epsIA": "eta_IA", "betaIA": "beta_IA", "CIA": "C_IA"}


class ClassCode:
    def __init__(self, job):
        self.job = job
        if job.get("path"):
            libs = sorted(glob.glob(os.path.join(job["path"], "python", "build", "lib.*")))
            for lib in libs:
                sys.path.insert(0, lib)
        import classy
        self.classy = classy

    def _base(self, st):
        p = {"h": st["h"], "Omega_b": st["Omega_b"], "Omega_cdm": st["Omega_cdm"], "A_s": st["As"],
             "n_s": st["ns"], "tau_reio": st["tau"]}
        if st["mnu"] > 0:
            p.update({"N_ur": 2.0328, "N_ncdm": 1, "m_ncdm": st["mnu"]})
        if st.get("w0", -1.0) != -1.0 or st.get("wa", 0.0) != 0.0:
            p.update({"Omega_Lambda": 0, "w0_fld": st.get("w0", -1.0), "wa_fld": st.get("wa", 0.0)})
        p.update(_model_kwargs(st))
        return p

    def _run(self, pars):
        c = self.classy.Class()
        c.set(pars)
        c.compute()
        return c

    KEYS = ("A_IA", "dNdz_selection_wl", "selection_bias_IST", "selection_bias_coeff", "Omega_smg", "cosmosis")

    def probe(self):
        """Which optional inputs the build knows, from its source/input.c (a CMB-only run does not read
        the galaxy keys, so asking classy is not enough)."""
        src = os.path.join(self.job.get("path") or "", "source", "input.c")
        text = open(src, errors="ignore").read() if os.path.exists(src) else ""
        ok = {k: k in text for k in self.KEYS}
        dialect = ("hi_class" if ok["Omega_smg"] else "euclid" if ok["A_IA"] and ok["dNdz_selection_wl"]
                   else "standard")
        if dialect == "standard" and ok["cosmosis"]:
            dialect = "cosmosis"
        return {"dialect": dialect, "ia": ok["A_IA"], "separate_wl_nofz": ok["dNdz_selection_wl"],
                "bias_polynomial": ok["selection_bias_IST"] or ok["selection_bias_coeff"],
                "keys": ok}

    def sigma8(self, st):
        p = self._base(st)
        p.update({"output": "mPk", "P_k_max_1/Mpc": 10.0})
        c = self._run(p)
        s8 = float(c.sigma8())
        self._check_h0(c, st)
        c.struct_cleanup()
        c.empty()
        return s8

    def pk_lin(self, st, zs):
        p = self._base(st)
        p.update({"output": "mPk", "P_k_max_h/Mpc": 30.0, "z_max_pk": float(max(zs))})
        c = self._run(p)
        h = c.h()
        k = np.logspace(-4, np.log10(30.0), 1500)
        pk = np.array([[c.pk_lin(kk * h, float(z)) * h ** 3 for kk in k] for z in zs])
        c.struct_cleanup()
        c.empty()
        return k, np.asarray(zs, float), pk

    @staticmethod
    def _check_h0(c, st):
        try:
            h0 = c.Hubble(0) * 299792.458
        except Exception:                                        # noqa: BLE001
            return
        if abs(h0 / (100 * st["h"]) - 1) > 1e-4:
            raise RuntimeError(f"H(z=0) = {h0:.4f} but H0 = {100 * st['h']:.4f}: background not closed "
                               "(hi_class: give A_s, not sigma8, and check the tuning parameter)")

    def _galaxy_pars(self, tr, st, cap, work):
        n_gc, n_wl = np.asarray(tr["n_gc"]), np.asarray(tr["n_wl"])
        z = np.asarray(tr["z"])
        nbin = len(n_gc)
        same = len(n_wl) == nbin and np.allclose(n_wl, n_gc)
        if not same and not cap.get("separate_wl_nofz"):
            raise RuntimeError("this CLASS build has one n(z) list for counts and lensing: use the same bins for "
                               "both, or a build with dNdz_selection_wl (the Euclid-modified CLASS)")
        names = []
        for i, n in enumerate(n_gc):
            f = f"n{i}.txt"
            np.savetxt(os.path.join(work, f), np.column_stack([z, n]))
            names.append(f)
        width = [0.1] * nbin
        p = {"selection": "cosmosis", "dNdz_selection": ",".join(names), "non_diagonal": max(nbin - 1, 0),
             "selection_mean": ", ".join(map(repr, map(float, tr["z_mean"]))),
             "selection_width": ", ".join(map(repr, width)),
             "selection_magnification_bias": ", ".join(map(repr, map(float, tr["s"])))}
        if not cap["keys"].get("cosmosis"):
            raise RuntimeError("this CLASS build has no tabulated per-bin n(z) (selection = cosmosis): use the "
                               "Euclid-modified CLASS or hi_class build, or CAMB")
        b = tr["bias"]
        if b["model"] == "polynomial" and cap["dialect"] == "euclid":
            if len(b["coeff"]) > nbin:                   # the build reads the coefficients from the bias list
                raise RuntimeError(f"the Euclid CLASS build takes the b(z) coefficients in the per-bin bias list: "
                                   f"{len(b['coeff'])} coefficients need at least as many bins (here {nbin})")
            coeff = list(b["coeff"]) + [0.0] * max(0, nbin - len(b["coeff"]))
            p.update({"selection_bias_IST": 2, "selection_bias": ", ".join(map(repr, map(float, coeff)))})
        elif b["model"] == "polynomial":
            p["selection_bias_coeff"] = ", ".join(map(repr, map(float, b["coeff"])))
        else:
            p["selection_bias"] = ", ".join(map(repr, map(float, b["values"])))
        if cap.get("separate_wl_nofz"):
            wl = []
            for i, n in enumerate(n_wl):
                f = f"w{i}.txt"
                np.savetxt(os.path.join(work, f), np.column_stack([z, n]))
                wl.append(f)
            p.update({"dNdz_selection_wl": ",".join(wl), "selection_mean_wl": p["selection_mean"],
                      "selection_width_wl": p["selection_width"], "selection_bias_wl": p.get("selection_bias", "1")})
        if cap.get("ia") and len(n_wl):
            p.update({IA_KEYS[k]: st[k] for k in IA_KEYS if k in st})
            p.setdefault("IA_model", "enla")
            lum = self.job.get("ia_luminosity_file") or os.path.join(self.job.get("path") or "",
                                                                     "scaledmeanlum-E2Sa.dat")
            lum = os.path.realpath(lum)
            if os.path.exists(lum):                      # the Euclid build needs it even with beta_IA = 0
                p["Lz_file"] = os.path.abspath(lum)
        return p

    def point(self, st):
        job = self.job
        cap = job["capabilities"]
        lmax = job["lmax"]
        tr = job.get("tracers")
        p = self._base(st)
        out = ["tCl", "pCl", "lCl"]
        work = job["work"]
        os.makedirs(work, exist_ok=True)
        os.chdir(work)                                           # short relative n(z) paths
        terms = job.get("source_terms", {})
        if tr is not None:
            out += ["nCl", "sCl"] + (["iCl"] if cap.get("ia") and len(tr["n_wl"]) else [])
            p.update(self._galaxy_pars(tr, st, cap, work))
            contrib = ["density"] + [k for k, on in (("rsd", terms.get("counts_redshift", True)),
                                                    ("lensing", terms.get("counts_lensing", True)),
                                                    ("gr", terms.get("counts_gr", False))) if on]
            p["number count contributions"] = ", ".join(contrib)
            p["l_max_lss"] = lmax
        p.update({"output": ",".join(out), "lensing": "yes", "l_max_scalars": lmax})
        nl = job.get("nonlinear", {"model": "hmcode"})
        if nl.get("model", "none") != "none":
            p["non linear"] = {"mead2016": "hmcode", "mead2020": "hmcode", "mead2020_feedback": "hmcode",
                               "takahashi": "halofit"}.get(nl["model"], nl["model"])
        p.update(job.get("precision", {}))
        c = self._run(p)
        self._check_h0(c, st)
        unlensed, lensed = self._observables(c, lmax, tr, cap)
        dl = None
        if job.get("sn_z"):
            dl = np.array([c.luminosity_distance(zz) for zz in np.load(job["sn_z"])])
        s8 = float(c.sigma8())
        c.struct_cleanup()
        c.empty()
        return unlensed, lensed, s8, dl

    @staticmethod
    def _observables(c, lmax, tr, cap):
        """Bobby fields from classy: T, E, P, counts W1..W_Nc, shear W_{Nc+1}.. (with IA)."""
        raw = c.raw_cl(lmax)
        lens = c.lensed_cl(lmax)
        ell = np.arange(lmax + 1, dtype=float)
        f1 = 0.25 * (ell - 1) * ell * (ell + 1) * (ell + 2)
        f2 = np.sqrt(np.clip(f1, 0, None))
        spec = {("T", "T"): raw["tt"], ("E", "E"): raw["ee"], ("T", "E"): raw["te"], ("P", "P"): raw["pp"],
                ("T", "P"): raw["tp"], ("E", "P"): raw["ep"]}
        fields = ["T", "E", "P"]
        if tr is not None:
            d = c.density_cl(lmax)
            ngc, nwl = len(tr["n_gc"]), len(tr["n_wl"])
            gc = [f"W{i + 1}" for i in range(ngc)]
            wl = [f"W{ngc + i + 1}" for i in range(nwl)]
            fields += gc + wl
            ia = cap.get("ia") and nwl and "ii" in d

            def pair(lst, i, j, n):                              # list over i <= j
                if i > j:
                    i, j = j, i
                return lst[i * n - i * (i - 1) // 2 + (j - i)]

            def full(lst, i, j, n):                              # list over all (i, j)
                return lst[i * n + j]
            psi = {}                                             # C^{X psi_b} and IA parts, X in T,E,P,d_a
            for a in range(ngc):
                for b in range(a, ngc):
                    spec[(gc[a], gc[b])] = pair(d["dd"], a, b, ngc)
            for x, key in (("T", "t"), ("E", "e"), ("P", "p")):
                for a in range(ngc):
                    spec[(x, gc[a])] = d[f"{key}d"][a]
                for b in range(nwl):
                    psi[(x, b)] = (d[f"{key}l"][b], d[f"{key}i"][b] if ia else 0.0)
            for a in range(ngc):
                for b in range(nwl):
                    psi[(gc[a], b)] = (full(d["dl"], a, b, nwl), full(d["di"], a, b, nwl) if ia else 0.0)
            for (x, b), (cl_l, cl_i) in psi.items():
                spec[(x, wl[b])] = f2 * np.asarray(cl_l) + cl_i
            for a in range(nwl):
                for b in range(a, nwl):
                    c_ll = f1 * np.asarray(pair(d["ll"], a, b, nwl))
                    if ia:
                        c_ll = (c_ll + f2 * (np.asarray(full(d["li"], b, a, nwl)) + np.asarray(full(d["li"], a, b, nwl)))
                                + np.asarray(pair(d["ii"], a, b, nwl)))
                    spec[(wl[a], wl[b])] = c_ll
        norm = ell * (ell + 1) / (2 * np.pi)
        ls = np.arange(2, lmax + 1)
        unlensed = {"ls": ls}
        order = {f: k for k, f in enumerate(fields)}
        for (x, y), cl in spec.items():
            if order[x] > order[y]:
                x, y = y, x
            key = f"{x}x{y}"
            p = key.count("P")
            unlensed[key] = (np.asarray(cl, float) * norm * (ell * (ell + 1)) ** (p / 2))[2:lmax + 1]
        lensed = {"ls": ls, **{k: (np.asarray(lens[v], float) * norm)[2:lmax + 1]
                               for k, v in (("TxT", "tt"), ("ExE", "ee"), ("BxB", "bb"), ("TxE", "te"))}}
        return unlensed, lensed


# ======================================================================== main
def main(path):
    with open(path) as f:
        job = json.load(f)
    if job.get("tracers_file"):
        with np.load(job["tracers_file"], allow_pickle=True) as d:
            job["tracers"] = d["tracers"].item()
    tr = job.get("tracers")
    if tr is not None:                                   # bias and magnification at this point's coefficients
        st0 = job["state"]
        if tr["bias"]["model"] == "polynomial":
            tr["bias"]["coeff"] = list(st0["bias_coeff"])
            tr["bias"]["bz"] = sum(c * np.asarray(tr["z"], float) ** k for k, c in enumerate(st0["bias_coeff"]))
        zbar = np.asarray(tr["z_mean"], float)
        if tr.get("mag_model") == "polynomial_bM":
            tr["s"] = (sum(c * zbar ** k for k, c in enumerate(st0["mag_coeff"])) + 2.0) / 5.0
        elif tr.get("mag_model") == "polynomial_s":
            tr["s"] = sum(c * zbar ** k for k, c in enumerate(st0["mag_coeff"]))

        def per_bin(vals, bins, n_now):                  # values given for every bin, or for the used ones
            v = np.asarray(vals, float)
            return v[np.asarray(bins) - 1] if len(v) != n_now and len(v) >= max(bins) else v
        if tr["bias"]["model"] == "per_bin" and st0.get("bias_coeff"):
            tr["bias"]["values"] = per_bin(st0["bias_coeff"], tr["gc_bins"], len(tr["gc_bins"]))
        if tr.get("mag_model") == "per_bin" and st0.get("mag_coeff"):
            tr["s"] = per_bin(st0["mag_coeff"], tr["gc_bins"], len(tr["gc_bins"]))
        # photo-z shifts: n_i(z) -> n_i(z - dz_i) for the clustering and the lensing window of bin i
        z = np.asarray(tr["z"], float)
        for b, dz in (st0.get("dz") or {}).items():
            if dz:
                for key, bins in (("n_gc", tr["gc_bins"]), ("n_wl", tr["wl_bins"])):
                    if int(b) in bins:
                        k = list(bins).index(int(b))
                        tr[key] = np.array(tr[key], float)
                        tr[key][k] = np.interp(z - dz, z, tr[key][k], left=0.0, right=0.0)
    code = Camb(job) if job["code"] in ("camb", "eftcamb") else ClassCode(job)
    t0 = time.time()
    if job["mode"] == "probe":
        print("RESULT " + json.dumps(code.probe()))
        return
    st = job["state"]
    if job["mode"] == "sigma8":
        print("RESULT " + json.dumps({"sigma8": code.sigma8(st), "H0": getattr(code, "last_H0", None)}))
        return
    if job["mode"] == "pk_lin":
        k, z, pk = code.pk_lin(st, job["pk_z"])
        os.makedirs(os.path.dirname(job["pk_out"]), exist_ok=True)
        np.savez(job["pk_out"], k=k, z=z, pk=pk, note="linear matter P(k, z) of the fiducial: k [h/Mpc], "
                 "pk [(Mpc/h)^3], shape (z, k); for the kmax_nl scale cuts")
        print("RESULT " + json.dumps({"pk_lin": job["pk_out"], "seconds": time.time() - t0}))
        return
    s8_target = job.get("hold_sigma8")
    if s8_target:
        st = dict(st)
        st["As"] = st["As"] * (s8_target / code.sigma8(st)) ** 2
    unlensed, lensed, s8, dl = code.point(st)
    out = job["out"]
    if dl is not None:
        os.makedirs(os.path.dirname(out["dl"]), exist_ok=True)
        np.save(out["dl"], dl)
    _save(out["lensed"], **lensed)
    _save(out["unlensed"], **unlensed)                           # written last: marks the point as done
    _write_json(out["info"], {"sigma8": s8, "As": st["As"], "H0": getattr(code, "last_H0", None),
                              "seconds": time.time() - t0})
    print("RESULT " + json.dumps({"sigma8": s8, "As": st["As"], "seconds": time.time() - t0}))


if __name__ == "__main__":
    main(sys.argv[1])
