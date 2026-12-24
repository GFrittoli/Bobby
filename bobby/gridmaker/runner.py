"""Make a grid: probe the code, fix the fiducial, run every point, write what Bobby reads.

    grid = Grid(Spec("my_grid.json"))
    grid.run()                     # resumes: points already on disk are skipped

Each point runs ``worker.py`` in its own process (the Python of the code's build,
``code.python``), with OMP_NUM_THREADS = threads. How many run at once is limited
by the CPUs and by the memory: ``run.memory_per_worker_gb`` ("auto": one point at a
time until the first has finished, then 1.25 x its peak) against the memory available
now, keeping 2 GB free. Below 1.5 GB free the newest point is stopped and requeued.
A point that dies is retried twice.

Layout (as bobby/grids.py reads it):

    <output>/fiducial/{unlensed,lensed}/fiducial.npz
    <output>/<param>/{unlensed,lensed}/_pl_eps_3p0E-03.npz ...
    <output>/supernovae/<param>.npy (n_eps + 1, n_SN), z.npy        with supernovae
    <output>/grid_meta.json                                          cosmology, model, code, spec
    <output>/examples/<name>.json                                    a Bobby config for the grid
    <output>/.gridmaker/{status.json, jobs/, work/, points/}         bookkeeping
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import stepping, tracers
from .spec import Spec

WORKER = Path(__file__).resolve().parent / "worker.py"


def _die_with_parent():
    """Linux: the worker gets SIGTERM when the runner dies (killed, crashed, Ctrl-C)."""
    try:
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)       # PR_SET_PDEATHSIG
    except Exception:                                    # noqa: BLE001
        pass


def available_gb() -> float:
    try:
        with open("/proc/meminfo") as f:
            info = {line.split(":")[0]: float(line.split()[1]) for line in f}
        return info.get("MemAvailable", info["MemFree"]) / 1024 ** 2
    except Exception:                                    # noqa: BLE001
        return 8.0


def rss_gb(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return float(line.split()[1]) / 1024 ** 2
    except Exception:                                    # noqa: BLE001
        pass
    return 0.0


class Grid:
    def __init__(self, spec: Spec, log=print):
        self.spec = spec
        self.out = spec.output
        self.book = self.out / ".gridmaker"
        self.log = log
        self.python = spec.d["code"].get("python") or sys.executable
        self._stop = False

    # ------------------------------------------------------------------ files
    def files(self, param: str, eps: float) -> dict:
        folder = "fiducial" if eps == 0 else param
        name = stepping.point_name(eps)
        return {"unlensed": str(self.out / folder / "unlensed" / f"{name}.npz"),
                "lensed": str(self.out / folder / "lensed" / f"{name}.npz"),
                "info": str(self.book / "points" / f"{folder}{name}.json"),
                "dl": str(self.book / "points" / f"{folder}{name}_dl.npy")}

    def done(self, param: str, eps: float) -> bool:
        f = self.files(param, eps)
        if not (os.path.exists(f["unlensed"]) and os.path.exists(f["info"])):
            return False
        if self.spec.d["supernovae"].get("enabled") and not os.path.exists(f["dl"]):
            return False
        try:
            with np.load(f["unlensed"]) as d:
                return "ls" in d.files and all(np.all(np.isfinite(d[k])) for k in d.files)
        except Exception:                                # noqa: BLE001
            return False

    # ------------------------------------------------------------------ one worker call
    def _job(self, mode: str, state: dict, tag: str, **extra) -> Path:
        d = self.spec.d
        job = {"mode": mode, "code": self.spec.code, "path": str(self.spec.resolve(d["code"]["path"]))
               if d["code"].get("path") else None, "state": state, "lmax": self.spec.lmax(),
               "nonlinear": d["nonlinear"], "precision": d["precision"], "source_terms": d["source_terms"],
               "capabilities": getattr(self, "capabilities", {}), "work": str(self.book / "work" / tag)}
        if mode == "point":
            if d["galaxies"].get("enabled"):
                job["tracers_file"] = str(self.book / "tracers.npz")
                # the IA luminosity table (EFTCAMB reads ./scaledmeanlum-E2Sa.dat, CLASS its Lz_file)
                table = self.spec.resolve(d["galaxies"].get("ia_luminosity_file", "@data/ia/scaledmeanlum-E2Sa.dat"))
                if d["galaxies"].get("ia_luminosity", True) is False:
                    # no luminosity dependence: L/L* = 1, so beta_IA has no effect
                    flat = self.book / "ia_luminosity_flat.dat"
                    z = np.loadtxt(table)[:, 0] if os.path.exists(table) else np.arange(1, 222) / 100.0
                    flat.parent.mkdir(parents=True, exist_ok=True)
                    np.savetxt(flat, np.column_stack([z, np.ones_like(z)]), delimiter="\t")
                    table = flat
                elif self.capabilities.get("ia") and not os.path.exists(table):
                    raise FileNotFoundError(f"no IA luminosity table at {table}: give galaxies.ia_luminosity_file, or "
                                            "set galaxies.ia_luminosity false for L/L* = 1 (see data/README.md)")
                job["ia_luminosity_file"] = str(table)
                if d["galaxies"].get("ia_growth_fiducial"):
                    job["ia_growth_state"] = self.spec.state()      # IA growth D(z) of the fiducial (worker.py)
            if d["supernovae"].get("enabled"):
                job["sn_z"] = str(self.book / "sn_z.npy")
        job.update(extra)
        path = self.book / "jobs" / f"{tag}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(job, default=float))
        return path

    def _env(self, threads: int) -> dict:
        return dict(os.environ, OMP_NUM_THREADS=str(threads), PYTHONUNBUFFERED="1")

    def _call(self, mode: str, state: dict, tag: str, threads: int = 0, **extra) -> dict:
        """Run a worker and wait (probe, sigma8)."""
        path = self._job(mode, state, tag, **extra)
        threads = threads or self._threads(1)
        p = subprocess.run([self.python, str(WORKER), str(path)], capture_output=True, text=True,
                           env=self._env(threads))
        line = next((x for x in p.stdout.splitlines()[::-1] if x.startswith("RESULT ")), None)
        if p.returncode != 0 or line is None:
            raise RuntimeError(f"{self.spec.code} {mode} failed:\n" + (p.stderr or p.stdout)[-2500:])
        return json.loads(line[7:])

    def _threads(self, workers: int) -> int:
        t = self.spec.d["run"].get("threads", "auto")
        ncpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        return int(t) if t != "auto" else max(1, ncpu // max(workers, 1))

    # ------------------------------------------------------------------ preparation
    def prepare(self) -> dict:
        """Capabilities, tracers, supernova redshifts, A_s and the reference sigma8 (cached)."""
        self.book.mkdir(parents=True, exist_ok=True)
        (self.book / "spec.json").write_text(json.dumps(self.spec.to_json(), indent=2))
        fid = self.spec.state()
        cache = self.book / "fiducial.json"
        saved = json.loads(cache.read_text()) if cache.exists() else {}
        key = json.dumps({k: v for k, v in fid.items()}, sort_keys=True, default=float)
        if saved.get("key") == key:
            self.capabilities, self.fid = saved["capabilities"], saved["fid"]
        else:
            self.log(f"probing {self.spec.code} ...")
            self.capabilities = self._call("probe", fid, "probe")
            self.fid = dict(fid)
            if fid.get("sigma8_target"):
                s8 = self._call("sigma8", self.fid, "calibrate")["sigma8"]
                self.fid["As"] = self.fid["As"] * (fid["sigma8_target"] / s8) ** 2
                self.log(f"A_s = {self.fid['As']:.6e} for sigma8 = {fid['sigma8_target']}")
            r = self._call("sigma8", self.fid, "sigma8_fid")
            self.fid["sigma8"] = r["sigma8"]
            if self.fid.get("theta_mc") is not None:     # H0 derived from 100 theta_MC: the fiducial h
                h = r["H0"] / 100.0
                self.fid.update(h=h, Omega_b=self.fid["ombh2"] / h ** 2, Omega_cdm=self.fid["omch2"] / h ** 2)
                self.log(f"H0 = {r['H0']:.4f} for 100 theta_MC = {self.fid['theta_mc']}")
            cache.write_text(json.dumps({"key": key, "capabilities": self.capabilities, "fid": self.fid},
                                        default=float, indent=1))
        self.warnings = self._warnings()
        d = self.spec.d
        if d["galaxies"].get("enabled"):
            tr = tracers.build(d["galaxies"], self.fid, self.spec.resolve)
            np.savez(self.book / "tracers.npz", tracers=np.array(tr, dtype=object))
            self.tracers = tr
        if d["supernovae"].get("enabled"):
            np.save(self.book / "sn_z.npy", self.sn_redshifts())
        return self.fid

    def sn_redshifts(self) -> np.ndarray:
        sample = self.spec.d["supernovae"]["sample"]
        if isinstance(sample, str):
            return np.atleast_1d(np.load(self.spec.resolve(sample)) if sample.endswith(".npy")
                                 else np.loadtxt(self.spec.resolve(sample)))
        from ..supernovae import load_sample

        class _R:                                        # load_sample only needs cfg.resolve
            resolve = staticmethod(self.spec.resolve)
        return np.asarray(load_sample(_R, sample).z, float)

    def _warnings(self) -> list[str]:
        w, d, cap = [], self.spec.d, self.capabilities
        ia = [p for p in ("AIA", "epsIA", "betaIA", "CIA") if p in d.get("ia", {})]
        if d["galaxies"].get("enabled") and ia and not cap.get("ia"):
            w.append(f"this {self.spec.code} build has no intrinsic alignments: the grid is made without IA "
                     f"({', '.join(ia)} ignored)")
        return w

    # ------------------------------------------------------------------ run
    def todo(self) -> list[tuple[str, float]]:
        return [j for j in self.spec.jobs() if not self.done(*j)]

    def stop(self):
        self._stop = True

    def run(self, max_workers=None) -> dict:
        fid = self.prepare()
        for w in self.warnings:
            self.log("WARNING: " + w)
        jobs = self.spec.jobs()
        todo = self.todo()
        total, n_done = len(jobs), len(jobs) - len(todo)
        self.log(f"{self.out}: {total} points, {n_done} on disk, {len(todo)} to run")
        mem_cfg = self.spec.d["run"].get("memory_per_worker_gb", "auto")
        # "auto": one point at a time until one has finished and its peak memory is known
        # (a CAMB point with 26 windows can take ~10 GB), then as many as fit
        mem_per = float(mem_cfg) if mem_cfg != "auto" else None
        saved_mem = self.book / "memory_gb.txt"
        if mem_per is None and saved_mem.exists():
            mem_per = float(saved_mem.read_text())
        want = self.spec.d["run"].get("workers", "auto")
        ncpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        cap_workers = int(want) if want != "auto" else max(1, ncpu // 2)
        if max_workers:
            cap_workers = min(cap_workers, int(max_workers))
        queue = [(p, e, 0) for p, e in todo]
        running, failed, seconds, peak = {}, [], [], {}
        t_start = time.time()
        logf = open(self.out / "grid_log.txt", "a")
        try:
            return self._loop(queue, running, failed, seconds, peak, t_start, logf, total, n_done, fid, mem_cfg,
                              mem_per, saved_mem, cap_workers)
        finally:
            for proc, *_ in running.values():            # never leave workers behind
                if proc.poll() is None:
                    proc.kill()
            logf.close()

    def _loop(self, queue, running, failed, seconds, peak, t_start, logf, total, n_done, fid, mem_cfg, mem_per,
              saved_mem, cap_workers):
        while (queue or running) and not self._stop:
            # how many at once: CPUs, the cap, and the memory free now (2 GB kept)
            if mem_per is None:
                limit = 1
            else:
                live = sum(rss_gb(pid) for pid in running)
                room = int((available_gb() + live - 2.0) // mem_per)
                limit = max(1, min(cap_workers, room))
            while queue and len(running) < limit:
                p, e, tries = queue.pop(0)
                st, hold = stepping.step(p, e, fid)
                tag = f"{p}{stepping.point_name(e)}"
                path = self._job("point", st, tag, out=self.files(p, e),
                                 hold_sigma8=fid["sigma8"] if hold else None)
                lf = open(self.book / "jobs" / f"{tag}.log", "w")
                proc = subprocess.Popen([self.python, str(WORKER), str(path)], stdout=lf, stderr=subprocess.STDOUT,
                                        env=self._env(self._threads(limit)), preexec_fn=_die_with_parent)
                running[proc.pid] = (proc, p, e, tries, time.time(), lf)
            self._status(total, n_done, running, failed, seconds, t_start, limit)
            time.sleep(1.0)
            if len(running) > 1 and available_gb() < 1.5:  # never let the machine run out: requeue the newest
                pid = max(running, key=lambda q: running[q][4])
                proc, p, e, tries, t0, lf = running.pop(pid)
                proc.kill()
                proc.wait()
                lf.close()
                queue.insert(0, (p, e, tries))
                mem_per = max(mem_per or 0.0, 1.25 * peak.get(pid, 0.0), 1.0) * 1.25
                self.log(f"memory low: {p} {e:+.3f} stopped and put back in the queue")
                continue
            for pid, (proc, p, e, tries, t0, lf) in list(running.items()):
                peak[pid] = max(peak.get(pid, 0.0), rss_gb(pid))
                if proc.poll() is None:
                    continue
                lf.close()
                del running[pid]
                ok = proc.returncode == 0 and self.done(p, e)
                if mem_cfg == "auto" and ok and peak.get(pid):      # only a finished point tells the real need
                    mem_per = max(mem_per or 0.0, 1.25 * peak[pid], 0.5)
                    saved_mem.write_text(f"{mem_per:.2f}")
                if ok:
                    n_done += 1
                    seconds.append(time.time() - t0)
                    msg = f"[{n_done}/{total}] {p} {e:+.3f} ok {time.time() - t0:.0f} s"
                elif tries < 2:
                    queue.append((p, e, tries + 1))
                    msg = f"{p} {e:+.3f} failed (exit {proc.returncode}), retrying"
                else:
                    failed.append((p, e))
                    tail = (self.book / "jobs" / f"{p}{stepping.point_name(e)}.log").read_text()[-600:]
                    msg = f"{p} {e:+.3f} FAILED after 3 tries:\n{tail}"
                self.log(msg)
                logf.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
                logf.flush()
        self._status(total, n_done, {}, failed, seconds, t_start, 0, finished=not self._stop)
        if not failed and not self._stop and n_done == total:
            self.finish()
        return {"total": total, "done": n_done, "failed": failed}

    def _status(self, total, n_done, running, failed, seconds, t_start, limit, finished=False):
        mean = float(np.mean(seconds)) if seconds else None
        left = total - n_done - len(failed)
        eta = mean * left / max(limit, 1) if mean and limit else None
        status = {"total": total, "done": n_done, "failed": [list(f) for f in failed], "workers": limit,
                  "running": [{"param": p, "eps": e, "seconds": time.time() - t0}
                              for _, p, e, _, t0, _ in running.values()],
                  "mean_seconds": mean, "eta_seconds": eta, "elapsed": time.time() - t_start,
                  "finished": finished, "time": time.time()}
        tmp = self.book / "status.json.tmp"
        tmp.write_text(json.dumps(status))
        os.replace(tmp, self.book / "status.json")

    def write_linear_pk(self) -> Path:
        """fiducial/pk_lin.npz: the fiducial linear matter P(k, z), z = 0-4, with the model's growth
        (what the kmax_nl scale cuts of Bobby read through {"power": {"grid": <this grid>}})."""
        if not hasattr(self, "fid"):
            self.prepare()
        path = self.out / "fiducial" / "pk_lin.npz"
        self._call("pk_lin", self.fid, "pk_lin", pk_z=[float(z) for z in np.linspace(0.0, 4.0, 41)],
                   pk_out=str(path))
        self.log(f"linear P(k, z) of the fiducial: {path}")
        return path

    # ------------------------------------------------------------------ finish
    def finish(self):
        """Supernova files, grid_meta.json, the fiducial linear P(k) and a Bobby config for the grid."""
        d, fid = self.spec.d, self.fid
        try:
            self.write_linear_pk()
        except Exception as e:                           # noqa: BLE001
            self.log(f"(no linear P(k) written: {e})")
        sn_eps = {}
        if d["supernovae"].get("enabled"):
            folder = self.out / "supernovae"
            folder.mkdir(exist_ok=True)
            np.save(folder / "z.npy", np.load(self.book / "sn_z.npy"))
            fid_dl = np.load(self.files("fiducial", 0.0)["dl"])
            for p in d["vary"]:
                eps = sorted(self.spec.epsilons(p) + [0.0])
                rows = [fid_dl if e == 0 else np.load(self.files(p, e)["dl"]) for e in eps]
                np.save(folder / f"{p}.npy", np.array(rows))
                sn_eps[p] = eps
        meta = self.meta(sn_eps)
        (self.out / "grid_meta.json").write_text(json.dumps(meta, indent=2, default=float))
        try:
            self.write_bobby_config(sn_eps)
        except Exception as e:                           # noqa: BLE001
            self.log(f"(no Bobby config written: {e})")
        self.log(f"grid finished: {self.out}")

    def meta(self, sn_eps) -> dict:
        d, fid = self.spec.d, self.fid
        cosmo = {"Omega_m": stepping.omega_m(fid), "Omega_b": fid["Omega_b"], "Omega_cdm": fid["Omega_cdm"],
                 "H0": 100 * fid["h"], "ns": fid["ns"], "As": fid["As"], "tau": fid["tau"], "mnu": fid["mnu"],
                 "w0": fid["w0"], "wa": fid["wa"], "sigma8_fid": fid["sigma8"],
                 "ombh2": stepping.value("ombh2", fid), "omch2": stepping.value("omch2", fid),
                 "omegam_includes_nu": bool(fid.get("omegam_includes_nu", True)),
                 "theta_mc": fid.get("theta_mc")}
        nuisance = {k: fid[k] for k in stepping.NUISANCE if k in fid}
        nuisance.update({p: stepping.value(p, fid) for p in d["vary"] if stepping.kind(p, fid) == "iabin"})
        # sigma8 (and H0) of every point (the Jacobian of bobby/reparam.py): {param: {"eps": [...], "sigma8": [...]}}
        derived, derived_h0 = {}, {}
        for p in d["vary"]:
            if stepping.kind(p, fid) not in ("cosmo", "model"):      # sigma8 does not depend on nuisances
                continue
            eps = sorted([0.0] + self.spec.epsilons(p))
            s8, h0 = [], []
            for e in eps:
                try:
                    inf = json.loads(Path(self.files(p, e)["info"]).read_text())
                    s8.append(float(inf["sigma8"]))
                    h0.append(float(inf["H0"]) if inf.get("H0") is not None else float("nan"))
                except Exception:                        # noqa: BLE001
                    s8.append(float("nan"))
                    h0.append(float("nan"))
            derived[p] = {"eps": eps, "sigma8": s8, "value": stepping.value(p, fid),
                          "absolute": p in d.get("absolute_steps", {})}
            derived_h0[p] = {**derived[p], "H0": h0}
            derived_h0[p].pop("sigma8")
        info = {}
        if d["galaxies"].get("enabled"):
            tr = self.tracers
            ngc = len(tr["n_gc"])
            info = {f"W{i + 1}": {"kind": "counts", "bin": b} for i, b in enumerate(tr["gc_bins"])}
            info.update({f"W{ngc + i + 1}": {"kind": "lensing", "bin": b} for i, b in enumerate(tr["wl_bins"])})
        return {"name": self.spec.name, "made_by": "Bobby gridmaker", "code": self.spec.code,
                "code_path": d["code"].get("path"), "capabilities": self.capabilities, "warnings": self.warnings,
                "cosmology": cosmo, "bias_coeff": fid.get("bias_coeff", []), "mag_coeff": fid.get("mag_coeff", []),
                "mg": {k: v["value"] for k, v in fid.get("model", {}).items()}, "nuisance": nuisance,
                "fields": info, "epsilons": d["epsilons"], "epsilons_per_parameter": d["epsilons_per_parameter"],
                "absolute_steps": d.get("absolute_steps", {}),
                "photoz": {"dz" + k: v for k, v in fid.get("dz", {}).items()},
                "varied": d["vary"], "basis": fid.get("basis", "standard"), "derived": {"sigma8": derived, "H0": derived_h0},
                "lmax": self.spec.lmax(), "nonlinear": d["nonlinear"],
                "supernovae": {"epsilons": sn_eps} if sn_eps else None,
                "stepping": stepping.__doc__.split("\n\n")[1], "spec": d,
                "written": time.strftime("%Y-%m-%d %H:%M:%S")}

    def write_bobby_config(self, sn_eps):
        from ..gui import discover
        sn = self.out / "supernovae" if sn_eps else None
        info = discover.inspect_grid(self.out, sn_folder=sn)
        raw = discover.starter_config(info, self.spec.name)
        raw["_note"] = (f"Made by Bobby's grid maker with {self.spec.code} ({self.spec.name}). "
                        "Edit the probes (f_sky, noise, l cuts) before using it for a forecast.")
        if sn_eps and "sn_grid" in raw.get("theory", {}):
            raw["theory"]["sn_grid"]["epsilons"] = next(iter(sn_eps.values()))
            sample = self.spec.d["supernovae"].get("sample")
            if isinstance(sample, dict):                 # the real sample: its redshifts are the grid's
                for probe in raw["probes"].values():
                    if probe.get("kind") == "supernovae":
                        probe["sample"] = {**sample, "dir": str(self.spec.resolve(sample["dir"]))}
        folder = self.out / "examples"
        folder.mkdir(exist_ok=True)
        (folder / f"{self.spec.name}.json").write_text(json.dumps(raw, indent=2, default=float))
