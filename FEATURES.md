# Bobby: complete feature reference

Bobby (`bobby/`) computes Fisher forecasts for angular power spectra
(CMB T/E/φ, galaxy clustering, weak lensing, all their cross-spectra) and for
supernova Hubble diagrams. It also computes the Fisher bias and the
light-cone diagnostics of a model that omits part of the signal. One JSON
file describes a forecast. This document lists every option the code
accepts: each key, its allowed values and its default.

Contents: 1 running · 2 stages and Python API · 3 model · 4 theory ·
5 probes (ℓ ranges, noise) · 6 cases · 7 covariance · 8 matrix inversion ·
9 derivatives · 10 Fisher · 11 SSC · 12 priors · 13 bias and diagnostics ·
14 export / compare / plots · 14b figures on demand · 14c GUI · 14d making grids · 15 outputs · 16 validation

---

## 1. Running

Installation: see README.md.

```bash
python run_forecast.py CONFIG.json                       # every stage the JSON switches on
python run_forecast.py CONFIG.json --check               # read, check and describe the JSON; compute nothing
python run_forecast.py CONFIG.json --stages derivatives fisher errors
python run_forecast.py CONFIG.json --cases CMB Euclid    # only some cases
python run_forecast.py CONFIG.json --set covariance.inversion=SFX_method --set derivatives.stencil=5
python run_forecast.py CONFIG.json --no-plots --quiet
python run_forecast.py CONFIG.json --cases SO_pess --scan probes.euclid_gc_pess.ell.kmax=0.05,0.1,0.15,0.2,0.25 \
       --select "bias<=0.3" --refine 3        # scale-cut scan (§5.2)
```

| flag | meaning |
|---|---|
| `config` | the forecast JSON (positional) |
| `--stages S [S ...]` | any of `derivatives fisher ssc priors errors export bias plots` (default all; `ssc`, `export`, `bias` run only if the JSON enables them) |
| `--cases C [C ...]` | run only these cases |
| `--set SECTION.KEY=VALUE` | override any option for this run (repeatable); the value is parsed as JSON when possible (`5`, `true`, `[...]`, `null`), otherwise taken as text |
| `--check` | validate and describe only |
| `--no-plots` | skip the figures |
| `--quiet` | no progress messages |
| `--scan PATH=V1,V2,...` | recompute each case for every value of an option (a scale cut); repeat to move several options together (same values); writes `outputs/<run>/scale_cuts/<case>_<option>.csv/.png` |
| `--select CRITERION` | with `--scan`: `chi2<=X` or `bias<=X[:param,param]`, the most aggressive passing value (needs the `bias` block) |
| `--refine N` | with `--select`: bisection steps between the last passing and first failing value |

Exit code 2 = configuration error. The message names the key and suggests the
closest valid key when the problem is a typo.

Tests: `python -m pytest tests`.

## 2. Stages and Python API

```python
from bobby import Forecast, load_config, ConfigError
fc = Forecast("configs/x.json", overrides=None, progress=True)
```

| method | stage | what it does / stores |
|---|---|---|
| `fc.describe()` | 0 | prints the set-up in words: parameters, grid/tables, probes with ℓ ranges and noise, cases with the inversion each one uses (and why a fallback is used), covariance, derivatives, SSC, priors, bias, export |
| `fc.derivatives(recompute=False)` | 1 | fiducial C_ℓ and the derivative cube (ℓ, spectrum, parameter) → `fc.theory`; cached in `outputs/<run>/derivatives/` |
| `fc.covariance(case, ells=None, save=False)` | 2 | the Gaussian covariance matrices of a case at chosen ℓ (`"all"` for every ℓ), for inspection |
| `fc.spectra(case)` | 2 | (spectrum, ℓmin, ℓmax) of every spectrum a case uses |
| `fc.fisher(cases=None, per_ell=None)` | 3 | Gaussian Fisher matrix, C_ℓ part + SN part → `fc.gauss`; `per_ell` also stores the cumulative F(ℓ) |
| `fc.ssc(cases=None)` | 4 | SSC correction dF → `fc.ssc_terms` |
| `fc.priors()` | 5 | prior Fisher matrix → `fc.prior` |
| `fc.errors(cases=None, save=True)` | 6 | F_tot = F_G − dF (+ add_cases), marginalised errors → `fc.results`, files |
| `fc.export()` | 6b | writes the `export` products and runs `compare_with` |
| `fc.bias(cases=None, save=True)` | 7 | Fisher bias and diagnostics → `fc.bias_results` (`fc.comparisons`: the sub-forecasts) |
| `fc.plots(kinds=None)` | 8 | figures |
| `fc.run(stages=None, plots=True)` | 1–8 | all stages in order |
| `fc.summary(parameters=None, which="sigma_final")` | | table of σ (`sigma_gauss`, `sigma_tot`, `sigma_final`) |
| `fc.bias_summary(parameters=None)` | | table of Δθ/σ, S/N_tot, f_expl, S/N_⊥ |
| `fc.set(**blocks)` | | changes JSON blocks (deep merge), re-checks them and forgets only the results that depend on the change |

What `set` invalidates: `model`, `theory`, `probes` and `derivatives`
invalidate everything. `cases` and `covariance` invalidate from the Fisher
stage on. `ssc` invalidates from SSC on, `priors` from priors on, `fisher`
from errors on, and `bias` only the bias. `plots`, `run_name`, `output_dir`,
`export`, `compare_with` and `description` invalidate nothing.

Each stage runs the earlier stages it needs. `pipeline.run(cfg)` is the
one-call form kept for old scripts.

**JSON conventions:** keys starting with `_` are comments. Unknown keys are
errors. Relative paths are resolved against the folder of the JSON. Field
ranges expand: `"W1-W13"` → W1…W13.

Top-level keys: `run_name` (required), `output_dir` (default
`outputs/<run_name>`), `description`, `model`, `theory`, `probes`, `cases`
(required), `covariance`, `derivatives`, `fisher` (short form:
`fisher_inversion`), `ssc`, `priors`, `bias`, `export`, `compare_with`,
`plots`.

## 3. `model`

| key | values | default |
|---|---|---|
| `parameters` | `{name: fiducial}`, in derivative order. **`null`** = read from the theory: `<grid>/grid_meta.json` (cl_grid) or the tables' `fiducials` (cl_tables) | required |
| `fisher_order` | list of every parameter, nuisances included: the row order of all matrices | parameters, then nuisances |
| `fixed` | parameters held at their fiducial (rows removed before inversion) | `[]` |

The probes add nuisance parameters automatically: `shear_bias_1..n` for
weak lensing with `shear_bias: true` (fiducial 1) and the SN magnitude offset
(default `M`, −19.3). Parameters a case does not constrain are left out of
that case and listed. The test compares F_ii θ_i² with 1e-20 × the largest
such value, so it does not depend on units. Parameters along an exact
degeneracy are reported as NaN.

## 4. `theory`

Give exactly one of `cl_grid` or `cl_tables` when there are C_ℓ probes, and
`sn_grid` when there are supernova probes.

### 4.1 `cl_grid`: a grid of spectra; derivatives fitted here
Layout: `<path>/fiducial/{unlensed,lensed}/fiducial.npz`,
`<path>/<param>/{unlensed,lensed}/_pl_eps_3p0E-03.npz` … `_mn_eps_3p0E-02.npz`.
These hold D_ℓ = ℓ(ℓ+1)C_ℓ/2π. TT, TE and EE are read from `lensed/`,
everything else from `unlensed/`. Arrays are padded so that index = ℓ.

| key | values | default |
|---|---|---|
| `path` | grid folder | required |
| `epsilons` | relative steps of the stencil, θ(1+ε) | required |
| `lensing` | convention of the CMB-lensing field P in the grid: `potential` (removes [ℓ(ℓ+1)]^(p/2), gives C^φφ), `convergence` (gives C^κκ), `deflection_angle` and `none` (no conversion) | `potential` |
| `folders` | `{parameter: folder}` when the folder has another name (e.g. `Omega0 → Omega_M`) | `{}` |
| `check_meta` | stop if a fiducial differs (rtol 1e-6) from `<path>/grid_meta.json` | `true` |

grid_meta names: `Omega_m→Omegam`, `Omega_b→Omegab`, `H0`, `ns`,
`sigma8_fid→sigma8`, `bias_coeff→b1..`, `mag_coeff→m1..`, plus its `mg` block.

### 4.2 `cl_tables`: spectra and derivatives computed elsewhere
| key | `format: "npz"` | `format: "class"` (hi_class products) |
|---|---|---|
| `file` | .npz with `cls` (ℓ, spec), `ell`, `derivatives` (ℓ, spec, par), `keys`, `params`; optional `fiducials`, `covariance` (ℓ, spec, spec) | – |
| `cl_file` | – | Cl.txt: ℓ, then one column per spectrum |
| `derivatives_file` | – | .npy (parameter, spectrum, ℓ) |
| `ells_file` | – | the ℓ of the derivatives |
| `parameter_names`, `rename` | – | names of the derivative rows; `{old: new}` |
| `keys` / `fields` | – | column order (default: every pair of the forecast's fields) |
| `covariance_file` | overrides `covariance` | optional .npy (spec, spec, ℓ) |

Spectra are matched by name in either leg order. Parameters missing from the
tables get a zero derivative. Analytic shear-bias derivatives are added. The
`derivatives` block must keep its defaults.

### 4.3 `sn_grid`
`path` (one `<file>.npy` per parameter, shape (n_ε, n_SN), d_L in Mpc,
optional `z.npy` checked against the sample), `epsilons`, `files`
(`{parameter: file name}`).

## 5. `probes`

`kind`: `cmb` (fields `T`, `E`, `P`), `galaxy_clustering`, `weak_lensing`,
`supernovae`. A field may appear in several probes (e.g. P in Planck and SO
lensing), but not twice in one case.

### 5.1 C_ℓ probes
| key | values | default |
|---|---|---|
| `fields` | list or range (`"W1-W13"`) | required |
| `fsky` | sky fraction | required |
| `footprint` | name of the sky footprint (probes with the same name share it, e.g. `"euclid"` on GC and WL); used by the `overlap` and `split` f_sky rules | the probe's name |
| `ell` | see 5.2 | uniform 2–∞ (capped at the grid) |
| `noise` | see 5.3 | `zero` |
| `ssc_tracer` | name of the probe in the SSC kernels | `G` (GC), `L` (WL); CMB: P → `phi`, T/E none |
| `shear_bias` (WL only) | one multiplicative bias per bin: C^AB → (1+m_A)(1+m_B)C^AB; parameter = 1+m | `false` |
| `shear_bias_names` | format string | `shear_bias_{i}` |

### 5.2 ℓ ranges (`ell.method`)
| method | keys | rule |
|---|---|---|
| `uniform` | `lmin`, `lmax` | the same for every field |
| `per_field` | `lmin`, `lmax`: a number, a list in field order, or `{field: value}` | |
| `kmax` | `kmax`, `k_units` (`h/Mpc` default, or `1/Mpc` as Euclid quotes it; h from `background.H0`), `lmin`, then either `z_mean` + `background {Omegam, H0}` or `chi_mean` [Mpc/h]; optional `lmax` cap | ℓmax_i = ⌊k_max χ_i − ½⌋ with χ_i in Mpc/h (Limber; flat ΛCDM χ from z̄_i, or the given distances) |
| `kmax_nl` | `criterion` (`sigma_R`, default, or `displacement`), `sigma_max` (0.5) or `c` (0.75), `power`, `z_mean` (always), `background` or `chi_mean`, `lmin`, optional `lmax` cap | k_max(z_i) from the fiducial **linear** P(k, z_i): `sigma_R` (Seo & Eisenstein 2003) solves σ(R = π/2k_max, z_i) = σ_max, σ the rms linear density in top-hat spheres (σ_max = 0.5 gives k_max(0) ≈ 0.10 h/Mpc in ΛCDM); `displacement` (Karagiannis et al. 2020) takes k_max = c/σ_d with σ_d² = ∫P_lin dk / 6π², the 1D linear displacement. ℓmax_i = ⌊k_max(z_i) χ_i − ½⌋ |

Every ℓmax is capped at the last multipole of the grid or tables.

**The linear P(k) of `kmax_nl`** (`power`): `{"grid": GRID}` reads
`GRID/fiducial/pk_lin.npz`, which the grid maker writes at the end of every grid
(and alone with `python make_grid.py SPEC --pk-lin`), with the model's own linear
growth (EFTCAMB, hi_class): the cut then follows modified growth; `{"file":
"pk.npz"}` with arrays `k` [h/Mpc], `z`, `pk` [(Mpc/h)³] of shape (z, k);
`{"camb": {set_params arguments}}` or `{"class": {classy parameters}}` compute it.
A list of sources takes the smaller k_max in each bin, e.g. a modified-gravity
model and its GR limit, so that enhanced growth lowers the cut and suppressed
growth cannot raise it above GR. The cut is computed once, at the fiducial, and
stays fixed while the parameters vary (it defines the data vector). It suits
clustering bins; for weak lensing, whose kernels are broad, a flat ℓ_max is the
usual choice.

**Named sets of scale cuts** (`scale_cuts`, top level): `{set: {probe: ell
block}}`. A case with `"cuts": "pess"` uses the set's ell block for each probe it
lists (the whole block replaces the probe's own; probes not listed keep theirs).
One JSON can then hold several cut choices, each case picking one, e.g.

```json
"scale_cuts": {
  "pess": {"euclid_gc_pess": {"method": "kmax", "kmax": 0.10, "z_mean": [...], "background": {...}},
           "euclid_wl_pess": {"method": "uniform", "lmin": 10, "lmax": 1500}},
  "opt":  {"euclid_gc_pess": {"method": "kmax_nl", "power": {"grid": "../grids/my_model"}, "z_mean": [...],
                              "background": {...}},
           "euclid_wl_pess": {"method": "uniform", "lmin": 10, "lmax": 3000}}
},
"cases": [{"name": "SO_pess", "probes": [...], "cuts": "pess"},
          {"name": "SO_opt",  "probes": [...], "cuts": "opt"}]
```

**Scanning a cut** (`run_forecast.py --scan`, the desktop window's *Scan a cut…*,
`bobby.scalecuts`): one case is recomputed for each value of an option
(k_max, ℓ_max, σ_max, c; several options can move together); the derivatives are
reused and only the covariance blocks change. Each value records the
marginalised errors, the ℓ_max of every field and, with the `bias` block on, the
Fisher bias against `bias.truth`:

- Δχ² = ΔCᵀ Cov⁻¹ ΔC — the criterion of Planck 2015 XIV and of the DES Y1/Y3
  extended-model analyses (they cut until Δχ² < 1, with ΔC the non-linear minus
  linear ΛCDM prediction, because μ–Σ or EFT models have no non-linear
  completion);
- max_p |Δθ_p|/σ_p with Δθ = F⁻¹B — the parameter shift. Since
  Δθᵀ F Δθ ≤ Δχ², Δχ² < 1 already keeps the combined shift below 1σ; the bias
  criterion (e.g. 0.3σ) is less strict and targets the parameters that matter.

For scale cuts the truth is the same model with the other P(k): a grid made with
`nonlinear.model: none` against the usual one (or the reverse; the sign of ΔC
does not matter). `--select chi2<=1` or `--select "bias<=0.3[:p1,p2]"` returns
the most aggressive value that passes, with `--refine N` bisection steps; the
table and a figure go to `outputs/<run>/scale_cuts/`.

### 5.3 Noise (`noise.method`)
| method | keys | N_ℓ |
|---|---|---|
| `file` | `file`, `block`; CMB: `keys {T: "T-T", E: "E-E", P: "phi-phi"}`; LSS: `key` (same for all bins) or `key_pattern` (`"G{i}-G{i}"`, bins from 1; `"G{i0}-G{i0}"`, from 0); `first_ell` if the arrays start above ℓ = 0 | from the file |
| `shot` | `n_gal_arcmin2` (split equally) or `n_gal_arcmin2_per_bin` | 1/n_i (sr) |
| `shape` | as `shot` + `sigma_e` | σ_e²/n_i |
| `white` | `T_uK_arcmin`, `P_uK_arcmin` (default √2·T), `beam_fwhm_arcmin` | (Δ/T_cmb)² exp[ℓ(ℓ+1)θ²/8ln2] (T and E only) |
| `constant` | `value`: a number or one per field (sr) | constant |
| `zero` | – | 0 |

Any method also accepts `factor`, which multiplies the noise.

### 5.4 Supernova probes
| key | values | default |
|---|---|---|
| `sample.survey` | `des` (`dir`, `muerr_cut` 0.5), `pantheon` (`dir`, `zmin` 0.01, `drop_calibrators` true), `custom` (`z` list or .npy, `covariance` .npy or `sigma_mu`, optional `systematic`) | required |
| `rescale` | `null` (as observed) or `{n_target, mode, sys_factor}`; mode `stat` (C = k·C_sys + (N/N_t)C_stat), `fisher` (F × N_t/N), `statonly` | `null`; mode `stat`, `sys_factor` 1 |
| `magnitude_offset` | `{name, fiducial}` | `{"M", −19.3}` |
| `analytic_H0` | dm/dH0 = −5/(ln10 H0) | `true` |
| `null_parameters` | parameters whose d_L derivative is forced to zero | `[]` |

## 6. `cases`

| key | meaning |
|---|---|
| `name` | unique name |
| `probes` | probes combined (C_ℓ part + SN part, independent); may be empty if `add_cases` is given |
| `exclude_crosses` | `[[probeA, probeB]]`: no cross-spectra between those probes |
| `auto_only` | `[probe]`: no crosses between different fields of the probe |
| `exclude_spectra` / `only_spectra` | patterns (either leg order, `*` wildcard): `"TxT"`, `"W1xW14"`, `"Tx*"`, `"W*xP"` |
| `exclude_fields` | drop fields from the case |
| `ell_cap` | `[lmin, lmax]` applied to every field |
| `spectrum_ell` | `{pattern: [lmin, lmax]}` for single spectra (`null` keeps the default) |
| `add_cases` | earlier cases whose Fisher matrices (Gaussian, SSC, C_ℓ and SN parts) are added: independent data sets |
| `cuts` | name of a set of `scale_cuts` (§5.2): the ell blocks of its probes replace the probes' own for this case |

Selecting single spectra (`exclude_crosses`, `auto_only`,
`exclude/only_spectra`, `spectrum_ell`) makes the `field` inversion
impossible. The case then uses `covariance.fallback`.

## 7. `covariance`

Cov(C^AB, C^CD) = [C̃^AC C̃^BD + C̃^AD C̃^BC] / [(2ℓ+1) f_sky], with C̃ = C + N.

| key | values | default |
|---|---|---|
| `source` | `gaussian` (the formula above) or `shipped` (the covariance of `cl_tables`, restricted to the active spectra at each ℓ and inverted with `fallback`; no SSC) | `gaussian` |
| `fsky_method` | `geom`: (f_A f_B f_C f_D)^¼ · `min`: min(f_A..f_D) · `overall`: one value, `fsky_overall` · `overlap`: f_AB f_CD / f_ABCD from the footprints' common sky (Saraf et al. 2021, Eq. 20) · `split`: one Fisher per sky region (seen by the same footprints), all its fields at f = its area, summed | `geom` |
| `fsky_overall` | required with `overall` | – |
| `fsky_overlap` | sky common to two footprints, `{"SO_lensing & euclid": 0.3}` (probe or footprint names); footprints not listed are nested (overlap = the smaller f_sky) | nested |
| `pair_rule` | `strict`: ℓmin(AB) = max, ℓmax(AB) = min of the two fields · `legacy`: the original notebooks' ℓmin rule (W×W crosses take the first field's ℓmin; other same-type crosses the smaller, different types the larger) | `strict` |
| `inversion` | `field` or any method of §8 | `field` |
| `fallback` | method used when `field` does not apply, or for `shipped` | `numpy_inv` |
| `precondition` | `true` / `false` / `"auto"` (§8) | `auto` |
| `regularization` | λ added to the diagonal (diagnostic only) | 0 |
| `digits` | precision of the multi-precision methods | 50 |
| `cache` | save the per-ℓ inverse blocks to `outputs/<run>/precision/<case>_<key>.npz` and read them back next time: `"auto"` (when the inversion is not `field`, e.g. flint/SFX/mpmath or the fallback of a tailored data vector), `true`, `false`. The key hashes the case's spectra and noise, the active spectra and ℓ ranges, f_sky and every covariance option, so new derivatives, parameters, priors or SSC settings reuse the saved inverses (measured: flint on a reduced 13-bin data vector, 443 s → 0.02 s) | `"auto"` |
| `cache_max_gb` | do not save a case whose inverse blocks are larger than this | 2 |

**`field` inversion:** it inverts the covariance of the fields C̃ (after
rescaling to unit diagonal). The inverse covariance of the spectra is then
built analytically: (2ℓ+1)[M^AC M^BD + M^AD M^BC]/(n_AB n_CD), with
M = C̃⁻¹ and n = 2 for auto-spectra. This is exact and the fastest option. It
needs the strict pair rule, no single-spectrum selection and an f_sky that
factorises (`geom`, `overall` or `split`). A per-bin k_max cut keeps all pairs of the
active fields, so `field` still applies.

**f_sky for fields with different footprints** (e.g. CMB lensing on 0.7 and
Euclid on 0.36). `geom` and `min` use only each field's own f_sky; `overlap`
and `split` use the footprints' common sky. With nested footprints `overlap`
gives Cov ∝ 1/max(f_AB, f_CD), the covariance of spectra averaged over the
area their maps share; `split` treats the overlap (all fields) and the rest
(CMB alone) as independent regions, which is the exact Gaussian Fisher and
never below `overlap`. In a CMB lensing × Euclid forecast `geom` is typically of order 1% optimistic
on σ against `split` and `overlap` of order 1% conservative; `min` distorts the correlations between
spectra on different areas. The sky common to three or more
footprints is taken as the smallest pairwise overlap (exact when nested or for
two footprints).

## 8. Matrix inversion: every method and option

The same names serve `covariance.inversion`/`fallback`, `fisher.inversion`
and `bias.fisher.inversion`.

| method (aliases) | what it does |
|---|---|
| `numpy_inv` (`direct`) | `numpy.linalg.inv` |
| `numpy_pinv` (`pinv`, `pseudo`) | pseudo-inverse; singular values < `rcond`·s_max dropped (rcond default 1e-15) |
| `svd` | pseudo-inverse from an SVD, cutoff s_max · n · ε_machine |
| `cholesky` | via the Cholesky factor; fails if the matrix is not positive definite (a check) |
| `solve` | `numpy.linalg.solve(M, I)` (default for Fisher matrices) |
| `mpmath` | mpmath inverse with `digits` digits |
| `mpmath_pseudo` | pseudo-inverse from an mpmath SVD, `digits` digits |
| `flint` | exact rational arithmetic (python-flint fmpq_mat); small matrices only |
| `SFX_method` (`arb`) | ball arithmetic with `digits` digits (python-flint arb_mat): the original notebooks' method |
| `field` | covariance only (§7) |

| option | values | meaning |
|---|---|---|
| `precondition` | `true`, `false`, `"auto"` | **normalisation** to unit diagonal before inverting (Jacobi: M → D^-½ M D^-½, undone afterwards). Removes the dynamic range between spectra or parameters, which is what limits double precision. `auto` = on for covariance blocks inverted in double precision, off for the multi-precision methods and for Fisher matrices |
| `regularization` | λ ≥ 0 | adds λI before inverting. Diagnostic only: on a Fisher matrix it acts as an undeclared prior |
| `digits` | integer | precision of `mpmath`, `mpmath_pseudo`, `SFX_method` |
| `rcond` | float or `null` | cutoff of `numpy_pinv`. With `precondition` the cutoff acts on correlations, not on parameter units |

Useful recipes: `{"inversion": "numpy_inv", "precondition": true}` (exact, scaled) and
`{"inversion": "numpy_pinv", "precondition": true, "rcond": 1e-12}` (generalised inverse of a singular F).
A pseudo-inverse without `precondition` is not advised: it cuts parameters with small units. Results are always symmetrised.

## 9. `derivatives`

| key | values | default |
|---|---|---|
| `method` | `polyfit`: least-squares polynomial in θ through the chosen points, differentiated at the fiducial (order 2 on all 9 points = the validated method) · `finite_difference`: Fornberg weights on any non-uniform stencil, exact for a degree n−1 polynomial · `newton`: Newton divided differences, the same estimator computed independently · `precomputed`: read from an .npz (`derivatives` (ℓ, spec, par), `keys`, `params`) | `polyfit` |
| `polyfit_order` | integer | 2 |
| `stencil` | `"all"`, n (the n points closest to the fiducial: 3 = central difference, 5 = five-point …), or a list of ε | `"all"` |
| `precomputed` | .npz path (method precomputed) | – |
| `reuse_saved` | reuse `derivatives/cl_<tag>.npz` while the grid, fields, parameters, fiducials and settings are unchanged | `true` |
| `per_parameter` | `{parameter: {...}}` with any of `method`, `polyfit_order`, `stencil`, `precomputed`, plus the method **`points`**: `anchor` (folder at offset 0), `points` `[{"delta": δ, "dir": ..., "filename": optional}]`, `polyfit_order`, `filename` | `{}` |

`points` fits a least-squares polynomial in the absolute offset δ. The
derivative is its linear coefficient. It is meant for one-off runs (folders
with `unlensed.npz` + `lensed.npz`, or grid-style folders with `filename`),
e.g. one-sided steps of a parameter whose fiducial is near 0. Analytic
derivatives are used whatever the method: shear biases, the SN offset M and
SN H0 (`analytic_H0`). The fit quality is reported (median and minimum R²).

## 10. `fisher`

F_ij = Σ_ℓ (∂C/∂θ_i)ᵀ Cov⁻¹ (∂C/∂θ_j) (+ the SN part). Keys: `inversion`
(default `solve`), `precondition` (`auto` = off), `regularization`, `digits`,
`rcond` (§8). Exact degeneracies are detected on the normalised matrix
(eigenvalue < 1e-12 × max). The other parameters are then marginalised with
the pseudo-inverse, and the degenerate ones get NaN.

## 11. `ssc`: super-sample covariance

F_tot = F_G − Yᵀ S (1 + I S)⁻¹ Y (Sherman–Morrison–Woodbury). S is the variance
of the background mode seen by each spectrum, S_ij = ∫∫ dV₁dV₂ W_i σ²_b(z₁,z₂) W_j /
(I_i I_j), with W_i the product of the two redshift kernels of spectrum i. It is
cached in `intermediates/` (each S is also saved as `S_….npz` with its pairs, for
reuse as `s_file`). R are the response functions.

| key | values | default |
|---|---|---|
| `enabled` | | `false` |
| `s_method` | `pyssc` (PySSC with CLASS), `spaceborne` (σ²_b(z₁,z₂) from Spaceborne's `sigma2_z1z2_fft`, full sky, CCL, averaged over the same kernels; agrees with PySSC to ~2% for galaxy kernels), `file` (precomputed S) | `pyssc` |
| `kernels_dir`, `response_file`, `pyssc_dir` | paths | – |
| `spaceborne_python` | python of the environment with Spaceborne (it runs in a subprocess) | the `spaceborne` conda env next to the running one |
| `s_file` | `.npz` with `S` and the `pairs` it is ordered by (e.g. `["G1","L3"]`); any subset is taken | – |
| `s_method: "spaceborne_full"` | Spaceborne computes the SSC itself (below); no response file | – |
| `spaceborne_config` | Spaceborne config (.yaml): n(z), galaxy and magnification bias, IA, mask, halo model, precision | `data/ssc/spaceborne/spaceborne.yaml` (not shipped) |
| `spaceborne_main` | Spaceborne's `main.py` (a clone of its repository) | `$SPACEBORNE_DIR/main.py`, `~/Spaceborne/main.py` |
| `spaceborne_responses` | `halo_model`, `separate_universe` (overrides the config) | the config's |
| `spaceborne_nodes`, `spaceborne_tol` | ℓ nodes (log-spaced, cubic in log ℓ in between); eigenmodes of σ²_b kept above tol × largest | 40, 1e-10 |
| `z_source` | source redshift of the CMB-lensing kernel | 1100 |
| `response_cleaning` | `fabien` (zero a whole curve with \|R\| > threshold), `entry` (zero only those entries), `clip` (clip to ±threshold), `none` | `fabien` |
| `response_threshold` | | 5.0 |
| `pyssc_convention` | must be 0 | 0 |

The f_sky convention follows `covariance.fsky_method`: `min` and `overlap`
are non-separable and applied to S; with `split` every sky region gets its own
correction with S/f_region (independent regions, as for the Gaussian part)
and they are summed. It does not work with a shipped covariance. Full
Spaceborne takes `split` only with its full-sky σ²_b, and not `min` or
`overlap` with it.

**Full Spaceborne** (`s_method: "spaceborne_full"`). With the other methods the
response is tabulated per spectrum and taken outside the redshift integral
(Cov = R_ℓC_ℓ S R_ℓ′C_ℓ′). Here Spaceborne computes the covariance itself:

Cov(C^AB_ℓ, C^CD_ℓ′) = ∫∫ dz₁dz₂ ∂²C^AB_ℓ/∂V∂δ_b(z₁) σ²_b(z₁,z₂) ∂²C^CD_ℓ′/∂V∂δ_b(z₂),

with its responses of P(k) (halo model or separate universe) inside the
integral, its CCL kernels (n(z), galaxy and magnification bias, IA from its
config) and σ²_b of the survey footprint (polar cap of the survey area). Bobby
runs Spaceborne's own `main.py` unchanged (in Spaceborne's environment,
`bobby/spaceborne_driver.py`), then:

* adds CMB lensing φ: CCL's convergence kernel with Spaceborne's ∂P/∂δ_b (φφ, φ×L_i,
  φ×G_i; Spaceborne itself has the galaxy 3x2pt only); T and E have no response;
* writes σ²_b with the integration weights as V Λ Vᵀ and keeps the eigenmodes above
  `spaceborne_tol`, so Cov_ℓℓ′ = E_ℓ E_ℓ′ᵀ with one column per mode (checked against
  Spaceborne's own SSC covariance at every run);
* uses E in the same Woodbury formula: F_tot = F_G − Yᵀ(1 + I)⁻¹Y, I = Σ_ℓ uᵀPu,
  Y = Σ_ℓ uᵀP w ∂C/∂θ, u = E w.

In the Spaceborne config written per run Bobby sets the ℓ nodes, the survey
area (f_sky of the galaxy probes × 41253 deg²), the cosmology (from the
forecast's fiducials: Ω_m, Ω_b, H0/h, n_s, σ8, m_ν, w0, wa when present) and the
output paths; everything else is the config's. Its bins must be the grid's bins,
in the same order. Cached in `outputs/<run>/intermediates/spaceborne/<hash>/`
(with the config, Spaceborne's log and output).

## 12. `priors`

`{"list": [...]}`. Each entry has `name`, `type` and `enabled` (default true).

| type | keys | Fisher block |
|---|---|---|
| `gaussian` | `parameter`, `sigma` | 1/σ² on that parameter |
| `omega_b_h2` | `sigma` (BBN 0.00038) | v vᵀ/σ², v = (h², 2Ω_b h dh/dH0) on (Ω_b or ob, H0 or h) |
| `fisher` | `file`, `matrix` (`fisher`), `params` (`params`), `marginalise_missing` (true) | an external Fisher matrix matched by name; its extra parameters are marginalised (or fixed) |

Priors are stored apart (`Fish_prior`). `sigma_final` includes them;
`Fish_Gauss` and `Fish_tot` stay prior-free.

## 13. `bias`: Fisher bias and light-cone diagnostics

Δθ = F⁻¹B, where B = Σ_ℓ Jᵀ Cov⁻¹ ΔC (+ the SN term). ΔC = C_truth − C_analysis,
and J holds the derivatives of the analysis model. Internally ΔC is appended
to the derivative cube, so B, F and χ² share every cut, noise term,
inversion and the SSC.

| key | values | default |
|---|---|---|
| `enabled` | | `false` |
| `truth` | `{"method": "grid", "path", folder?, filename?, lensing?}` · `{"method": "file", "file"}` ({'AxB': C_ℓ}) · `{"method": "tables", ...cl_tables keys}` (spectra and covariance) · `{"method": "forecast"}` (this forecast's theory; used with `comparisons`) · `{"method": "parameter_shift", "shifts": {...}}` (self-test) | – |
| `sn_truth` | `{"method": "dl_file", "file"}` or `parameter_shift` | – |
| `covariance_from` | `truth` (K_ALL) or `analysis` (K_W): the main metric | `truth` |
| `metrics` | list of `truth`, `analysis`: compute every quantity in each | `[covariance_from]` |
| `sigma_from` | `bias_fisher` (√diag F⁻¹ of the bias F) or `analysis` (the case's ordinary σ) | `bias_fisher` |
| `fisher` | inversion block for F⁻¹ (§8). With a pseudo-inverse the generalised-inverse values are kept along degeneracies; otherwise they are NaN | the `fisher` block |
| `comparisons` | `[{"name", "theory": {cl_grid or cl_tables}, "fixed": [...], "truth"?}]`: one analysis model each; results keyed `<name>/<case>`; each model's own Fisher matrices go to `comparisons/<name>/` | `[]` |
| `pair_snr` | per-spectrum S/N² | `true` |
| `include_ssc`, `include_priors` | | `true`, `true` |
| `cases` | subset of cases | all |

Saved per case and per metric:

| quantity | definition |
|---|---|
| Δθ, σ, Δθ/σ | F⁻¹B, √diag F⁻¹ |
| B, F, F⁻¹ | |
| χ²_tot, S/N_tot | ΔCᵀ Cov⁻¹ ΔC, its square root |
| χ²_expl, f_expl | Bᵀ F⁻¹ B, χ²_expl/χ²_tot |
| χ²_resid (= χ²_⊥), S/N_⊥ | χ²_tot − χ²_expl, its square root |
| cos_K(p) | B_p / √(F_pp χ²_tot) |
| χ²_ℓ, B_ℓ, F_ℓ | the per-multipole terms (Gaussian part) |
| S/N²_pair | Σ_ℓ ΔC²/Var[C] per spectrum, diagonal of the truth covariance |
| σ_bias_fisher, σ_analysis | both normalisations |

## 14. `export`, `compare_with`, `plots`

**export:** `format` (`cmbx`), `dir`, `model`, `names` (`{case: suffix}`;
default 3x2pt_pess→3x2pt, 3x2pt_opt→opt_3x2pt, planck/SO/S4 _pess→bare,
_opt→_opt), `template` (copies ℓ metadata from the old products),
`fsky_per_probe`. Writes `euclid_outputs_as_ssc_data_<model>_<suffix>_with_SSC.npy`,
a pickled dict for external plotting suites (Fish_Gauss, dFish_SSC, Fish_tot,
Fish_prior, priors, params, fiducials, validation checks).

**compare_with:** `dir`, `format` (`cmbx` or `bobby`), `model`,
`names`. Writes ‖A−B‖/‖B‖ of Fish_Gauss, dFish_SSC and Fish_tot, and the
largest |σ/σ_ref − 1|, to `comparison.csv`.

**plots:** `make` ⊂ {`triangle`, `errors`, `correlation`, `spectra`,
`derivatives`, `derivative_methods`, `information`, `covariance`, `ssc`,
`bias`, `sn_derivatives`}; `parameters`, `cases`, `format` (`pdf`), `dpi`
(200), `labels` (LaTeX), `colors`, `covariance_ell` (100), `triangle_bias`
(true), `derivative_methods` (list of derivative blocks to compare).

## 14b. Figures on demand: `make_plots.py`

```bash
python make_plots.py --list
python make_plots.py triangle errors --config configs/demo.json
```

Draws the named figures of §14 from a forecast JSON; stages that are already cached are reused.

## 14c. Graphical interface: `gui.py`

```bash
pip install PySide6                  # once (or PyQt5 / PyQt6: whichever Qt for Python is installed)
python gui.py                        # the Bobby window
python gui.py configs/x.json         # start from a config
python gui.py --gridmaker            # only the grid maker
./start_bobby.sh                 # the same, with ~/PySSC (or $PYSSC_DIR) on the path
```

A desktop window (Qt, `bobby/gui/native/`): no browser and no server; the
plots are matplotlib with its toolbar (zoom, pan, save), and bars and points
show their values on hover. The browser version (Panel, `bobby/gui/app.py`)
is still there with `python gui.py --web` (`--port`, `--address`,
`--allow-origin`, `--no-show`); both use the same engine (`session.py`,
`workspace.py`).

**Responsiveness.** A change of the setup costs 15–150 ms; one that changes the
plotted Fishers (a tick, the ℓ_max cap) 150–160 ms, the triangle being redrawn
into the same axes; only the open step is rebuilt after a change (the others
when opened), and the result tabs are redrawn only when what they show changed.
Computations run in background processes; each progress line says what the job
is doing: reading the grid, fitting dC/dθ of each parameter (k of n), inverting
the covariance and summing the Fisher matrix (ℓ = … of …), the S matrix
(PySSC, Spaceborne, file), the SSC response terms (ℓ = … of …), or waiting for a
free worker. The grid maker's bar gives the points done, those being computed
and the time left.

**Layout.** The header shows the setup being edited, **Make a grid** (opens the
grid maker's window), **Load Fisher** and **Compute Fisher**. The left panel
holds that **setup** in five steps, one open at a time; each step's header says what is chosen in it ("GC + WL · 351 of 351
spectra", "SSC on (PySSC) · GC pess · WL custom", "33 varied · 2 fixed · 1
prior"), and **Next** moves on. Step 1 opens a case of a config or a grid/tables
folder, and lists the **ready-made setups for that grid** (every case of the
configs that use it, and any .json in the grid folder or its `examples/`). Under
the steps (and in the header), **Compute Fisher** asks for a name and a folder
(default `outputs/gui/fishers/`) and computes the setup in background processes
(progress bars); the result is saved there as a Bobby `.npz` (prior-free
matrices, prior block, fiducials, and the full settings). The **Fishers strip**
above the plots lists the computed and loaded Fishers: tick the ones to plot, the
coloured ● sets its **legend label, colour and line style** (kept in its saved
`.npz` as `plot_style`, and restored when it is loaded again), ✎ loads its
settings back into the steps, ✕ removes it. **Plot style…** (right of the tabs)
sets the legend (on/off, position, font size, columns, title), the figure title,
axis and tick font sizes, line width, and the triangle's contours (68% and 95% or
68% only, filled or not, opacity) for every result plot; the plot toolbars save
the figures as they look. **Load Fisher** opens
a dialog (files from your computer, or saved ones from a folder). With exactly
two ticked, **Compute bias** fits one (analysis model: its derivatives, data
vector and covariance) to data from the other (truth: its grid's fiducial
spectra), in both metrics; results in the **Bias** tab. Loaded Fishers saved by
Bobby carry their settings, so they can be edited and used for a bias too.
They also carry their ℓ dependence: the cumulative Gaussian Cl Fisher matrix at
about 200 multipoles (`info_ells`, `info_cumulative`; the case's own Cl part,
without SN, SSC and priors), `Fish_sn`, and the S/N arrays (`snr_labels`,
`snr_count`, `snr_ells`, `snr_amp_cum`, `snr_alone_cum`), so the Information
tab and the S/N table work for them too. `run_forecast.py` writes the same
arrays to `fishers/<case>.npz` when the per-ℓ Fisher is computed (`information`
in `plots.make`, or `fc.fisher(per_ell=True)`). Files saved before this have
neither; Fishers whose GUI cache predates it get their S/N from **Compute the
missing S/N** in the Diagnostics tab.
Until there is a Fisher, a **Get started** screen offers an example (loaded and
computed in one click), your own grid (step 1) or loading a saved Fisher.
Data-vector presets are named by their content ("GC + WL, all crosses (3x2pt)",
"T + E + φ + GC + WL, without GC × WL") and grouped; probe presets say what they
set ("pess: ℓ from 10, ℓ_max 166–750 per bin, f_sky 0.36, noise euclid G1-G1"),
and read "custom: …" once edited by hand.

**Physical probes.** The probes are those in the header of the grid's
fiducial file: CMB T, E, φ, galaxy clustering (GC), weak lensing (WL), and
supernovae when a sample is given. How a probe is observed is a **preset** of it
in Settings: a config's own probes become presets (Planck / SO / S4 for the CMB
fields, pess / opt for the Euclid bins), T and E get one preset per CMB
experiment of the config whose noise file has them. Per probe: preset, f_sky,
**ℓ cuts** (flat ℓ min/max; per bin, edited in the Data vector tab; or k_max with the bins' mean redshifts: fixed, in h/Mpc or 1/Mpc, or k_max(z) from the fiducial linear P(k) (σ_max or the displacement criterion, from the grid's pk_lin.npz or a file), with an optional ℓ_max cap), **noise** (a curve file:
.npz with blocks, or a plain .txt/.dat/.npy curve, by path or upload; shot noise
from n_gal; shape noise from n_gal and σ_e; white noise with a beam; a constant
value; none), and shear bias for WL. 

**Left panel, five steps** (they edit the setup):

| step | content |
|---|---|
| 1 Data | **setup files** (JSON forecast recipes, explained at the top and in *How the file is used*): a **setup folder** (default `configs/`, remembered between sessions) lists its Bobby JSONs with their run name and number of cases (description and full path on hover), or give **a single file anywhere**. For the selected file: its full path, the grid it points to (✓, or ⚠ when missing; relative paths are read from the JSON's folder), and a table of its **cases** (named probe combinations, e.g. 3x2pt = GC + WL, with each probe's f_sky and the data-vector choices); click one and **Use this case** to load it into steps 2–5 (the file is never modified), or **Compute every case** for one Fisher per case. The header shows the full path of the loaded file. **Save setup as JSON…** writes the current setup with absolute paths (loadable from any folder, or by `run_forecast.py`); the Config tab's save does the same. Or **a grid / tables folder** + an optional supernova d_L folder. From the fiducial file: CMB T, E, φ and the number of tomographic bins. Clustering vs lensing bins are **detected from the derivatives** (bins responding to galaxy bias = clustering, to intrinsic alignments = lensing), shown for confirmation and editable. Parameters are grouped by name, and fiducials come from `grid_meta.json` or a config using the grid; missing ones are flagged and fixed. Below: the ready-made setups for the grid |
| 2 Data vector | probe ticks (probes sharing a field, e.g. Planck vs SO lensing, are alternatives); **probe-pair grid** (green = all spectra of the pair, amber = some, grey = none; click to switch a pair: GC × φ alone, 3x2pt, everything but GC × WL, …); cross-correlations between bins; presets generated from the probes found (single probes, pairs, the galaxy block and its extensions, without one probe / one cross, no cross-probe spectra, neighbouring bins) |
| 3 Settings | **super-sample covariance**: on/off, the S matrix (PySSC, Spaceborne σ²_b, or a file; kernels folder, PySSC folder, Spaceborne environment) or **Spaceborne's full SSC** (its config, responses model, ℓ nodes, main.py), the responses (file or upload, cleaning, threshold), which probes have a response (GC, WL; φ always, T/E never), and the f_sky rule it follows; **scale cuts**: the set the scenario uses (or each probe's own), save the current cuts as a set, delete a set, and **Scan a cut…** (errors, Δχ² and max \|Δθ\|/σ against k_max, ℓ_max, σ_max or c, with the selected value written back); ℓ_max cap; per physical probe: preset, f_sky, ℓ cuts (flat / per bin / k_max, fixed or k_max(z) from P_lin; editing the active set), noise (file, shot, shape, white, constant, none), shear bias (WL) |
| 4 Parameters | one row per parameter (grouped: cosmology, model, galaxy bias, magnification, intrinsic alignments, shear bias): vary/fix, fiducial (editing it refits the derivatives), Gaussian prior σ (empty = none); fix/vary a whole group; parameters shown in the triangle; other priors (BBN on ω_b h², external Fisher) |
| 5 Numerics | derivatives (method, polyfit order, stencil points as ticks, per-parameter overrides; applied with "Refit derivatives"); covariance (source, f_sky rule with the footprint overlaps and the sky regions of the case, pair rule, inversion and fallback, precondition, regularisation, digits, saving the inverses and its size limit; shows the inversion each case uses and why); Fisher matrix (inversion, precondition, rcond, regularisation, digits) |

**Tabs:**

Tabs, in three groups:

| group | tab | content |
|---|---|---|
| Results | Constraints | triangle of 68/95% regions, all ticked Fishers overlaid, and the σ table |
| Results | Errors | σ/θ bars, Gaussian-only marked |
| Results | Information vs ℓ | σ of a parameter against ℓ_max, per Fisher (also for loaded Fishers saved with their per-ℓ matrices, see below) |
| Results | Bias | Δθ/σ and \|cos_K\| per parameter, S/N_tot, f_expl, S/N_⊥, in both metrics |
| Inspect | Data vector | **the spectrum matrix (pyramid)** of the setup: click a cell to drop or keep one spectrum, a bin label to drop or keep the whole bin; colour layer kept / ℓ_max / ℓ_min; per-bin ℓ range table (editable); the shortest equivalent config and the inversion it implies |
| Inspect | Diagnostics | conditioning of each Fisher matrix (normalised condition number, exact degeneracies, unconstrained parameters); stability check (errors from two inversion methods); derivative-method comparison for one parameter; **signal-to-noise of the spectra** per probe pair (e.g. P×GC, P×WL, GC×WL) and total, standalone / given the other spectra / marginalised over the other pairs' amplitudes, up to the ℓ_max slider, with the cumulative S/N against ℓ_max (`bobby/snr.py`) |
| Inspect | Config | the setup's config, the commands that run the computed Fishers, and a download of all of them (one config when their settings agree, a zip otherwise) |
| Help | Plot gallery | a card per plot: the per-forecast plots drawn for the ticked Fishers |

Instant controls (recomputed from saved Fisher matrices): Fishers shown,
parameters fixed/varied, priors, SSC off, ℓ_max (Gaussian part), the Fisher
inversion. Changes to the data vector, f_sky, noise, ℓ ranges, covariance
settings or SSC at a new ℓ_max are computed in background processes, with an
overall progress bar and one bar per job. Nothing is computed twice: each
case's Fisher matrices are saved in `outputs/<run>/gui_cache/`, and the
inverse covariances by `covariance.cache` (§7). `BOBBY_GUI_WORKERS` sets
the number of worker processes.

Code (`bobby/gui/`): `session.py` (engine, no widgets), `workspace.py`
(scenarios), `datavector.py` (selections ↔ cases), `discover.py` (grids),
`views/` (one module per tab, registered with `@tab(title, order, group)`),
`app.py` (layout).

## 14d. Making grids: `make_grid.py` and the "Make a grid" page

Bobby's grid maker computes the spectra Bobby reads, with **CAMB**,
**EFTCAMB**, **CLASS** or **hi_class**, from one JSON spec, and writes them in
the grid layout of §3 (`bobby/gridmaker/`).

```bash
python make_grid.py configs/grids/demo.json                # run; rerun to resume or retry
python make_grid.py configs/grids/demo.json --dry-run      # what would run
python make_grid.py --presets                              # model and survey presets
python make_grid.py --compare GRID_A GRID_B Omegam 0.003   # largest relative differences per family
python gui.py --gridmaker                                  # the grid maker's window ('Make a grid' in Bobby)
```

**Spec** (`bobby/gridmaker/spec.py` documents every key): the code and the
folder of its build (and the Python it was compiled for, if not this one); the
cosmology (H0, Ω_b, Ω_cdm or Ω_m, n_s, A_s or σ8, τ, Σm_ν, w0, wa); the model
(`settings` passed to the code as they are, and `parameters` that can be varied:
a code key, or an element of a list key such as hi_class's `parameters_smg`);
the non-linear model; the observables (CMB to ℓ_max; galaxy clustering and
lensing from an n(z) file (with a tanh taper) or the analytic Euclid n(z),
polynomial or per-bin bias, magnification (s = (b_M+2)/5 with a polynomial b_M,
a polynomial s, or per bin), RSD and the other number-count terms, IA (a luminosity table,
`data/ia/scaledmeanlum-E2Sa.dat`, not shipped, which EFTCAMB reads from the working folder
and the Euclid CLASS as Lz_file; `ia_luminosity: false` replaces it with L/L* = 1,
so β_IA has no effect; `ia_growth_fiducial: true` gives every point the IA growth D(z) of the fiducial, for builds that
keep the D(z) of the first cosmology of a process);
supernova d_L at the redshifts of DES-SN5YR, Pantheon+
or a file); the parameters to vary and the steps ε; the run (points at once,
threads, memory per point).

**Presets and defaults** (`python make_grid.py --presets`).

| survey preset | content |
|---|---|
| `euclid_ilic2022` | the Euclid photometric survey of Ilić et al. 2022 (arXiv:2106.08346), with the n(z) of Blanchard et al. 2020 (arXiv:1910.09273, Eqs. 113–115): n(z) ∝ (z/z0)² exp[−(z/z0)^1.5], z0 = 0.9/√2, 10 equipopulated bins with edges 0.001, 0.42, 0.56, 0.68, 0.79, 0.90, 1.02, 1.15, 1.32, 1.58, 2.50; photo-z error 0.05(1+z) with 10% outliers shifted by 0.1; b_i = √(1+z_i) at the bin centres, one free amplitude per bin; density-only number counts; no IA (add an `ia` block with a code that has them) |
| `euclid_analytic_10` | the same n(z) with three-decimal edges, cubic b(z) and magnification s(z), eNLA IA, every relativistic number-count term. The default when galaxies are enabled without an n(z) |

| model preset | code | content |
|---|---|---|
| `LCDM` | CAMB | ΛCDM, HMcode 2016 |
| `LCDM_SN10` | EFTCAMB | ΛCDM, HMcode 2020 with feedback. The default |
| `w0wa` | CAMB | w0–wa dark energy (PPF) |
| `alphaB` | hi_class | Horndeski, α_i ∝ Ω_DE |
| `JBD` | hi_class | Jordan–Brans–Dicke |

Any other EFTCAMB or hi_class model is a `model` block (settings and parameters) in the spec. A survey
adds its nuisance parameters to the varied ones unless `vary` is given.

**Stepping** (`stepping.py`):

| parameter | step | σ8 |
|---|---|---|
| sigma8 | A_s (1+ε)² | varied |
| H0 | h (1+ε) at fixed Ω_b, Ω_cdm | held fixed |
| Omegam | Ω_cdm + ε Ω_m (Ω_b, Ω_ν, h fixed); Ω_m with the neutrinos, or without them (`omegam_includes_nu: false`, the 10-bin grids) | held fixed |
| Omegab, mnu | (1+ε), Ω_cdm compensates (Ω_m fixed) | held fixed |
| ns, tau, w0, wa, model parameters | (1+ε) | held fixed (a model parameter can opt out) |
| AIA, epsIA, betaIA, CIA, logT_AGN, b1.., m1.. | (1+ε) | not touched |

**CAMB basis** (`"basis": "camb"`, 2026-11-09): vary the code's inputs instead,
`ombh2`, `omch2` (each × (1+ε), the other and h fixed), `H0` (h × (1+ε) at fixed
ω_b, ω_c, m_ν), `As` (× (1+ε)), `ns`, `tau`, model and nuisance parameters, with σ8
never held. σ8 of every point is written to `grid_meta.json` (`derived.sigma8`).
`python -m bobby.reparam RUN_DIR GRID_DIR [--fix ...]` turns the saved Fishers
into (Ω_b, Ω_m, H0, σ8, …) with F_q = K⁻ᵀ F_p K⁻¹, K = ∂q/∂p at the fiducial
(∂σ8/∂p from a quadratic fit to the points); output `RUN_DIR/fishers_standard/`
(`tests/test_reparam.py`). With supernovae, set `analytic_H0: false` (H0 moves Ω_m).

"Held fixed": A_s is rescaled by (σ8_fid/σ8)² from a cheap linear run after the
step. A zero fiducial cannot be stepped (Bobby fits θ(1+ε)): use e.g. −1e-5.

**Codes.** CAMB/EFTCAMB through their Python wrapper (EFTCAMB flags and model
keys pass through; IA where the build has it). CLASS/hi_class through classy
(it gives every cross, T/E/φ × galaxies included; the executable does not); the
build is read to find what it supports: tabulated per-bin n(z) (`selection =
cosmosis`), IA and a separate lensing n(z) (Euclid-modified CLASS), polynomial
bias. Plain CLASS has none of these, so for tabulated bins use a modified build
or CAMB. CLASS output is converted to Bobby's convention: D_ℓ, CMB lensing
times [ℓ(ℓ+1)]^(p/2), shear = ¼[ℓ(ℓ+1)]²-type factor (ℓ−1)ℓ(ℓ+1)(ℓ+2)/4 on the
lensing potential, IA cross terms added.

**Running.** One process per point (`worker.py`, which needs only numpy and the
code's wrapper), OMP threads per point, points already on disk skipped, failures
retried twice. Memory: with `memory_per_worker_gb: "auto"` one point runs alone
until the first has finished, then as many as fit in the memory free (2 GB kept;
a CAMB point with 13+13 windows at ℓ_max 1500 takes ~10 GB); below 1.5 GB free
the newest point is stopped and requeued.

**Output.** The grid folders and files of §3, `supernovae/<param>.npy` (rows:
the ε list with 0) and `z.npy`, `grid_meta.json` (cosmology, σ8 of the fiducial,
bias and magnification coefficients, model and nuisance fiducials, the kind of
every W field, ε, the code and its capabilities, the full spec), and
`examples/<name>.json`, a Bobby config for the grid, listed in step 1 of the
GUI (and opened by "Open in Bobby" on the grid page). Bobby reads the
counts/lensing kind of each bin and the IA fiducials from `grid_meta.json`.

**Tests** (`tests/test_gridmaker.py`): stepping rules, file names, presets, and the analytic n(z) against
direct integration of the published formula.

## 15. Outputs (`output_dir`)

| file | content |
|---|---|
| `fishers/<case>.npz` | params, fiducials, Fish_Gauss, dFish_SSC, Fish_tot, Fish_prior, Fish_cl, Fish_sn, fixed, probes, add_cases, inversion, config |
| `sigma_summary.csv` | σ Gaussian, with SSC, final (SSC + priors), relative |
| `derivatives/cl_<tag>.npz` | derivative cube and signature |
| `intermediates/S_*.npy` | PySSC S matrices |
| `covariance/<case>.npz` | `fc.covariance(..., save=True)` |
| `bias/<case>.npz`, `bias/<comparison>/<case>.npz` | §13 quantities: unprefixed = main metric, `truth_*` / `analysis_*` per metric |
| `bias_summary.csv` | one row per case, metric and parameter |
| `comparisons/<name>/` | each analysis model's forecast |
| `comparison.csv` | `compare_with` result |
| `<export.dir>/*_with_SSC.npy` | `export` products |
| `plots/` | figures of the run (`plots.make`, or `make_plots.py`) |
| `config_used.json` | the configuration with defaults filled in |

## 16. Validation

The automatic tests (`python -m pytest tests`) check, on synthetic spectra, the Fisher matrix against the
formulas written out, the inversion methods against each other, a Fisher bias that must return a known
parameter shift, priors, the f_sky rules and the SSC update, scale cuts, the change of basis, and the grid
maker's stepping rules and n(z). With the demo grid present, they also compute through the desktop window and
compare with a plain forecast.
