<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo_dark.png">
    <img src="docs/logo.png" alt="Bobby: Fisher forecasts, one move ahead" width="560">
  </picture>
</p>

**Bobby** computes Fisher forecasts for cosmology: CMB, galaxy clustering, weak lensing, all their
cross-correlations, and supernovae. One JSON file describes a forecast; you run it from the command line,
from Python, or in a desktop window.

*Why Bobby? Because a Fisher matrix deserves a Bobby Fischer: both are about seeing the outcome before the
game is played.*

- [Features](#features)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Your own forecast](#your-own-forecast)
- [Graphical interface](#graphical-interface)
- [Making grids of spectra](#making-grids-of-spectra)
- [What is computed](#what-is-computed)
- [Repository layout](#repository-layout)
- [The 2024 version](#the-2024-version)

## Features

[Probes](#probes) · [Data vector](#data-vector) · [Scale cuts](#scale-cuts) · [Noise](#noise) ·
[Derivatives](#derivatives) · [Covariance](#covariance) · [Matrix inversion](#matrix-inversion) ·
[Super-sample covariance](#super-sample-covariance) · [Priors and parameters](#priors-and-parameters) ·
[Fisher bias](#fisher-bias) · [Diagnostics and figures](#diagnostics-and-figures) ·
[Grid maker](#grid-maker) · [Desktop window](#desktop-window) · [Reproducibility](#reproducibility)

This is an overview. Every option, with its allowed values and default, is in [FEATURES.md](FEATURES.md).

### Probes

| probe | fields | notes |
|---|---|---|
| CMB | temperature, E-mode polarisation, lensing | several experiments can sit in one file (e.g. Planck and a ground-based survey) |
| Galaxy clustering | any number of tomographic bins | galaxy bias as a polynomial in z or one value per bin; magnification bias |
| Weak lensing | any number of tomographic bins | optional multiplicative shear bias per bin, with analytic derivatives; intrinsic alignments when the Boltzmann code has them |
| Supernovae | Hubble diagram | DES-SN5YR, Pantheon+ or your own redshifts and covariance; as observed, or rescaled to a future number of supernovae with chosen systematics; free magnitude offset |

All cross-correlations between the CMB, clustering and lensing fields are included by default.

### Data vector

A forecast holds any number of named *cases*, each a combination of probes. For each case you can:

- drop the cross-correlations between two probes, or between the bins of one probe;
- keep or drop single spectra by pattern (`"TxT"`, `"W1xW14"`, `"Tx*"`), or whole bins;
- set the multipole range of a single spectrum, or cap all of them;
- add the Fisher matrices of independent cases (e.g. a large-scale and a small-scale CMB experiment).

### Scale cuts

- **Flat** ℓ ranges, per probe or per bin.
- **Fixed k_max**, turned into an ℓ_max for each bin from its redshift, in h/Mpc or 1/Mpc.
- **Redshift-dependent k_max(z)** from the linear power spectrum, with a threshold on the density variance σ(R) or on the linear displacement. It can follow the growth of a modified-gravity model.
- **Named sets** of cuts (e.g. pessimistic and optimistic) in one file, chosen case by case.
- **Scans**: recompute the errors for a list of cuts, and pick the most aggressive one that keeps Δχ² or the parameter bias below a limit, with optional bisection.

### Noise

Shot noise from the galaxy density, shape noise, white noise with a Gaussian beam, a constant value, no noise, or
curves from a file. Any of them can be scaled by a factor.

### Derivatives

- **Polynomial fit** of any order through the steps around the fiducial, with the quality of the fit reported.
- **Finite differences** on any stencil, including unevenly spaced steps.
- **Newton divided differences**, an independent computation of the same estimate.
- **Precomputed** derivatives, or a fit to one-off runs at absolute offsets, for parameters whose fiducial is near zero.

The method and the steps can differ from one parameter to another, and a figure compares the methods. Derivatives
are saved and reused until the grid or the settings change.

### Covariance

- Gaussian covariance of all auto- and cross-spectra, or a covariance supplied with your own tables of spectra.
- Five ways to treat the sky fractions of surveys with different footprints: `geom` (geometric mean), `min`, `overall` (one value), `overlap` (from the area the maps share) and `split` (one Fisher matrix per sky region, summed).

### Matrix inversion

- **`field`**, the default: an exact analytic inverse built from the small covariance of the fields. It is the fastest method, and Bobby says when a case cannot use it and what it uses instead.
- **Double precision**: `numpy_inv`, `numpy_pinv`, `svd`, `cholesky`, `solve`, with optional rescaling to unit diagonal.
- **High precision**: `mpmath` and `mpmath_pseudo`, ball arithmetic with a chosen number of digits (`SFX_method`), and exact rational arithmetic (`flint`).

Slow inverses are saved, so changing a parameter or a prior does not repeat them. Parameters that a case does not
constrain are left out and listed, and exact degeneracies are detected and reported.

### Super-sample covariance

Added through a Woodbury update, with the variance of the background mode from one of:

- [PySSC](https://github.com/fabienlacasa/PySSC);
- Spaceborne's σ²_b(z₁, z₂) on the same redshift kernels;
- a file you computed elsewhere;
- a full Spaceborne calculation with its own responses, to which Bobby adds CMB lensing.

These need the external codes, and the first two also need kernels and responses that you supply
([formats](data/README.md)).

### Priors and parameters

- Gaussian priors on single parameters, a BBN prior on Ω_b h², or a whole external Fisher matrix, matched by parameter name. Results are saved with and without priors.
- Any parameter can be fixed or varied without recomputing the spectra.
- Change of basis from (ω_b, ω_c, H₀, A_s, n_s) to (Ω_b, Ω_m, H₀, σ₈, n_s).

### Fisher bias

What happens if the data follow one model and you fit another? Bobby computes:

- the shift of every best-fit parameter, in absolute terms and in units of its error;
- the total χ² difference between the models, and the fraction a parameter shift can absorb;
- the significance that remains after the fit, and how closely each parameter mimics the difference;
- the contribution of each multipole and each spectrum.

The true model can be another grid, a file of spectra, or a known shift used as a self-test. Several simplified
models can be compared with one truth in a single run.

### Diagnostics and figures

- Signal-to-noise per pair of probes, alone, given the other spectra, or marginalised over their amplitudes.
- Conditioning of each Fisher matrix, and a stability check with a second inversion method.
- Errors as a function of ℓ_max, and comparison with reference Fisher matrices.
- Figures: triangle plot, error bars, correlation matrix, spectra with noise, derivatives, comparison of derivative methods, information against ℓ_max, covariance, super-sample impact, Fisher bias, and supernova derivatives.

### Grid maker

- Runs **CAMB, EFTCAMB, CLASS or hi_class** at every step from one JSON file, and writes a starting forecast for the finished grid.
- Varies standard parameters, w₀ and w_a, neutrino mass, galaxy and magnification bias, intrinsic alignments, photo-z shifts, and any parameter of a modified-gravity model. σ₈ can be held fixed at each step.
- Ready-made models: ΛCDM, w₀w_a, Horndeski α_B, and Jordan–Brans–Dicke.
- Ready-made surveys: the Euclid photometric survey of [Ilić et al. 2022](https://arxiv.org/abs/2106.08346), and a 10-bin version with intrinsic alignments, magnification and relativistic terms. Your own n(z) files work too.
- Resumes where it stopped, retries failed points, and limits parallel runs to the memory available.

### Desktop window

- Build a forecast in five steps: data, data vector, survey settings, parameters, numerics.
- Pick spectra by clicking on a matrix of all of them, and edit the ℓ range of each bin.
- Compute in the background with progress bars, and overlay any number of saved Fisher matrices.
- Fix parameters, add priors or lower ℓ_max, and see the contours update without a new computation.
- Compute the bias between two models, scan scale cuts, and make grids without leaving the window.
- Save the set-up as JSON and rerun it from the command line. A browser version is included.

### Reproducibility

- One JSON file defines the whole forecast. It is checked before anything runs, and misspelled options are errors with a suggestion.
- `--check` describes the forecast in words, and every run saves the configuration it used, with all defaults filled in.
- Each stage can be run on its own; changing a setting recomputes only what depends on it.

## Installation

Bobby needs Python 3.10 or later. Install it from a clone, in a fresh environment:

```bash
git clone https://github.com/GFrittoli/Bobby.git
cd Bobby
python -m venv .venv
source .venv/bin/activate
pip install -e ".[gui,grids,test]"
```

Keep the `-e`: Bobby reads its example configurations from the cloned folder. The extras are optional:

| extra | installs | for |
|---|---|---|
| `gui` | PySide6 | the desktop window |
| `grids` | CAMB | making grids of spectra |
| `web` | Panel, Bokeh | the browser version of the interface |
| `test` | pytest | the tests |

Check the installation:

```bash
python -m pytest tests
```

**Optional codes**, installed separately:

- **EFTCAMB, CLASS or hi_class** for grids beyond plain CAMB. Give the folder of your build in the grid spec (`"code": {"name": "eftcamb", "path": "/path/to/eftcamb"}`).
- **PySSC and classy** for the super-sample covariance. Set `ssc.pyssc_dir`, or `$PYSSC_DIR` when you use `start_bobby.sh`.
- **Spaceborne**, in its own environment, for the alternative super-sample covariance (`ssc.spaceborne_python`, `ssc.spaceborne_main`).

**No data files are included.** The demo below needs none. Tabulated noise curves, super-sample kernels and
responses, and supernova samples are inputs you supply; [data/README.md](data/README.md) describes their formats.

## Quick start

The demo is a small Euclid-like survey (3 of the 10 redshift bins, ℓ ≤ 600) with CMB temperature and polarisation.

**1. Make the grid of spectra** with CAMB: 33 cosmologies, about 3 minutes on an 8-core laptop. If you
interrupt it, run it again to resume. Add `--workers 1` to go easier on the machine.

```bash
python make_grid.py configs/grids/demo.json
```

**2. Check the forecast.** This describes the set-up in words and computes nothing.

```bash
python run_forecast.py configs/demo.json --check
```

**3. Run it.** Errors, Fisher matrices and figures go to `outputs/demo/`.

```bash
python run_forecast.py configs/demo.json
```

The demo shows how Bobby works; its numbers are not a Euclid forecast.

The same from Python:

```python
from bobby import Forecast

fc = Forecast("configs/demo.json")
fc.describe()                      # the set-up in words
fc.errors()                        # runs the stages it needs
fc.summary()                       # table of marginalised errors

fc.set(derivatives={"method": "finite_difference", "stencil": 5})
fc.errors()                        # recomputes only what changed
fc.plots()
```

## Your own forecast

Copy [configs/TEMPLATE.json](configs/TEMPLATE.json), which explains every option in place, and keep the
blocks you need. The main ones:

| block | says |
|---|---|
| `model` | the parameters and their fiducial values (`null` reads them from the grid) |
| `theory` | the grid of spectra, or tables of spectra and derivatives |
| `probes` | the fields, sky fraction, multipole range and noise of each survey |
| `cases` | the combinations of probes to forecast |
| `covariance`, `derivatives`, `fisher` | the numerical methods |
| `ssc`, `priors`, `bias` | optional: super-sample covariance, priors, Fisher bias |

Misspelled keys are errors, with a suggestion. Single options can be changed for one run:

```bash
python run_forecast.py configs/demo.json --cases 3x2pt --set derivatives.stencil=3 --no-plots
```

## Graphical interface

```bash
python gui.py
```

The window opens on the demo (make its grid first) or on a file you name (`python gui.py my_forecast.json`).
Build a forecast in five steps on the left, compute it, and compare Fisher matrices on the right. You can pick
single spectra on a matrix of all of them, scan scale cuts, compute the bias between two models, and save the
set-up as a JSON for `run_forecast.py`. `python gui.py --web` opens the browser version instead.

## Making grids of spectra

Derivatives come from spectra computed at small steps around the fiducial cosmology. The grid maker runs the
Boltzmann code for every step, and writes a starting forecast configuration in the grid's `examples/` folder.

```bash
python make_grid.py --presets                                # models and surveys available
python make_grid.py configs/grids/euclid_ilic2022.json --dry-run
```

`configs/grids/euclid_ilic2022.json` is the full 10 + 10 bin survey × CMB. Its redshift distribution is the
analytic one used for the Euclid forecasts,

$$n(z) \propto \left(\frac{z}{z_0}\right)^{2} \exp\left[-\left(\frac{z}{z_0}\right)^{3/2}\right], \qquad z_0 = \frac{0.9}{\sqrt{2}},$$

in ten equally populated bins, with photometric errors of 0.05(1+z) and 10% outliers
([Blanchard et al. 2020](https://arxiv.org/abs/1910.09273), Eqs. 113–115; [Ilić et al. 2022](https://arxiv.org/abs/2106.08346)).
Plain CAMB has no intrinsic alignments, so this preset leaves them out. This grid is much heavier than the
demo, in both time and memory.

## What is computed

For angular power spectra $C_\ell$ with covariance $\mathrm{Cov}_\ell$, the Fisher matrix is

$$F_{ij} = \sum_\ell \frac{\partial C_\ell^{T}}{\partial\theta_i}\,\mathrm{Cov}_\ell^{-1}\,\frac{\partial C_\ell}{\partial\theta_j},
\qquad
\mathrm{Cov}(C^{AB}_\ell, C^{CD}_\ell) = \frac{\tilde C^{AC}_\ell \tilde C^{BD}_\ell + \tilde C^{AD}_\ell \tilde C^{BC}_\ell}{(2\ell+1)\,f_{\rm sky}},$$

where $\tilde C = C + N$ includes the noise. Independent data sets and priors add to $F$, and the marginalised
error on $\theta_i$ is $\sqrt{(F^{-1})_{ii}}$. If the data follow another model, whose spectra differ by $\Delta C_\ell$,
the best fit moves by

$$\Delta\theta = F^{-1}B, \qquad B_i = \sum_\ell \frac{\partial C_\ell^{T}}{\partial\theta_i}\,\mathrm{Cov}_\ell^{-1}\,\Delta C_\ell .$$

## Repository layout

| path | content |
|---|---|
| `run_forecast.py`, `make_grid.py`, `make_plots.py`, `gui.py` | the programs you run |
| `bobby/` | the code; `bobby/gridmaker/` makes grids, `bobby/gui/` is the interface |
| `configs/` | the demo, the commented template, and grid specs |
| `data/` | where your own input files can go, and their formats |
| `tests/` | the tests |
| `FEATURES.md` | the full reference |

## The 2024 version

This is a rewrite. The first Bobby (`Fisher_Matrix.py`, `Classes.py` and its tutorials) is kept under the tag
[`v0-legacy`](https://github.com/GFrittoli/Bobby/tree/v0-legacy).

## Licence and contact

Bobby is free software under the [GNU GPL v3](LICENSE). Questions and bug reports are welcome in the
[issues](https://github.com/GFrittoli/Bobby/issues).
