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

**Probes**
- CMB temperature, polarisation and lensing; tomographic galaxy clustering and weak lensing; every cross-spectrum.
- Supernova Hubble diagrams: DES-SN5YR, Pantheon+ or your own sample, as observed or rescaled to a future survey.
- Any combination as named *cases*: drop probes, bins, cross-correlations or single spectra, or add independent data sets.

**Scale cuts and noise**
- Multipole ranges per probe or per bin, from a fixed k_max, or from a k_max(z) set by the linear power spectrum.
- Scans of a scale cut, with automatic selection by Δχ² or by the parameter bias it causes.
- Shot, shape, white + beam or constant noise, or noise curves from a file.

**Derivatives**
- Polynomial fits, finite differences on any stencil, Newton divided differences, or precomputed derivatives, chosen per parameter.

**Covariance and inversion**
- Gaussian covariance with several f_sky rules, including surveys that overlap only partly.
- A fast analytic inverse, plus general methods from NumPy to exact rational and 50-digit arithmetic.
- Super-sample covariance through [PySSC](https://github.com/fabienlacasa/PySSC) or Spaceborne.

**Beyond error bars**
- Fisher bias: how far the best fit moves when the model leaves something out, and how much of the difference a parameter shift can hide.
- Gaussian and BBN priors, external Fisher matrices, change of parameter basis.
- Signal-to-noise per probe pair, conditioning and stability checks, triangle plots and other figures.

**Grids of spectra**
- A grid maker for CAMB, EFTCAMB, CLASS and hi_class, including modified-gravity parameters. It resumes where it stopped and manages memory.
- The Euclid photometric survey of [Ilić et al. 2022](https://arxiv.org/abs/2106.08346) as a preset, with its analytic n(z).

Every option, with its allowed values and default, is in [FEATURES.md](FEATURES.md).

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
