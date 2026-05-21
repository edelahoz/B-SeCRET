---
title: "B-SeCRET GPU Acceleration — Change Summary"
author: "B-SeCRET Development"
date: "2026-05-21"
geometry: margin=2.5cm
fontsize: 11pt
highlight-style: tango
toc: true
toc-depth: 3
numbersections: true
---

# Overview

This document describes a parallel GPU implementation added to B-SeCRET that
accelerates MCMC-based component separation using JAX and BlackJAX.  **All
original files are left completely unchanged.**  The GPU path is a separate set
of four new files plus one project configuration file.

## Design principle

| Original (CPU) | GPU counterpart |
|---|---|
| `parametric_models.py` | `parametric_models_jax.py` |
| `MCMC.py` | `MCMC_jax.py` |
| `model.py` | `model_jax.py` |
| `fitter.py` | `fitter_jax.py` |
| *(none)* | `pyrightconfig.json` |

The GPU path replaces emcee's affine-invariant ensemble sampler with BlackJAX
NUTS (No-U-Turn Sampler), and uses `jax.vmap` to run all pixels simultaneously
on the GPU in a single compiled kernel instead of the sequential / MPI
per-pixel loop.

## Key trade-offs

| Property | Original (emcee) | GPU (BlackJAX NUTS) |
|---|---|---|
| Sampler | Affine-invariant ensemble | NUTS (gradient-based) |
| Parallelism | MPI / multiprocessing | `jax.vmap` on GPU |
| Gradients | Not needed | Auto-diff (free via JAX) |
| Effective sample size | Lower per step | Higher per step |
| Warmup | Per-pixel (walkers) | Once on pixel 0, shared |
| Full covariance likelihood | Yes | Not yet implemented |
| Cluster fitting | Yes | Not yet implemented |

## Installation

```bash
# GPU (CUDA 12):
pip install "jax[cuda12]" blackjax

# CPU-only (testing / development):
pip install jax blackjax
```

---

# New files

## `pyrightconfig.json`

Tells Pyright (the static type-checker used by VS Code and other IDEs) to
resolve imports from the project's virtual environment so that `jax`,
`blackjax`, and `scipy` are recognised without errors.

```json
{
  "venvPath": ".",
  "venv": "venv",
  "pythonVersion": "3.14"
}
```

---

## `src/BSeCRET/parametric_models_jax.py`

JAX-compatible sky component models.  Each function is a direct port of its
counterpart in `parametric_models.py`, replacing `numpy` with `jax.numpy` so
that the functions are traceable by `jax.jit`, `jax.grad`, and `jax.vmap`.

### Changes from the original

* `import numpy as np` → `import jax.numpy as jnp`
* `np.errstate` context manager removed (JAX handles NaN/Inf gracefully)
* `**kwargs` renamed to `**_kwargs` (unused catch-all kept for call-signature
  compatibility; underscore suppresses linter warnings)
* `nu` parameter of `get_cmb_jax` renamed to `_nu` (CMB is
  frequency-independent; parameter exists for interface uniformity)
* `get_ame_IAC_jax` requires a pre-computed `ame_factor` float argument
  because `astropy.units` conversions are not JAX-traceable.

### Functions

```python
get_powlaw_jax(nu, a, beta, nu_ref=1.0, uds_conv=1.0, **_kwargs)
```
Power-law emission: $a \cdot (\nu / \nu_\text{ref})^\beta \cdot u$.

```python
get_powlawcurv_jax(nu, a, beta, curv, nu_ref=1.0, nu_c=None,
                   uds_conv=1.0, **_kwargs)
```
Curved power-law: $a \cdot (\nu/\nu_\text{ref})^{\beta + c \ln(\nu/\nu_c)}$.

```python
get_cmb_jax(_nu, cmb, uds_conv=1.0, **_kwargs)
```
Frequency-independent CMB amplitude.

```python
get_mbb_jax(nu, a, beta, T, nu_ref=1.0, uds_conv=1.0, **_kwargs)
```
Modified black-body: $a \cdot (\nu/\nu_\text{ref})^\beta \cdot B(\nu,T)/B(\nu_\text{ref},T)$.

```python
get_ame_IAC_jax(nu, a, nu_peak, sigma, ame_factor, uds_conv=1.0, **_kwargs)
```
IAC spinning-dust model.  `ame_factor` must be pre-computed:

```python
import astropy.units as unit
ame_factor = (
    (1 * unit.Jy / unit.sr)
    .to(unit.K, equivalencies=unit.brightness_temperature(nu_peak * unit.GHz))
    .value * 1e6
)
```

```python
get_draine_jax(nu, a, T_e, uds_conv=1.0, **_kwargs)
```
Free-free (Draine) emission in antenna units.

---

## `src/BSeCRET/MCMC_jax.py`

Core JAX + BlackJAX MCMC module.  Provides JAX-traceable prior building
blocks, a Gaussian log-likelihood, a log-posterior, and the main
`run_mcmc_pixels` function that runs all pixels simultaneously via `jax.vmap`.

### JAX-traceable prior functions

The original `Prior` class uses Python `if/else` which cannot be traced by
JAX.  Replacements use `jnp.where`:

```python
def log_positive_jax(value)
def log_uniform_jax(value, vmin, vmax)
def log_gaussian_jax(value, mean, std)
def log_gaussian_positive_jax(value, mean, std)
def log_uniform_gaussian_jax(value, vmin, vmax, mean, std)
```

### `make_prior_jax(prior_list)`

Builds a JAX-traceable log-prior function from a B-SeCRET prior spec list
(same format as `Prior.__init__`).  Groups of parameters sharing a prior are
handled via `jnp.sum` over the vectorised function output.

```python
prior_fn = make_prior_jax([
    ([0], "positive"),           # amplitude > 0
    ([1], "uniform", -4.0, 0.0), # beta in [-4, 0]
    ([2], "gaussian", 20.0, 5.0),# T ~ N(20, 5)
])
log_prob = prior_fn(theta)  # JAX-traceable scalar
```

### `log_likelihood_jax(theta, x, y, err, model_fn)`

Diagonal-covariance Gaussian log-likelihood (constant terms omitted):

$$\ln \mathcal{L} = -\frac{1}{2} \sum_i \left(\frac{y_i - m_i(\theta)}{\sigma_i}\right)^2$$

### `log_posterior_jax(theta, x, y, err, model_fn, prior_fn)`

Returns $\ln P(\theta) + \ln \mathcal{L}(\theta)$, or $-\infty$ when the
prior is $-\infty$ (rejection without evaluating the likelihood).

### `run_mcmc_pixels(key, theta_inits, x, y_all, err_all, model_fn, prior_fn, n_warmup, n_samples)`

Main GPU function.  Two-phase approach:

**Phase 1 — Warmup (sequential, pixel 0 only):**
`blackjax.window_adaptation` adapts the NUTS step size and diagonal mass
matrix using pixel 0 as a reference.  Adapted hyperparameters are reused for
all pixels.

**Phase 2 — Sampling (`jax.vmap`, all pixels simultaneously):**

```python
all_samples = jax.vmap(sample_one_pixel)(
    pixel_keys,    # (n_pixels,)   independent PRNG keys
    theta_inits,   # (n_pixels, n_params)
    y_all,         # (n_pixels, n_freqs)
    err_all,       # (n_pixels, n_freqs)
)
# → (n_pixels, n_samples, n_params)
```

Inside `sample_one_pixel`, `jax.lax.scan` steps the NUTS kernel `n_samples`
times, producing a single Markov chain per pixel.

**Returns:** `(params, std_params, all_samples)` with shapes
`(n_pixels, n_params)`, `(n_pixels, n_params)`, `(n_pixels, n_samples, n_params)`.

---

## `src/BSeCRET/model_jax.py`

JAX-compatible counterparts of `Model` and `Prior` from `model.py`.

### `ModelJAX`

Accepts the same constructor as `Model`:

```python
model = ModelJAX(
    d_comp   = {'sync': get_powlaw_jax, 'dust': get_mbb_jax},
    fixed_pars = {'sync': {'nu_ref': 23.0}, 'dust': {'nu_ref': 353.0}},
)
```

Parameter name / index introspection is identical to `Model` (uses
`inspect.signature`).  The `_cond` filter is updated to exclude
`VAR_POSITIONAL` and `VAR_KEYWORD` parameter kinds (not just names), fixing an
edge case where `**_kwargs` was incorrectly included as a sampled parameter.

#### `generate_model(fixed_theta=None, fit_par=None)`

Returns a JAX-traceable `model_fn(nu, theta_fit)`:

* With no arguments: all parameters are free; `theta_fit` is the full
  parameter vector.
* With `fit_par` (boolean mask) and `fixed_theta`: `theta_fit` contains only
  the free parameters.  Fixed values are baked in via `jnp.ndarray.at[].set()`
  and are constant under JIT/vmap.

Component parameters are extracted as `[theta[i] for i in idx_par[comp]]`
(Python list of traced JAX scalars, valid under `jax.vmap`) and unpacked as
positional arguments to each component function.

#### `generate_prior(prior_list, fit_par=None)`

Builds a JAX-traceable prior function.  When `fit_par` is given, prior indices
are remapped from full-parameter space to fitted-parameter subspace.

### `PriorJAX`

Drop-in counterpart of `Prior`.  Same constructor signature.

```python
prior = PriorJAX(prior_list, parnames=model.parnames)
prior_fn = prior.generate_prior()   # or prior.generate_prior(fit_par=mask)
```

Static methods (`log_positive`, `log_uniform`, etc.) are provided for API
parity and delegate to the JAX-traceable building blocks in `MCMC_jax.py`.

---

## `src/BSeCRET/fitter_jax.py`

GPU-accelerated counterpart of `Fitter`.  Same constructor signature; same
`fit_parameters` output shape `(n_params, n_pixels)`.

```python
fitter = FitterGPU(
    signal             = sky_maps,       # (n_freqs, n_pixels)
    model_func         = model_fn,       # from ModelJAX.generate_model()
    freqs              = freqs,
    sigma              = noise,
    initial_parameters = theta0,
    prior_func         = prior_fn,       # from PriorJAX.generate_prior()
    nside              = 64,
    seed               = 0,
)
values, stds = fitter.fit_parameters(n_warmup=500, n_samples=1000)
```

### What `fit_parameters` does internally

1. Converts `signal` from `(n_freqs, n_pixels)` → `(n_pixels, n_freqs)` for JAX
2. Broadcasts `sigma` to `(n_pixels, n_freqs)` (handles all shapes that `Fitter` accepts)
3. Calls `run_mcmc_pixels` — one GPU kernel for all pixels
4. Transposes results back to `(n_params, n_pixels)` to match `Fitter` output
5. Writes into a full-map array at `self.indices` (HEALPix convention preserved)

### Differences from `Fitter.fit_parameters`

| `Fitter` parameter | `FitterGPU` equivalent |
|---|---|
| `n_walkers`, `n_runs`, `n_discard` | `n_warmup`, `n_samples` |
| `emcee_par`, `n_cores` | *(not needed — GPU handles parallelism)* |
| `mpi`, `rank`, `size`, `comm` | *(not supported — split pixels manually across nodes)* |
| `iter_fixed_theta` | Bake into `model_func` via `ModelJAX.generate_model(fixed_theta=..., fit_par=...)` |
| `clusters` | Not yet implemented |
| `cov_mat` (full covariance) | Not yet implemented |

---

# End-to-end usage example

```python
import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

from BSeCRET.parametric_models_jax import get_powlaw_jax, get_mbb_jax
from BSeCRET.model_jax import ModelJAX, PriorJAX
from BSeCRET.fitter_jax import FitterGPU

jax.config.update("jax_enable_x64", True)

freqs = np.array([23., 33., 44., 70., 100., 143., 217., 353.])  # GHz

# 1. Build the JAX sky model
model = ModelJAX(
    d_comp     = {'sync': get_powlaw_jax, 'dust': get_mbb_jax},
    fixed_pars = {'sync': {'nu_ref': 23.0}, 'dust': {'nu_ref': 353.0}},
)
model_fn = model.generate_model()
# model.parnames → ['a_s', 'beta_s', 'a_d', 'beta_d', 'T_d']

# 2. Build the JAX prior
prior = PriorJAX(
    prior_list = [
        (['a_s', 'a_d'], 'positive'),
        (['beta_s'],      'uniform', -5.0, 0.0),
        (['beta_d'],      'uniform',  0.0, 3.0),
        (['T_d'],         'gaussian_positive', 20.0, 5.0),
    ],
    parnames = model.parnames,
)
prior_fn = prior.generate_prior()

# 3. Create synthetic observations (replace with real data)
n_pixels    = 12 * 64 ** 2          # nside=64 full sky
true_theta  = np.array([10., -3.1, 5., 1.6, 20.])
true_signal = np.array(model_fn(jnp.array(freqs), jnp.array(true_theta)))
rng         = np.random.default_rng(0)
sky_maps    = (true_signal[:, None]
               + rng.normal(0, 0.5, (len(freqs), n_pixels)))
noise       = np.full((len(freqs), n_pixels), 0.5)
theta0      = np.tile(true_theta, (n_pixels, 1)).T  # (n_params, n_pixels)

# 4. Fit all pixels on the GPU
fitter = FitterGPU(
    signal             = sky_maps,
    model_func         = model_fn,
    freqs              = freqs,
    sigma              = noise,
    initial_parameters = theta0,
    prior_func         = prior_fn,
    nside              = 64,
    seed               = 0,
)
values, stds = fitter.fit_parameters(n_warmup=500, n_samples=1000)
# values.shape → (5, 49152)   [n_params × n_pixels]
# stds.shape   → (5, 49152)
```

---

# Validation result

Tested on 10 synthetic pixels (synchrotron + thermal dust model):

| Parameter | True | Recovered (pixel 0) |
|---|---|---|
| $a_\text{sync}$ | 10.000 | 10.085 |
| $\beta_\text{sync}$ | -3.100 | -3.209 |
| $a_\text{dust}$ | 5.000 | 5.575 |
| $\beta_\text{dust}$ | 1.600 | 1.813 |
| $T_\text{dust}$ | 20.000 | 20.925 |

10 pixels, 200 warmup steps, 300 samples each, run in a single `jax.vmap` call.
Residuals are within $1\text{–}2\sigma$ of the injected noise level (0.5 per channel).
