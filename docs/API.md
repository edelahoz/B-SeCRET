# B-SeCRET API reference

B-SeCRET performs pixel-based Bayesian parametric component separation. The
usual workflow is:

1. Define one or more component functions.
2. Build a [`Model`](#bsecretmodel) and obtain its generated model function.
3. Build a [`Prior`](#bsecretprior) and obtain its generated prior function.
4. Pass those functions, maps, frequencies, and uncertainties to
   [`Fitter`](#bsecretfitter).

The package uses GHz for frequencies. Map-like arrays generally use frequency
as the first axis and pixel as the last axis. For polarization, `sp="QU"`
means that amplitudes are represented for Q and U.

## `BSeCRET.model`

### `Model`

Builds a composite spectral model from named component functions. Required
function parameters are inspected to construct parameter names automatically.

```python
model = BSeCRET.Model(
    {"cmb": cmb_function, "dust": dust_function},
    sp="QU",
    fixed_pars={"cmb": {}, "dust": {"nu_ref": 402}},
)
model_func = model.generate_model()
```

Important attributes:

- `components`: component names in insertion order.
- `comp_models`: mapping from component name to callable.
- `parameters`: parameter names grouped by component.
- `idx_par`: integer indices selecting each component’s parameters from `theta`.
- `parnames`: complete ordered parameter-name list.
- `sp`: Stokes components being fitted, for example `"I"` or `"QU"`.
- `fixed_pars`: fixed keyword arguments passed to component functions.
- `subsets`: optional named parameter subsets.

#### `Model.__init__(d_comp, sp=None, d_sys=None, subsets=None, fixed_pars=None, **kwargs)`

Initializes a model. `d_comp` must be a dictionary whose values are callable
component functions. Each function must have frequency as its first argument
and required model parameters after it. Optional parameters are treated as
fixed configuration rather than fitted parameters.

`d_sys` is reserved for systematic models and is not currently a working
public pathway. `subsets` maps subset names to lists of parameter names and
must cover exactly the model parameters.

#### `Model.generate_model(subset=None, fit_clusters=False, **kwargs)`

Returns a callable with the interface
`model_func(freqs, theta, cond_theta=None, ...)`. It sums the component
emissions and applies fixed parameters. When a subset is selected, fitted and
conditional parameters are combined before evaluating the components.

The returned callable is what should be passed to `Fitter`.

#### `Model.get_fit_par(subset=None)`

Returns a boolean mask identifying the parameters in a named subset. If no
subsets were configured, it returns an all-true mask.

#### `Model.subsets`

Property validating and storing parameter subsets. A `ValueError` is raised if
the union of subset parameters differs from `Model.parnames`.

#### `Model._cond(parameter)`

Internal predicate used during signature inspection. It selects required
parameters while ignoring optional parameters and `*args`/`**kwargs`.

### `Prior`

Associates parameter names with log-prior functions.

```python
prior = BSeCRET.Prior([
    ("beta_d", "gaussian", [1.54 - 2, 0.1]),
    ("T_d", "uniform_gaussian", [5, 60, 20, 3]),
], model.parnames)
prior_func = prior.generate_prior()
```

Each entry is `(parameter_name, prior_name_or_callable, arguments)`. The
arguments are stored as one list/tuple and expanded when the prior is called.
Custom functions receive the selected parameter values followed by the
arguments in that list.

#### `Prior.__init__(prior_list, parnames, **kwargs)`

Builds the internal list of parameter-index/prior-function/argument triples.
Built-in names are `positive`, `gaussian`, `gaussian_positive`, `uniform`, and
`uniform_gaussian`.

#### `Prior.generate_prior(fit_clusters=False, fit_par=None)`

Returns a callable with interface `prior_func(theta, cond_theta=None)`. It sums
the log-prior contributions. Non-finite results are interpreted by the MCMC
code as rejected samples.

#### Built-in prior functions

- `Prior.log_positive(value)`: zero for non-negative values, otherwise
  `-numpy.inf`.
- `Prior.log_gaussian(value, mean, std)`: Gaussian log density.
- `Prior.log_gaussian_positive(value, mean, std)`: Gaussian log density only
  for non-negative values.
- `Prior.log_uniform(value, vmin, vmax)`: zero inside the closed interval and
  `-numpy.inf` outside.
- `Prior.log_uniform_gaussian(value, vmin, vmax, mean, std)`: Gaussian density
  inside the closed interval and `-numpy.inf` outside.

## `BSeCRET.fitter`

### `Fitter`

Coordinates data preparation and MCMC sampling for independent pixels or
clusters of pixels.

Important attributes set during initialization:

- `signal`: observed map data.
- `freqs`: frequency array.
- `sigma`: standard deviations, either per frequency or per data element.
- `cov_mat`: covariance matrices, used when `sigma` is absent.
- `model_func`: generated model callable.
- `prior_func`: generated prior callable.
- `initial_parameters`: initial parameter values, shaped as parameter by pixel.
- `indices`: pixels to fit; defaults to all pixels for the supplied `nside`.
- `nside`: HEALPix resolution.
- `sp`: fitted Stokes components.

#### `Fitter.__init__(signal=None, model_func=None, freqs=None, sigma=None, cov_mat=None, initial_parameters=None, prior_func=None, indices=None, nside=None, sp="I", **kwargs)`

Stores the data and model configuration. Supply either `sigma` or `cov_mat`.
The MCMC model and prior are not evaluated until `fit_parameters()` is called.

#### `Fitter.fit_parameters(...)`

Runs the MCMC fit for each selected pixel or cluster. At minimum, provide
`n_runs`, `n_walkers`, `initial_parameters`, and either `sigma` or `cov_mat`.
`n_walkers` must be even. The method returns `(values, stds)` or
`(values, stds, chains)` when `return_chains=True`.

Relevant options:

- `n_discard`: burn-in samples to discard.
- `clusters`: optional list of pixel-index arrays.
- `n_cores`: local multiprocessing worker count.
- `mpi`, `rank`, `size`, `comm`: MPI execution controls.
- `emcee_par`: use multiprocessing inside the MCMC runner.
- `show_progress` and `show_global_progress`: progress display controls.

#### `Fitter.calculate_chi2(theta, cond_theta=None, cluster_idx=None, **kwargs)`

Evaluates the chi-squared statistic for the supplied parameters. Supports
diagonal uncertainties and covariance matrices. Returns one value per fitted
pixel or selected cluster.

#### `Fitter._distribute_inputs(theta, clusters=None, iter_fixed_theta=None, **kwargs)`

Internal serial data preparation. It moves the pixel axis to the leading axis,
constructs uncertainty arrays, and prepares per-pixel initial parameters.

#### `Fitter._distribute_inputs_mpi(theta_fit, rank, size, clusters=None, iter_fixed_theta=None, **kwargs)`

Internal MPI data preparation. It partitions pixels or clusters among ranks and
returns the local data and output arrays.

## `BSeCRET.parametric_models`

Component functions are designed to be passed to `Model`. `nu` is in GHz;
`uds_conv` is a multiplicative unit-conversion factor.

- `get_cmb(nu, cmb, uds_conv=1, ...)`: frequency-independent CMB amplitude.
- `get_powlaw(nu, a, beta, nu_ref=None, uds_conv=1, ...)`: power law
  `a * (nu / nu_ref)**beta`.
- `get_powlawcurv(nu, a, beta, curv, nu_ref=None, nu_c=None, uds_conv=1, ...)`:
  curved power law with frequency-dependent spectral index.
- `get_mbb(nu, a, beta, T, nu_ref=None, uds_conv=1, ...)`: modified
  blackbody normalized at `nu_ref`.
- `get_ame_IAC(nu, a, nu_peak, sigma, uds_conv=1, ...)`: IAC spinning-dust
  spectrum in antenna-temperature units.
- `get_ame_IAC_ref(nu, a, nu_peak, sigma, nu_ref=None, uds_conv=1, ...)`:
  IAC spinning-dust spectrum normalized at `nu_ref`.
- `get_draine(nu, a, T_e, EM=True, nu_ref=None, uds_conv=1, ...)`: free-free
  emission using the Draine approximation. If `EM=False`, `a` is interpreted
  as emission at `nu_ref`.
- `find_EM(a, nu, T_e)`: derives emission measure from a free-free amplitude.

All functions return NumPy-compatible arrays and support scalar or map-like
parameters where broadcasting permits.

## `BSeCRET.band_corrections`

- `broadcast_unit_conv(f)`: decorator that broadcasts frequencies and unit
  conversion factors for scalar, map, and Q/U inputs.
- `include_bandpass_correction(d_bandpass)`: decorator that evaluates a model
  across each bandpass and integrates it with the stored weights.
- `include_bandpass_unit_correction(d_bandpass)`: bandpass integration decorator
  that applies Astropy-backed thermodynamic-to-Rayleigh--Jeans normalization.
- `trapz(x, y)`: simple trapezoidal integral.
- `convert_units(unit1, unit2, nu)`: converts between `K_CMB`, `K_RJ`, and
  `Jysr` units using Astropy equivalencies, while retaining the legacy string
  interface used by the examples.

## `BSeCRET.GLS`

- `calculate_inv_noise_mat(sigma)`: builds inverse diagonal noise covariance
  matrices from standard deviations.
- `calculate_mixing_matrix(freqs, comp_models, pars, comp_idx, fixed_pars)`:
  evaluates unit-amplitude component spectra and returns a pixel/frequency/
  component mixing matrix.
- `calculate_weights(invs_noise_covmat, mixing_mat, sp="IQU", **kwargs)`:
  computes generalized least-squares weights for each pixel, Stokes component,
  and model component.

## `BSeCRET.MCMC`

- `log_likelihood(theta, iter_fixed_theta, x, y, err, model, ...)`: evaluates a
  Gaussian log-likelihood for diagonal errors or covariance matrices. Cluster
  mode has additional shape requirements.
- `log_posterior(theta, iter_fixed_theta, x, y, err, prior, model, ...)`:
  adds the prior and likelihood, returning `-numpy.inf` for rejected priors.
- `run_mcmc(...)`: initializes `emcee`, runs the sampler, removes walker
  outliers using a five-sigma rule, and returns medians, standard deviations,
  and optionally chains.

## `BSeCRET.IO`

- `read_par_map(path, parname, extension="", niter=None, read_std=False)`:
  reads one parameter HEALPix map and, optionally, its matching standard-
  deviation map.
- `read_maps(path, stds=True, parnames=None, extension="")`: reads a set of
  parameter maps into an array, optionally with standard-deviation maps.
- `write_out_maps(path, values, stds=None, parnames=None, extension="", indices=None, nside=None, clusters=None, niter=None, mpi=False, rank=None, **kwargs)`:
  writes parameter values and uncertainties as HEALPix FITS maps. When only a
  subset of pixels was fitted, unfit pixels are written as zeros.

## `BSeCRET.clusters`

- `get_equivalent_pixels(pix, nside_in, nside_out, in_nest=False, out_nest=False)`:
  converts pixel indices between HEALPix resolutions and ordering schemes.

## `BSeCRET.plot`

- `plot_chain(chain, theta, n_discard=None, parnames=None, start=0, save=False, extension="", title="")`:
  plots walker traces and fitted parameter values.
- `cornerplot(chain, n_discard, parameters=None, save=False, extension="", truths=None, fig=None, **kwargs)`:
  removes five-sigma walker outliers, flattens post-burn-in samples, and makes
  a corner plot with 16th, 50th, and 84th percentiles.

## `BSeCRET.systematic_models`

- `add_abs_cal(freqs, theta, signal, **kwargs)`: multiplies signal by
  calibration factors, supporting factors shaped like the signal or one per
  frequency.
- `get_comp_cc(comp, comp_model, theta, freqs, channels=None, ...)`: computes
  component colour corrections using `fastcc` and the bundled interpolation
  table.
- `get_comp_cc2(freqs, theta, comp, comp_model, channels=None, ...)`: cached
  variant of `get_comp_cc` for array inputs.
- `add_color_corr(freqs, theta, signal, path_cc=None, channels=None, idx_par=None, precomp_cc=False, **kwargs)`:
  computes and applies colour corrections to a signal. With `precomp_cc=True`,
  non-MBB corrections are supplied in `theta`.
- `np_cache(function)`: decorator that converts two NumPy-array arguments to
  hashable tuples and caches the wrapped function.

The systematic-model pathway is more specialized than the main notebook
workflow. In particular, `Model(d_sys=...)` remains unfinished and should not
be treated as a general public API without further validation.

## Bundled `fastcc` interface

The bundled code is adapted third-party code; attribution and citation details
are in [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

- `fastcc.fastcc(freq, alpha=False, td=False, bd=False, detector=False, debug=False, option=3, returnfreq=False)`:
  returns hard-coded colour corrections for supported Planck, WMAP, QUIJOTE,
  DIRBE, IRAS, and C-BASS bands. `alpha` is used for power laws; `td` and
  `bd` are used for modified blackbodies.
- `fastcc.fastcc_setup(freq, td=False, detector=False, debug=False, option=3)`:
  returns a callable correction function used by B-SeCRET systematic models.
- `fastcc.interpcc_setup(infile, band, td_limit=40, method=2)`:
  reads a precomputed FITS colour-correction grid and returns an interpolator.
  `method=1`, `2`, and `3` select the available SciPy interpolation methods.
- `fastcc.interpcc(f)`: decorator that normalizes scalar and array calls to an
  interpolator and rounds results to four decimal places.

The current B-SeCRET colour-correction path uses
`fastcc/ricardo_cc/c_td_10-40_beta_hfi_bps_pr3.fits`.
