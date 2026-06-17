#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JAX + BlackJAX implementation of B-SeCRET's per-pixel MCMC fitting.

How it differs from MCMC.py (emcee-based)
------------------------------------------
* Sampler   : NUTS (gradient-based) via BlackJAX instead of the affine-invariant
              ensemble sampler.  NUTS needs far fewer samples than emcee for the
              same effective sample size.
* Parallelism: jax.vmap runs all pixels simultaneously on the GPU in a single
              compiled kernel.  The existing MPI/multiprocessing level becomes
              optional—GPU throughput alone is typically dominant.
* Gradients : JAX auto-diff supplies exact gradients for free; no manual
              derivation needed as you add new parametric models.

Two-phase approach
------------------
1. Warmup (single pixel, CPU or GPU):
   blackjax.window_adaptation adapts the NUTS step size and mass matrix using
   pixel 0 as a reference.  This takes ~seconds.

2. Sampling (all pixels, GPU):
   jax.vmap(sample_one_pixel) compiles once then runs thousands of independent
   NUTS chains in parallel.  Runtime scales with the number of GPU cores, not
   the number of pixels.

Limitations / known gaps relative to MCMC.py
----------------------------------------------
* Only the diagonal-covariance Gaussian likelihood is implemented here.
  The cluster / full-covariance branches of log_likelihood() can be added
  using jnp equivalents of the existing np.einsum calls.
* Walker outlier removal (5σ cut used by emcee) does not apply to NUTS;
  NUTS produces a single Markov chain per pixel which is already well-behaved.
* The AME model requires a pre-computed Python float (ame_factor); see
  parametric_models_jax.py for details.

Installation
------------
    # GPU (CUDA 12):
    pip install "jax[cuda12]" blackjax

    # CPU-only (testing / development):
    pip install jax blackjax
"""

from functools import partial

import jax
import jax.numpy as jnp
import blackjax
import numpy as np


# ---------------------------------------------------------------------------
# JAX-traceable prior building blocks
# ---------------------------------------------------------------------------
# The original Prior class uses Python if/else which breaks JAX tracing.
# Replace with jnp.where-based equivalents so gradients and vmap work.

def log_positive_jax(value):
    return jnp.where(value >= 0, 0.0, -jnp.inf)


def log_uniform_jax(value, vmin, vmax):
    return jnp.where((value >= vmin) & (value <= vmax), 0.0, -jnp.inf)


def log_gaussian_jax(value, mean, std):
    return -0.5 * ((value - mean) ** 2 / std ** 2 + jnp.log(2 * jnp.pi * std ** 2))


def log_gaussian_positive_jax(value, mean, std):
    return jnp.where(value >= 0, log_gaussian_jax(value, mean, std), -jnp.inf)


def log_uniform_gaussian_jax(value, vmin, vmax, mean, std):
    return jnp.where(
        (value >= vmin) & (value <= vmax),
        log_gaussian_jax(value, mean, std),
        -jnp.inf,
    )


_PRIOR_FN_MAP = {
    "positive":          log_positive_jax,
    "uniform":           log_uniform_jax,
    "gaussian":          log_gaussian_jax,
    "gaussian_positive": log_gaussian_positive_jax,
    "uniform_gaussian":  log_uniform_gaussian_jax,
}


def make_prior_jax(prior_list):
    """
    Build a JAX-traceable log-prior function from a B-SeCRET prior spec list.

    Parameters
    ----------
    prior_list : list of tuples
        Same format as used by ``BSeCRET.model.Prior``:
        ``(param_indices, prior_type_str_or_callable, *args)``
        where ``param_indices`` is a sequence of integer indices into theta.

    Returns
    -------
    prior_fn : callable(theta: jnp.ndarray) -> scalar
        Sums the log-prior contributions across all specified parameters.

    Example
    -------
    >>> prior_list = [
    ...     ([0], "positive"),                 # amplitude must be > 0
    ...     ([1], "uniform", -4.0, 0.0),       # beta in [-4, 0]
    ...     ([2], "gaussian", 20.0, 5.0),      # T ~ N(20, 5)
    ... ]
    >>> log_prior = make_prior_jax(prior_list)
    >>> log_prior(jnp.array([1.0, -3.0, 22.0]))
    """
    compiled = [
        (jnp.array(entry[0], dtype=jnp.int32),
         _PRIOR_FN_MAP[entry[1]] if isinstance(entry[1], str) else entry[1],
         entry[2:])
        for entry in prior_list
    ]

    def prior_fn(theta):
        out = 0.0
        for idx, fn, args in compiled:
            # jnp.sum handles both scalar and multi-element index groups correctly
            out = out + jnp.sum(fn(theta[idx], *args))
        return out

    return prior_fn


# ---------------------------------------------------------------------------
# Likelihood and posterior
# ---------------------------------------------------------------------------

def log_likelihood_jax(theta, x, y, err, model_fn):
    """
    Diagonal-covariance Gaussian log-likelihood.

    Constant terms (log 2π, log err) are omitted — they don't affect sampling.

    Parameters
    ----------
    theta : (n_params,)
    x : (n_freqs,) — frequencies
    y : (n_freqs,) — observed signal for one pixel
    err : (n_freqs,) — noise std-devs for one pixel
    model_fn : callable(x, theta) -> (n_freqs,)
    """
    emission = model_fn(x, theta)
    return -0.5 * jnp.sum(((y - emission) / err) ** 2)


def log_likelihood_full_cov_jax(theta, x, y, inv_cov, model_fn):
    """
    Full-covariance Gaussian log-likelihood.

    Parameters
    ----------
    theta   : (n_params,)
    x       : (n_freqs,)
    y       : (n_freqs,) — observed signal for one pixel
    inv_cov : (n_freqs, n_freqs) — inverse noise covariance for one pixel
    model_fn : callable(x, theta) -> (n_freqs,)
    """
    residual = y - model_fn(x, theta)
    return -0.5 * jnp.einsum('i,ij,j->', residual, inv_cov, residual)


def log_posterior_jax(theta, x, y, err, model_fn, prior_fn):
    """
    Log posterior for diagonal-covariance noise.

    Returns -inf whenever the prior is -inf (hard constraint violated).
    """
    lp = prior_fn(theta)
    ll = log_likelihood_jax(theta, x, y, err, model_fn)
    return jnp.where(jnp.isfinite(lp), lp + ll, -jnp.inf)


def log_posterior_full_cov_jax(theta, x, y, inv_cov, model_fn, prior_fn):
    """Log posterior for full-covariance noise."""
    lp = prior_fn(theta)
    ll = log_likelihood_full_cov_jax(theta, x, y, inv_cov, model_fn)
    return jnp.where(jnp.isfinite(lp), lp + ll, -jnp.inf)


# ---------------------------------------------------------------------------
# Vmapped MCMC: all pixels in parallel
# ---------------------------------------------------------------------------

def run_mcmc_pixels(
    key,
    theta_inits,
    x,
    y_all,
    err_all,
    model_fn,
    prior_fn,
    n_warmup=500,
    n_samples=1000,
    inv_cov_all=None,
):
    """
    Run NUTS MCMC for every pixel simultaneously on GPU using jax.vmap.

    Parameters
    ----------
    key : jax.random.PRNGKey
    theta_inits : array-like, shape (n_pixels, n_params)
        Initial parameter vector for each pixel.
    x : array-like, shape (n_freqs,)
        Observed frequencies.
    y_all : array-like, shape (n_pixels, n_freqs)
        Observed sky signal.
    err_all : array-like, shape (n_pixels, n_freqs)
        Per-pixel, per-frequency noise.
    model_fn : callable(x: jnp.ndarray, theta: jnp.ndarray) -> jnp.ndarray
        JAX-traceable sky model returning shape (n_freqs,).
        Build from parametric_models_jax functions, e.g. via functools.partial.
    prior_fn : callable(theta: jnp.ndarray) -> scalar
        JAX-traceable log prior.  Build with make_prior_jax().
    n_warmup : int
        Number of warmup steps for NUTS adaptation (runs on pixel 0 only).
    n_samples : int
        Number of posterior samples drawn per pixel after warmup.

    Returns
    -------
    params : jnp.ndarray, shape (n_pixels, n_params)
        Posterior median per pixel.
    std_params : jnp.ndarray, shape (n_pixels, n_params)
        Posterior standard deviation per pixel.
    all_samples : jnp.ndarray, shape (n_pixels, n_samples, n_params)
        Full MCMC chains (useful for convergence diagnostics or corner plots).

    Notes
    -----
    The step size and mass matrix are adapted on pixel 0, then reused for all
    pixels.  This is a deliberate trade-off: per-pixel adaptation would require
    a sequential warmup loop and negate the GPU parallelism benefit.  If your
    pixels have very different posterior geometries, consider running warmup on
    a representative sample instead.
    """
    theta_inits = jnp.asarray(theta_inits, dtype=jnp.float64)
    y_all       = jnp.asarray(y_all,       dtype=jnp.float64)
    x           = jnp.asarray(x,           dtype=jnp.float64)

    use_full_cov   = inv_cov_all is not None
    use_cond       = cond_theta_all is not None
    n_pixels       = theta_inits.shape[0]

    if use_full_cov:
        inv_cov_all = jnp.asarray(inv_cov_all, dtype=jnp.float64)
        err_all     = jnp.ones((n_pixels, x.shape[0]))  # unused placeholder
    else:
        err_all = jnp.asarray(err_all, dtype=jnp.float64)

    if use_cond:
        cond_theta_all = jnp.asarray(cond_theta_all, dtype=jnp.float64)

    # ------------------------------------------------------------------
    # Phase 1: warmup on pixel 0 to find step size + mass matrix
    # ------------------------------------------------------------------
    key, warmup_key = jax.random.split(key)

    if use_cond:
        def ref_log_post(theta):
            return log_posterior_jax(
                theta, x, y_all[0], err_all[0],
                lambda nu, t: model_fn(nu, t, cond_theta_all[0]),
                prior_fn,
            )
    elif use_full_cov:
        def ref_log_post(theta):
            return log_posterior_full_cov_jax(
                theta, x, y_all[0], inv_cov_all[0], model_fn, prior_fn
            )
    else:
        def ref_log_post(theta):
            return log_posterior_jax(theta, x, y_all[0], err_all[0], model_fn, prior_fn)

    warmup = blackjax.window_adaptation(blackjax.nuts, ref_log_post)
    (_, adapted_params), _ = warmup.run(warmup_key, theta_inits[0], n_warmup)
    step_size = adapted_params["step_size"]
    inv_mass  = adapted_params["inverse_mass_matrix"]

    # ------------------------------------------------------------------
    # Phase 2: vmapped NUTS sampling across all pixels
    # ------------------------------------------------------------------
    pixel_keys = jax.random.split(key, n_pixels)

    if use_cond:
        def sample_pixel(rng_key, theta_init, y, err, cond):
            def log_post(theta):
                return log_posterior_jax(
                    theta, x, y, err,
                    lambda nu, t: model_fn(nu, t, cond),
                    prior_fn,
                )
            nuts  = blackjax.nuts(log_post, step_size=step_size, inverse_mass_matrix=inv_mass)
            state = nuts.init(theta_init)

            def one_step(s, sk):
                s, _ = nuts.step(sk, s)
                return s, s.position

            skeys = jax.random.split(rng_key, n_samples)
            _, samples = jax.lax.scan(one_step, state, skeys)
            return samples

        all_samples = jax.vmap(sample_pixel)(
            pixel_keys, theta_inits, y_all, err_all, cond_theta_all
        )
    elif use_full_cov:
        def sample_pixel(rng_key, theta_init, y, inv_cov):
            def log_post(theta):
                return log_posterior_full_cov_jax(theta, x, y, inv_cov, model_fn, prior_fn)
            nuts  = blackjax.nuts(log_post, step_size=step_size, inverse_mass_matrix=inv_mass)
            state = nuts.init(theta_init)

            def one_step(s, sk):
                s, _ = nuts.step(sk, s)
                return s, s.position

            skeys = jax.random.split(rng_key, n_samples)
            _, samples = jax.lax.scan(one_step, state, skeys)
            return samples

        all_samples = jax.vmap(sample_pixel)(pixel_keys, theta_inits, y_all, inv_cov_all)
    else:
        def sample_pixel(rng_key, theta_init, y, err):
            def log_post(theta):
                return log_posterior_jax(theta, x, y, err, model_fn, prior_fn)
            nuts  = blackjax.nuts(log_post, step_size=step_size, inverse_mass_matrix=inv_mass)
            state = nuts.init(theta_init)

            def one_step(s, sk):
                s, _ = nuts.step(sk, s)
                return s, s.position

            skeys = jax.random.split(rng_key, n_samples)
            _, samples = jax.lax.scan(one_step, state, skeys)
            return samples

        all_samples = jax.vmap(sample_pixel)(pixel_keys, theta_inits, y_all, err_all)

    # all_samples: (n_pixels, n_samples, n_params)
    params     = jnp.median(all_samples, axis=1)
    std_params = jnp.std(all_samples, axis=1)
    return params, std_params, all_samples


# ---------------------------------------------------------------------------
# Example usage (run as a script for a quick sanity check on CPU)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from BSeCRET.parametric_models_jax import get_powlaw_jax, get_mbb_jax
    from functools import partial

    jax.config.update("jax_enable_x64", True)

    key = jax.random.PRNGKey(0)

    # --- synthetic problem: synchrotron (power law) + thermal dust (MBB) ---
    nu_ref_sync = 23.0   # GHz
    nu_ref_dust = 353.0  # GHz
    freqs = jnp.array([23., 33., 44., 70., 100., 143., 217., 353.])  # GHz

    # theta = [a_sync, beta_sync, a_dust, beta_dust, T_dust]
    true_theta = jnp.array([10.0, -3.1, 5.0, 1.6, 20.0])

    def model_fn(nu, theta):
        a_s, beta_s, a_d, beta_d, T_d = theta
        sync = get_powlaw_jax(nu, a_s, beta_s, nu_ref=nu_ref_sync)
        dust = get_mbb_jax(nu, a_d, beta_d, T_d, nu_ref=nu_ref_dust)
        return sync + dust

    prior_list = [
        ([0], "positive"),
        ([1], "uniform", -5.0, 0.0),
        ([2], "positive"),
        ([3], "uniform",  0.0, 3.0),
        ([4], "gaussian_positive", 20.0, 5.0),
    ]
    log_prior = make_prior_jax(prior_list)

    # Generate synthetic observations (100 pixels, mild noise)
    n_pixels = 100
    rng = np.random.default_rng(42)
    true_emission = np.array(model_fn(freqs, true_theta))
    y_all   = jnp.array(true_emission + rng.normal(0, 0.5, (n_pixels, len(freqs))))
    err_all = jnp.full((n_pixels, len(freqs)), 0.5)

    theta_inits = jnp.tile(true_theta + 0.1, (n_pixels, 1))

    print(f"Running vmapped NUTS on {n_pixels} pixels ...")
    params, std_params, chains = run_mcmc_pixels(
        key, theta_inits, freqs, y_all, err_all,
        model_fn=model_fn, prior_fn=log_prior,
        n_warmup=300, n_samples=500,
    )
    print("Recovered params (pixel 0):", params[0])
    print("True params               :", true_theta)
    print("Std devs   (pixel 0)      :", std_params[0])
    print("Chains shape              :", chains.shape)
