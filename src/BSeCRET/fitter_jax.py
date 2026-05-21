#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU-accelerated counterpart of BSeCRET.fitter.

FitterGPU mirrors the Fitter class interface: same constructor signature, same
fit_parameters() call convention, same output shapes.  Internally it replaces
the sequential / MPI per-pixel MCMC loop with a single jax.vmap call that runs
all pixels simultaneously on the GPU via BlackJAX NUTS.

Key differences vs Fitter
--------------------------
* model_func  must be a JAX-traceable callable from ModelJAX.generate_model()
  (use parametric_models_jax functions instead of parametric_models).
* prior_func  must be a JAX-traceable callable from PriorJAX.generate_prior()
  or make_prior_jax() (MCMC_jax.py).
* n_walkers / emcee_par / mpi are replaced by n_warmup / n_samples.
  - n_warmup : NUTS step-size adaptation steps (run once on pixel 0)
  - n_samples : posterior samples drawn per pixel
* No MPI support — GPU parallelism replaces the MPI pixel distribution.
  For multi-node setups, split the pixel array across nodes manually and call
  FitterGPU.fit_parameters() independently on each node.
"""

import numpy as np
import jax
import jax.numpy as jnp

from .MCMC_jax import run_mcmc_pixels


class FitterGPU:
    """
    GPU-accelerated pixel-level component separation using NUTS + jax.vmap.

    Parameters
    ----------
    signal : ndarray, shape (n_freqs, n_pixels) or (n_sp, n_freqs, n_pixels)
        Observed sky maps.  Same convention as Fitter.
    model_func : callable(nu, theta) -> ndarray
        JAX-traceable sky model from ModelJAX.generate_model().
    freqs : array-like, shape (n_freqs,)
        Observed frequencies (GHz).
    sigma : ndarray, optional
        Noise.  Accepted shapes (same as Fitter):
        - (n_freqs,)                  — same noise for all pixels
        - (n_freqs, n_pixels)         — per-pixel noise
        - (n_sp, n_freqs, n_pixels)   — per-polarisation noise
    initial_parameters : ndarray, shape (n_params,) or (n_params, n_pixels)
        Starting point for NUTS chains.
    prior_func : callable(theta) -> scalar
        JAX-traceable log-prior.  Build with PriorJAX.generate_prior() or
        make_prior_jax() from MCMC_jax.
    indices : array-like, optional
        Pixel indices to process.  Defaults to all pixels.
    nside : int, optional
        HEALPix nside; used to set default indices when indices is None.
    seed : int, optional
        Seed for the JAX PRNG key (default 0).
    """

    def __init__(self, signal=None, model_func=None, freqs=None, sigma=None,
                 cov_mat=None, initial_parameters=None, prior_func=None,
                 indices=None, nside=None, sp="I", seed=0, **kwargs):

        self.signal              = signal
        self.freqs               = np.asarray(freqs)
        self.model_func          = model_func
        self.initial_parameters  = np.asarray(initial_parameters)
        self.sigma               = sigma
        self.cov_mat             = cov_mat
        self.prior_func          = prior_func
        if indices is not None:
            self.indices = np.asarray(indices)
        elif nside is not None:
            self.indices = np.arange(12 * nside ** 2)
        else:
            raise ValueError("Either indices or nside must be provided.")
        self.nside               = nside
        self.sp                  = sp
        self.kwargs              = kwargs
        self._key                = jax.random.PRNGKey(seed)

    # ------------------------------------------------------------------

    def fit_parameters(self, n_warmup=500, n_samples=1000,
                       fit_par=None, return_chains=False, **_kwargs):
        """
        Fit sky model parameters for all pixels simultaneously on GPU.

        Parameters
        ----------
        n_warmup : int
            NUTS warmup steps for step-size adaptation.  Runs once on pixel 0;
            the adapted hyperparameters are then reused for all pixels.
        n_samples : int
            Posterior samples drawn per pixel after warmup.
        fit_par : array-like of bool, optional
            Boolean mask indicating which parameters are free.  Must be
            consistent with how model_func and prior_func were built.
        return_chains : bool
            If True, also return the full sample chains.

        Returns
        -------
        values : ndarray, shape (n_params, n_pixels)
            Posterior median per pixel — same shape as Fitter.fit_parameters().
        stds : ndarray, shape (n_params, n_pixels)
            Posterior standard deviation per pixel.
        chains : ndarray, shape (n_pixels, n_samples, n_params)  [only if return_chains]
        """
        assert self.signal is not None, "signal must be set before calling fit_parameters"

        freqs  = jnp.asarray(self.freqs, dtype=jnp.float64)
        n_pix  = self.indices.size

        # ---- signal: (n_freqs, n_pixels) → (n_pixels, n_freqs) --------
        signal: np.ndarray = np.asarray(self.signal)
        if signal.shape[-1] != n_pix:
            sig = signal[..., self.indices]
        else:
            sig = signal
        y = jnp.asarray(np.moveaxis(sig, -1, 0), dtype=jnp.float64)  # (n_pix, n_freqs)

        # ---- noise: (n_freqs,) or (n_freqs, n_pixels) → (n_pix, n_freqs) ----
        err = self._prepare_err(n_pix)

        # ---- initial parameters: (n_params, n_pixels) or (n_params,) --------
        theta0 = self.initial_parameters
        if theta0.ndim == 1:
            theta0_all = jnp.tile(jnp.asarray(theta0, dtype=jnp.float64), (n_pix, 1))
        else:
            theta0_all = jnp.asarray(
                np.moveaxis(theta0[..., self.indices], -1, 0), dtype=jnp.float64
            )

        # subset to free parameters if fit_par given
        if fit_par is not None:
            fit_par_arr  = np.asarray(fit_par, dtype=bool)
            theta0_all   = theta0_all[:, fit_par_arr]

        # ---- run vmapped NUTS on GPU ------------------------------------
        self._key, sample_key = jax.random.split(self._key)
        params_jax, std_jax, chains_jax = run_mcmc_pixels(
            sample_key, theta0_all, freqs, y, err,
            model_fn=self.model_func,
            prior_fn=self.prior_func,
            n_warmup=n_warmup,
            n_samples=n_samples,
        )

        # ---- convert back to numpy in Fitter's output shape -------------
        # run_mcmc_pixels → (n_pix, n_params); Fitter → (n_params, n_pix)
        params = np.array(params_jax).T    # (n_params, n_pix)
        stds   = np.array(std_jax).T       # (n_params, n_pix)
        chains = np.array(chains_jax)      # (n_pix, n_samples, n_params)

        # ---- place results into full-map arrays --------------------------
        n_params  = params.shape[0]
        map_size  = 12 * self.nside ** 2 if self.nside is not None else n_pix
        values_full = np.full((n_params, map_size), np.nan)
        stds_full   = np.full_like(values_full, np.nan)

        values_full[:, self.indices] = params
        stds_full[:, self.indices]   = stds

        if return_chains:
            return values_full, stds_full, chains
        return values_full, stds_full

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _prepare_err(self, n_pix: int) -> jnp.ndarray:
        """Convert sigma/cov_mat to a (n_pix, n_freqs) JAX array."""
        n_freqs = self.freqs.size

        if self.sigma is not None:
            s = np.asarray(self.sigma)
            if s.ndim == 1:
                # (n_freqs,) → broadcast to all pixels
                err = np.broadcast_to(s[np.newaxis], (n_pix, n_freqs)).copy()
            elif s.ndim == 2:
                if s.shape == (n_freqs, n_pix):
                    err = np.moveaxis(s, -1, 0)        # → (n_pix, n_freqs)
                elif s.shape[1] == 1:
                    err = np.broadcast_to(
                        np.moveaxis(s, -1, 0), (n_pix, n_freqs)
                    ).copy()
                else:
                    err = np.moveaxis(s[..., self.indices], -1, 0)
            else:
                err = np.moveaxis(s[..., self.indices], -1, 0)
        elif self.cov_mat is not None:
            raise NotImplementedError(
                "Full covariance matrix likelihood not yet supported in the GPU "
                "path.  Pass sigma (diagonal noise) instead, or contribute the "
                "jnp.einsum-based likelihood to MCMC_jax.py."
            )
        else:
            raise ValueError("Either sigma or cov_mat must be provided.")

        return jnp.asarray(err, dtype=jnp.float64)
