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
                       fit_par=None, return_chains=False,
                       clusters=None, cond_theta=None, **_kwargs):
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
        clusters : list of array-like, optional
            Each element is an array of pixel indices belonging to one cluster.
            When provided, the MCMC runs once per cluster using the median
            signal/theta across cluster pixels, and the result is broadcast
            back to every pixel in the cluster.

        Returns
        -------
        values : ndarray, shape (n_params, n_pixels)
            Posterior median per pixel — same shape as Fitter.fit_parameters().
        stds : ndarray, shape (n_params, n_pixels)
            Posterior standard deviation per pixel.
        chains : ndarray, shape (n_units, n_samples, n_params)  [only if return_chains]
            n_units = n_clusters if clusters given, else n_pixels.
        """
        assert self.signal is not None, "signal must be set before calling fit_parameters"

        if clusters is not None:
            return self._fit_clusters(clusters, n_warmup, n_samples,
                                      fit_par, return_chains, cond_theta)

        freqs = jnp.asarray(self.freqs, dtype=jnp.float64)
        n_pix = self.indices.size

        # ---- signal: (..., n_pixels) → (n_pix, n_freqs) ----------------
        sig = self._extract_signal(n_pix)
        y   = jnp.asarray(np.moveaxis(sig, -1, 0), dtype=jnp.float64)

        # ---- noise ------------------------------------------------------
        err, inv_cov = self._prepare_noise(n_pix)

        # ---- initial parameters: (n_params, n_pixels) or (n_params,) ---
        theta0_all = self._prepare_theta0(n_pix, fit_par)

        # ---- per-pixel conditional (fixed) parameters -------------------
        # cond_theta shape: (n_fixed, n_pixels) → (n_pix, n_fixed)
        cond_all = None
        if cond_theta is not None:
            ct = np.asarray(cond_theta)
            if ct.ndim == 1:
                cond_all = jnp.tile(jnp.asarray(ct, dtype=jnp.float64), (n_pix, 1))
            else:
                cond_all = jnp.asarray(
                    np.moveaxis(ct[..., self.indices], -1, 0), dtype=jnp.float64
                )

        # ---- run vmapped NUTS on GPU ------------------------------------
        self._key, sample_key = jax.random.split(self._key)
        params_jax, std_jax, chains_jax = run_mcmc_pixels(
            sample_key, theta0_all, freqs, y, err,
            model_fn=self.model_func,
            prior_fn=self.prior_func,
            n_warmup=n_warmup,
            n_samples=n_samples,
            inv_cov_all=inv_cov,
            cond_theta_all=cond_all,
        )

        params = np.array(params_jax).T   # (n_params, n_pix)
        stds   = np.array(std_jax).T
        chains = np.array(chains_jax)     # (n_pix, n_samples, n_params)

        values_full, stds_full = self._scatter_results(params, stds, n_pix)

        if return_chains:
            return values_full, stds_full, chains
        return values_full, stds_full

    # ------------------------------------------------------------------
    # cluster fitting
    # ------------------------------------------------------------------

    def _fit_clusters(self, clusters, n_warmup, n_samples, fit_par,
                      return_chains, cond_theta=None):
        """Run MCMC once per cluster using cluster-median signal/theta."""
        freqs = jnp.asarray(self.freqs, dtype=jnp.float64)

        cluster_signals = []
        cluster_theta0  = []
        cluster_errs    = []
        cluster_invcovs = []

        theta0 = self.initial_parameters

        for cidx in clusters:
            cidx = np.asarray(cidx)
            # cluster signal: median across cluster pixels → (n_freqs,)
            sig_c = np.median(self.signal[..., cidx], axis=-1)
            cluster_signals.append(sig_c)

            # cluster theta0: median across cluster pixels → (n_params,)
            if theta0.ndim == 1:
                cluster_theta0.append(theta0)
            else:
                cluster_theta0.append(np.median(theta0[..., cidx], axis=-1))

            # cluster noise: median across cluster pixels
            if self.sigma is not None:
                s = np.asarray(self.sigma)
                if s.ndim == 1:
                    cluster_errs.append(s)
                else:
                    cluster_errs.append(np.median(s[..., cidx], axis=-1))
                cluster_invcovs.append(None)
            elif self.cov_mat is not None:
                # average inverse covariance across cluster pixels
                cluster_errs.append(None)
                cluster_invcovs.append(
                    np.mean(np.linalg.inv(self.cov_mat[cidx]), axis=0)
                )
            else:
                raise ValueError("Either sigma or cov_mat must be provided.")

        n_clus        = len(clusters)
        y_all         = jnp.asarray(np.stack(cluster_signals), dtype=jnp.float64)
        theta0_all    = jnp.asarray(np.stack(cluster_theta0),  dtype=jnp.float64)

        if fit_par is not None:
            fp = np.asarray(fit_par, dtype=bool)
            theta0_all = theta0_all[:, fp]

        use_full_cov = cluster_invcovs[0] is not None
        if use_full_cov:
            inv_cov_all = jnp.asarray(np.stack(cluster_invcovs), dtype=jnp.float64)
            err_all     = None
        else:
            err_all     = jnp.asarray(np.stack(cluster_errs), dtype=jnp.float64)
            inv_cov_all = None

        # per-cluster conditional (fixed) parameters
        cond_all = None
        if cond_theta is not None:
            ct = np.asarray(cond_theta)
            cluster_cond = []
            for cidx in clusters:
                if ct.ndim == 1:
                    cluster_cond.append(ct)
                else:
                    cluster_cond.append(np.median(ct[..., cidx], axis=-1))
            cond_all = jnp.asarray(np.stack(cluster_cond), dtype=jnp.float64)

        self._key, sample_key = jax.random.split(self._key)
        params_jax, std_jax, chains_jax = run_mcmc_pixels(
            sample_key, theta0_all, freqs, y_all, err_all,
            model_fn=self.model_func,
            prior_fn=self.prior_func,
            n_warmup=n_warmup,
            n_samples=n_samples,
            inv_cov_all=inv_cov_all,
            cond_theta_all=cond_all,
        )

        params = np.array(params_jax).T   # (n_params, n_clus)
        stds   = np.array(std_jax).T
        chains = np.array(chains_jax)     # (n_clus, n_samples, n_params)

        # broadcast cluster results back to every pixel in each cluster
        n_params  = params.shape[0]
        map_size  = 12 * self.nside ** 2 if self.nside is not None else self.indices.size
        values_full = np.full((n_params, map_size), np.nan)
        stds_full   = np.full_like(values_full, np.nan)

        for c, cidx in enumerate(clusters):
            values_full[:, cidx] = params[:, c : c + 1]
            stds_full[:, cidx]   = stds[:, c : c + 1]

        if return_chains:
            return values_full, stds_full, chains
        return values_full, stds_full

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _extract_signal(self, n_pix: int) -> np.ndarray:
        """Return signal array with pixels indexed by self.indices."""
        sig = np.asarray(self.signal)
        if sig.shape[-1] != n_pix:
            return sig[..., self.indices]
        return sig

    def _prepare_theta0(self, n_pix: int, fit_par) -> jnp.ndarray:
        """Build (n_pix, n_params) initial parameter array."""
        theta0 = self.initial_parameters
        if theta0.ndim == 1:
            t = jnp.tile(jnp.asarray(theta0, dtype=jnp.float64), (n_pix, 1))
        else:
            t = jnp.asarray(
                np.moveaxis(theta0[..., self.indices], -1, 0), dtype=jnp.float64
            )
        if fit_par is not None:
            t = t[:, np.asarray(fit_par, dtype=bool)]
        return t

    def _prepare_noise(self, n_pix: int):
        """
        Return (err, inv_cov) for the requested pixels.

        Exactly one of err / inv_cov is not None.
        err     : (n_pix, n_freqs)  — diagonal noise std-devs
        inv_cov : (n_pix, n_freqs, n_freqs) — inverse covariance matrices
        """
        n_freqs = self.freqs.size

        if self.sigma is not None:
            s = np.asarray(self.sigma)
            if s.ndim == 1:
                err = np.broadcast_to(s[np.newaxis], (n_pix, n_freqs)).copy()
            elif s.ndim == 2:
                if s.shape == (n_freqs, n_pix):
                    err = np.moveaxis(s, -1, 0)
                elif s.shape[1] == 1:
                    err = np.broadcast_to(
                        np.moveaxis(s, -1, 0), (n_pix, n_freqs)
                    ).copy()
                else:
                    err = np.moveaxis(s[..., self.indices], -1, 0)
            else:
                err = np.moveaxis(s[..., self.indices], -1, 0)
            return jnp.asarray(err, dtype=jnp.float64), None

        if self.cov_mat is not None:
            cov = np.asarray(self.cov_mat)
            # cov shape: (n_pixels_full, n_freqs, n_freqs)
            inv_cov = np.linalg.inv(cov[self.indices])   # (n_pix, n_freqs, n_freqs)
            return None, jnp.asarray(inv_cov, dtype=jnp.float64)

        raise ValueError("Either sigma or cov_mat must be provided.")

    def _scatter_results(self, params: np.ndarray, stds: np.ndarray,
                         n_pix: int):
        """Place per-pixel results into a full HEALPix map array."""
        n_params  = params.shape[0]
        map_size  = 12 * self.nside ** 2 if self.nside is not None else n_pix
        values_full = np.full((n_params, map_size), np.nan)
        stds_full   = np.full_like(values_full, np.nan)
        values_full[:, self.indices] = params
        stds_full[:, self.indices]   = stds
        return values_full, stds_full
