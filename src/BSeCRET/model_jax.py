#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JAX-compatible counterpart of BSeCRET.model.

ModelJAX mirrors the Model class interface: same constructor arguments, same
parnames / idx_par attributes, and a generate_model() that returns a
JAX-traceable model_fn(nu, theta) -> emission.

PriorJAX mirrors the Prior class interface and returns JAX-traceable prior
functions (jnp.where instead of Python if/else so JAX can trace through them).
"""

import inspect
import numpy as np
import jax.numpy as jnp

from .MCMC_jax import (
    make_prior_jax,
    log_positive_jax,
    log_uniform_jax,
    log_gaussian_jax,
    log_gaussian_positive_jax,
    log_uniform_gaussian_jax,
)


# ---------------------------------------------------------------------------
# ModelJAX
# ---------------------------------------------------------------------------

class ModelJAX:
    """
    JAX-traceable counterpart of BSeCRET.model.Model.

    Accepts the same constructor arguments as Model.  The key difference is
    that generate_model() returns a function that is compatible with jax.jit,
    jax.grad, and jax.vmap (and therefore with run_mcmc_pixels()).

    Parameters
    ----------
    d_comp : dict[str, callable]
        Mapping of component name -> JAX model function.
        Use functions from parametric_models_jax (get_powlaw_jax, etc.).
    sp : list[str], optional
        Stokes parameter labels (e.g. ['I'] or ['Q', 'U']).
    fixed_pars : dict[str, dict], optional
        Per-component keyword arguments that are fixed (not sampled).
        Mirrors the fixed_pars argument of Model.
    **kwargs
        Forwarded to component model calls.
    """

    def __init__(self, d_comp, sp=None, fixed_pars=None, **kwargs):
        assert isinstance(d_comp, dict), "d_comp must be a dict of {name: callable}"

        self.components  = list(d_comp.keys())
        self.comp_models = d_comp
        self.sp          = sp
        self.parameters  = {}
        self.idx_par     = {}
        self.parnames    = []

        idx = 0
        for comp, func in d_comp.items():
            sig = inspect.signature(func)
            aux = [p.name for p in sig.parameters.values() if self._cond(p)][1:]
            if sp is not None:
                self.parameters[comp] = [
                    f"{aux[0]}{'_' + comp[0] if aux[0] == 'a' else ''}{s}"
                    for s in sp
                ]
            else:
                self.parameters[comp] = [f"{aux[0]}_{comp[0]}"]
            self.parameters[comp] += [f"{p}_{comp[0]}" for p in aux[1:]]
            self.idx_par[comp]  = list(range(idx, idx + len(self.parameters[comp])))
            self.parnames.extend(self.parameters[comp])
            idx += len(self.parameters[comp])

        self.fixed_pars = fixed_pars or {}
        self.kwargs     = kwargs

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cond(par: inspect.Parameter) -> bool:
        if par.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            return False
        if par.default is not inspect.Parameter.empty:
            return False
        return True

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def generate_model(self, fixed_theta=None, fit_par=None):
        """
        Return a JAX-traceable model function.

        Parameters
        ----------
        fixed_theta : array-like, optional
            Full-length parameter vector with values for the fixed parameters.
            Required when fit_par is provided.
        fit_par : array-like of bool, optional
            Boolean mask of length n_params.  True = parameter is free
            (appears in theta_fit), False = parameter is fixed.
            If None, all parameters are treated as free.

        Returns
        -------
        model_fn : callable(nu: jnp.ndarray, theta_fit: jnp.ndarray) -> jnp.ndarray
            nu        — (n_freqs,) frequencies
            theta_fit — (n_free_params,) free parameters
            returns     (n_freqs,) total sky emission
        """
        comp_models = self.comp_models
        idx_par     = self.idx_par
        fixed_pars  = self.fixed_pars

        if fit_par is not None:
            fit_par_arr = np.asarray(fit_par, dtype=bool)
            fit_indices = np.where(fit_par_arr)[0]
            fix_indices = np.where(~fit_par_arr)[0]
            n_full      = len(fit_par_arr)

            if fixed_theta is not None:
                # Static fixed values — baked into the closure (original behaviour).
                fixed_vals = jnp.array(
                    np.asarray(fixed_theta, dtype=float)[fix_indices]
                )

                def _assemble_static(theta_fit):
                    full = jnp.zeros(n_full, dtype=theta_fit.dtype)
                    full = full.at[fit_indices].set(theta_fit)
                    full = full.at[fix_indices].set(fixed_vals)
                    return full

                def model_fn(nu, theta_fit):
                    theta    = _assemble_static(theta_fit)
                    emission = jnp.zeros_like(nu)
                    for comp, comp_model in comp_models.items():
                        params   = [theta[i] for i in idx_par[comp]]
                        emission = emission + comp_model(
                            nu, *params, **fixed_pars.get(comp, {})
                        )
                    return emission

            else:
                # Deferred / per-pixel fixed values.
                # Returns model_fn(nu, theta_fit, cond_theta) where cond_theta
                # is the (n_fixed,) vector of fixed-parameter values for this
                # pixel.  Pass cond_theta_all=(n_pixels, n_fixed) to FitterGPU
                # and run_mcmc_pixels to use this mode.
                def _assemble_dynamic(theta_fit, cond_theta):
                    full = jnp.zeros(n_full, dtype=theta_fit.dtype)
                    full = full.at[fit_indices].set(theta_fit)
                    full = full.at[fix_indices].set(cond_theta)
                    return full

                def model_fn(nu, theta_fit, cond_theta=None):
                    theta    = _assemble_dynamic(theta_fit, cond_theta)
                    emission = jnp.zeros_like(nu)
                    for comp, comp_model in comp_models.items():
                        params   = [theta[i] for i in idx_par[comp]]
                        emission = emission + comp_model(
                            nu, *params, **fixed_pars.get(comp, {})
                        )
                    return emission

        else:
            def model_fn(nu, theta_fit, cond_theta=None):  # noqa: ARG001
                emission = jnp.zeros_like(nu)
                for comp, comp_model in comp_models.items():
                    params   = [theta_fit[i] for i in idx_par[comp]]
                    emission = emission + comp_model(
                        nu, *params, **fixed_pars.get(comp, {})
                    )
                return emission

        return model_fn

    def generate_prior(self, prior_list, fit_par=None):
        """
        Return a JAX-traceable log-prior function (replaces Prior.generate_prior).

        Parameters
        ----------
        prior_list : list of tuples
            Each tuple: (param_names_or_indices, prior_type_str, *args)
            param_names_or_indices — list of str (parameter names) or int indices
            prior_type_str         — one of: 'positive', 'uniform', 'gaussian',
                                     'gaussian_positive', 'uniform_gaussian'
            *args                  — distribution hyperparameters
        fit_par : array-like of bool, optional
            Boolean mask used to remap prior indices from full-theta space to
            the fitted-parameter subspace.  Required when using generate_model
            with a fit_par mask.

        Returns
        -------
        prior_fn : callable(theta_fit: jnp.ndarray) -> scalar
        """
        if fit_par is not None:
            fit_par_arr  = np.asarray(fit_par, dtype=bool)
            full_to_fit  = {fi: pos for pos, fi in enumerate(np.where(fit_par_arr)[0])}
        else:
            full_to_fit  = None

        compiled = []
        for entry in prior_list:
            pnames = entry[0]
            # resolve string parameter names to full-theta integer indices
            if isinstance(pnames[0], str):
                full_indices = [self.parnames.index(p) for p in pnames]
            else:
                full_indices = list(pnames)

            # remap to fitted subspace when fit_par is given
            if full_to_fit is not None:
                indices = [full_to_fit[i] for i in full_indices if i in full_to_fit]
                if not indices:
                    continue  # this parameter is fixed; skip
            else:
                indices = full_indices

            compiled.append((indices, entry[1]) + tuple(entry[2:]))

        return make_prior_jax(compiled)


# ---------------------------------------------------------------------------
# PriorJAX
# ---------------------------------------------------------------------------

class PriorJAX:
    """
    JAX-traceable counterpart of BSeCRET.model.Prior.

    Accepts the same constructor signature as Prior.  generate_prior() returns
    a JAX-traceable function (using jnp.where instead of Python if/else).

    Parameters
    ----------
    prior_list : list of tuples
        Same format as Prior: (param_names, prior_type_str, *args)
    parnames : list of str
        Full parameter name list (e.g. from ModelJAX.parnames).
    """

    def __init__(self, prior_list, parnames, **_kwargs):
        self._prior_list = prior_list
        self._parnames   = parnames

    def generate_prior(self, fit_par=None, **_kwargs):
        """
        Return a JAX-traceable log-prior function.

        Parameters
        ----------
        fit_par : array-like of bool, optional
            Boolean mask indicating free parameters.  When provided, prior
            indices are remapped to the fitted-parameter subspace so that
            prior_fn(theta_fit) works correctly.

        Returns
        -------
        prior_fn : callable(theta_fit: jnp.ndarray) -> scalar
        """
        if fit_par is not None:
            fit_par_arr = np.asarray(fit_par, dtype=bool)
            full_to_fit = {fi: pos for pos, fi in enumerate(np.where(fit_par_arr)[0])}
        else:
            full_to_fit = None

        compiled = []
        for entry in self._prior_list:
            pnames = entry[0]
            full_indices = [self._parnames.index(p) for p in pnames]

            if full_to_fit is not None:
                indices = [full_to_fit[i] for i in full_indices if i in full_to_fit]
                if not indices:
                    continue
            else:
                indices = full_indices

            compiled.append((indices, entry[1]) + tuple(entry[2:]))

        return make_prior_jax(compiled)

    # mirror the static methods from Prior for API parity
    @staticmethod
    def log_positive(value, *_args, **_kwargs):
        return log_positive_jax(value)

    @staticmethod
    def log_uniform(value, vmin, vmax, *_args, **_kwargs):
        return log_uniform_jax(value, vmin, vmax)

    @staticmethod
    def log_gaussian(value, mean, std, *_args, **_kwargs):
        return log_gaussian_jax(value, mean, std)

    @staticmethod
    def log_gaussian_positive(value, mean, std, *_args, **_kwargs):
        return log_gaussian_positive_jax(value, mean, std)

    @staticmethod
    def log_uniform_gaussian(value, vmin, vmax, mean, std, *_args, **_kwargs):
        return log_uniform_gaussian_jax(value, vmin, vmax, mean, std)
