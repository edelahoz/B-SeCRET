#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JAX port of BSeCRET.GLS — Generalized Least Squares weight matrix.

All numpy operations replaced with jnp equivalents so the computations
run on GPU and are compatible with jax.jit / jax.vmap.
"""

import jax
import jax.numpy as jnp


def calculate_inv_noise_mat(sigma):
    """
    Compute per-pixel inverse diagonal noise covariance matrices.

    Parameters
    ----------
    sigma : (n_freqs,) or (n_freqs, n_pixels)
        Per-frequency (and optionally per-pixel) noise standard deviations.

    Returns
    -------
    inv_cov : (n_pixels, n_freqs, n_freqs)
        Inverse noise covariance matrix for each pixel (diagonal).
    """
    sigma = jnp.asarray(sigma)
    if sigma.ndim == 1:
        return jnp.diag(1.0 / sigma ** 2)[jnp.newaxis]
    # (n_freqs, n_pixels) → vmap over pixel axis
    return jax.vmap(lambda x: jnp.diag(1.0 / x), in_axes=1)(sigma ** 2)


def calculate_mixing_matrix(freqs, comp_models, pars, comp_idx, fixed_pars):
    """
    Evaluate the mixing (SEDs) matrix for all pixels.

    Parameters
    ----------
    freqs : (n_freqs,)
    comp_models : dict[str, callable]
        JAX-traceable sky model functions.
    pars : ndarray, shape (n_params, n_pixels)
        Current parameter estimates per pixel.
    comp_idx : dict[str, array-like]
        Maps component name → row indices into pars.
    fixed_pars : dict[str, dict]
        Fixed keyword arguments per component.

    Returns
    -------
    mixing_mat : (n_pixels, n_freqs, n_comps)
    """
    freqs = jnp.asarray(freqs)
    n_pix = pars.shape[-1]
    cols = []
    for comp, model in comp_models.items():
        col = model(freqs, jnp.ones(n_pix),
                    *pars[comp_idx[comp]],
                    **fixed_pars.get(comp, {})).T   # (n_pixels, n_freqs)
        cols.append(col)
    return jnp.stack(cols, axis=-1)  # (n_pixels, n_freqs, n_comps)


def calculate_weights(invs_noise_covmat, mixing_mat, sp='IQU', **_kwargs):
    """
    Compute GLS weights  W = (A^T N^{-1} A)^{-1} A^T N^{-1}.

    Parameters
    ----------
    invs_noise_covmat : (n_pixels, n_freqs, n_freqs)
        or (n_pixels, n_sp, n_freqs, n_freqs) for multi-Stokes.
    mixing_mat : (n_pixels, n_freqs, n_comps)
    sp : str
        Stokes parameter string (e.g. 'I', 'IQU').

    Returns
    -------
    W : (n_pixels, n_sp, n_comps, n_freqs)
    """
    invs_noise_covmat = jnp.asarray(invs_noise_covmat)
    mixing_mat        = jnp.asarray(mixing_mat)

    if invs_noise_covmat.ndim == 3:
        invs_noise_covmat = jnp.expand_dims(invs_noise_covmat, axis=1)

    def _weights_one_sp(invN_sp):
        # invN_sp: (n_pixels, n_freqs, n_freqs)
        ATinvN  = jnp.einsum('pfc,pfg->pcg', mixing_mat, invN_sp)
        ATinvNA = jnp.einsum('pcf,pfd->pcd', ATinvN, mixing_mat)
        return jnp.einsum('pcd,pdf->pcf', jnp.linalg.inv(ATinvNA), ATinvN)

    # vmap over Stokes axis (axis 1)
    return jax.vmap(_weights_one_sp, in_axes=1, out_axes=1)(invs_noise_covmat)
