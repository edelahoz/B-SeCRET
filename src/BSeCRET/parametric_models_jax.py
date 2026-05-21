#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JAX-compatible versions of B-SeCRET parametric sky models.

Drop-in replacements for parametric_models.py that work under jax.jit,
jax.grad, and jax.vmap.  Replace numpy with jax.numpy throughout;
avoid Python-level control flow that JAX cannot trace.

AME note: astropy unit conversion is not JAX-traceable.  Pre-compute the
conversion factor (a plain Python float) outside JAX and pass it as
`ame_factor`.  See get_ame_IAC_jax docstring for details.
"""

import jax.numpy as jnp
import scipy.constants as cte


def get_powlaw_jax(nu, a, beta, nu_ref=1.0, uds_conv=1.0, **_kwargs):
    """Power-law sky emission: a * (nu / nu_ref) ** beta."""
    return a * (nu / nu_ref) ** beta * uds_conv


def get_powlawcurv_jax(nu, a, beta, curv, nu_ref=1.0, nu_c=None,
                        uds_conv=1.0, **_kwargs):
    """Curved power-law: a * (nu/nu_ref) ** (beta + curv * log(nu/nu_c))."""
    if nu_c is None:
        nu_c = nu_ref
    return a * (nu / nu_ref) ** (beta + curv * jnp.log(nu / nu_c)) * uds_conv


def get_cmb_jax(_nu, cmb, uds_conv=1.0, **_kwargs):
    """CMB component (frequency-independent amplitude)."""
    return cmb * uds_conv


def get_mbb_jax(nu, a, beta, T, nu_ref=1.0, uds_conv=1.0, **_kwargs):
    """
    Modified black-body (thermal dust) emission.

    a * (nu/nu_ref)**beta * B(nu,T) / B(nu_ref,T)
    """
    x_ref = cte.h * nu_ref * 1e9 / (cte.k * T)
    x = cte.h * nu * 1e9 / (cte.k * T)
    factor = (nu / nu_ref) ** 3 * (jnp.expm1(x_ref) / jnp.expm1(x))
    return a * (nu / nu_ref) ** beta * factor * uds_conv


def get_ame_IAC_jax(nu, a, nu_peak, sigma, ame_factor, uds_conv=1.0, **_kwargs):
    """
    IAC spinning-dust (AME) model.

    Parameters
    ----------
    ame_factor : float (Python scalar, NOT a JAX array)
        Astropy unit conversion factor, pre-computed once outside JAX as::

            import astropy.units as unit
            ame_factor = (
                (1 * unit.Jy / unit.sr)
                .to(unit.K, equivalencies=unit.brightness_temperature(nu_peak * unit.GHz))
                .value * 1e6
            )

        Pass this constant when building your model_fn (e.g. via functools.partial).
    """
    logS_ref = jnp.log(a / ame_factor)
    B = jnp.log(nu / nu_peak) ** 2
    logS = logS_ref - 0.5 * B / sigma ** 2
    return jnp.exp(logS) * ame_factor * uds_conv


def get_draine_jax(nu, a, T_e, uds_conv=1.0, **_kwargs):
    """Free-free (Draine) emission in antenna units."""
    T4 = T_e * 1e-4
    gff = jnp.log(
        jnp.exp(5.960 - jnp.sqrt(3) / jnp.pi * jnp.log(nu * T4 ** (-1.5)))
        + jnp.exp(1)
    )
    tau = 0.05468 * T_e ** (-1.5) * nu ** (-2) * a * gff
    return 1e6 * T_e * (1.0 - jnp.exp(-tau)) * uds_conv
