#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JAX port of BSeCRET.band_corrections.

Provides JAX-traceable versions of all unit conversion and bandpass
integration utilities so they can be used inside model functions that
are passed to FitterGPU / run_mcmc_pixels.

Key differences from band_corrections.py
-----------------------------------------
* No pysm3 / astropy dependency — the uK_RJ → Jy/sr conversion is inlined
  using physical constants (same formula as K_RJ2Jysr in the original).
* No scipy.constants — constants are inlined as Python floats.
* TCMB_conv_jax is array-only (no scalar branch); JAX traces through it fine.
* Bandpass wrappers return closures rather than decorators so they work cleanly
  with jax.jit (decorators that inspect argument shapes at definition time can
  confuse the tracer).
"""

import jax.numpy as jnp

# ---------------------------------------------------------------------------
# Trapezoidal integration (_trapz is deprecated; inline for compatibility)
# ---------------------------------------------------------------------------

def _trapz(y, x):
    return jnp.sum(0.5 * (x[1:] - x[:-1]) * (y[1:] + y[:-1]))


# ---------------------------------------------------------------------------
# Physical constants (SI unless noted)
# ---------------------------------------------------------------------------
_h     = 6.62607015e-34   # J s
_k_B   = 1.380649e-23     # J / K
_c     = 2.99792458e8     # m / s
_T_CMB = 2.72548          # K


# ---------------------------------------------------------------------------
# Planck function and derivatives
# ---------------------------------------------------------------------------

def B_jax(nu_ghz, T):
    """Planck spectral radiance.  nu in GHz, T in K."""
    x = _h * nu_ghz * 1e9 / (_k_B * T)
    return 2.0 * _h * (nu_ghz * 1e9) ** 3 / _c ** 2 / jnp.expm1(x)


def dB_jax(nu_ghz, T):
    """Differential Planck function (∂B/∂T).  nu in GHz, T in K."""
    x = _h * nu_ghz * 1e9 / (_k_B * T)
    return B_jax(nu_ghz, T) / T * x * jnp.exp(x) / jnp.expm1(x)


# ---------------------------------------------------------------------------
# Unit conversion helpers
# ---------------------------------------------------------------------------

def K_RJ2Jysr_jax(nu_ghz):
    """K_RJ → Jy/sr conversion factor at nu (GHz)."""
    return 2.0 * (nu_ghz * 1e9 / _c) ** 2 * _k_B * 1e26


def K_CMB2Jysr_jax(nu_ghz):
    """K_CMB → Jy/sr conversion factor at nu (GHz)."""
    return dB_jax(nu_ghz, _T_CMB) * 1e26


def TCMB_conv_jax(nu_ghz, weights=None):
    """
    Thermodynamic-to-antenna temperature conversion factor.

    Parameters
    ----------
    nu_ghz : (n,) array of frequencies in GHz.
    weights : (n,) bandpass weights, or None for a delta-function (single freq).

    Returns
    -------
    conv : scalar
        Bandpass-averaged conversion factor.
    """
    x    = _h * nu_ghz * 1e9 / (_k_B * _T_CMB)
    conv = x ** 2 * jnp.exp(x) / jnp.expm1(x) ** 2
    if weights is None:
        return jnp.squeeze(conv)
    return _trapz(conv * weights, x=nu_ghz) / _trapz(weights, x=nu_ghz)


# ---------------------------------------------------------------------------
# Bandpass weight normalisation
# ---------------------------------------------------------------------------

def normalize_weights_jax(freqs, weights=None):
    """
    Normalise bandpass weights for integration "in K_RJ" units.

    Replicates band_corrections.normalize_weights without pysm3/astropy:
    1. Normalise to unit integral over frequency.
    2. Weight by the K_RJ → Jy/sr conversion (so integration in power units).
    3. Normalise again so the output integrates to 1.

    Parameters
    ----------
    freqs   : (n,) GHz
    weights : (n,) or None  (None → top-hat)

    Returns
    -------
    (n,) normalised weights
    """
    freqs = jnp.asarray(freqs, dtype=jnp.float64)
    if weights is None:
        weights = jnp.ones_like(freqs)
    weights = jnp.asarray(weights, dtype=jnp.float64)

    if freqs.size == 1:
        return jnp.array([1.0])

    weights  = weights / _trapz(weights, freqs)
    rj_conv  = K_RJ2Jysr_jax(freqs) * 1e-6   # uK_RJ → Jy/sr
    weights  = weights * rj_conv
    return weights / _trapz(weights, freqs)


# ---------------------------------------------------------------------------
# Bandpass-integrated model wrappers
# ---------------------------------------------------------------------------

def make_bandpass_model(band_freqs_list, band_weights_list, model_fn,
                        unit_conv=True):
    """
    Wrap a JAX-traceable sky model with bandpass integration.

    The returned function has the same signature as model_fn but evaluates
    the integral ∫ w(ν) · model(ν, θ) dν / TCMB_conv for each band instead
    of at a single point frequency.

    Parameters
    ----------
    band_freqs_list : list of array-like
        One frequency array per band (in GHz), each of shape (n_i,).
    band_weights_list : list of array-like or None
        One weight array per band, or None for top-hat.
    model_fn : callable(nu: jnp.ndarray, theta: jnp.ndarray) -> jnp.ndarray
        JAX-traceable sky model; nu has shape (n_i,) for the i-th band.
    unit_conv : bool
        If True (default), divide by TCMB_conv so the output is in
        thermodynamic temperature units (same as include_bandpass_unit_correction).
        Set False to skip the TCMB normalisation.

    Returns
    -------
    bp_model_fn : callable(theta: jnp.ndarray) -> jnp.ndarray, shape (n_bands,)
        Bandpass-integrated model emission per band.
    """
    bands = []
    for bf, bw in zip(band_freqs_list, band_weights_list):
        bf_jax = jnp.asarray(bf, dtype=jnp.float64)
        bw_norm = normalize_weights_jax(bf_jax, bw)
        tcmb    = TCMB_conv_jax(bf_jax, bw_norm) if unit_conv else 1.0
        bands.append((bf_jax, bw_norm, tcmb))

    def bp_model_fn(theta):
        results = []
        for bf, bw, tcmb in bands:
            emission   = model_fn(bf, theta)          # (n_i,)
            integrated = _trapz(bw * emission, x=bf) / tcmb
            results.append(integrated)
        return jnp.stack(results)

    return bp_model_fn


def make_bandpass_model_from_dict(d_bandpass, model_fn, unit_conv=True):
    """
    Convenience wrapper that accepts a bandpass dictionary.

    Parameters
    ----------
    d_bandpass : dict
        Same format as used in band_corrections.py:
        ``{band_name: {"freqs": array, "weights": array}, ...}``
    model_fn : callable
        JAX-traceable sky model.
    unit_conv : bool
        Passed through to make_bandpass_model.

    Returns
    -------
    bp_model_fn : callable(theta) -> (n_bands,)
    """
    band_names   = list(d_bandpass.keys())
    band_freqs   = [d_bandpass[b]["freqs"]   for b in band_names]
    band_weights = [d_bandpass[b].get("weights") for b in band_names]
    return make_bandpass_model(band_freqs, band_weights, model_fn, unit_conv)


# ---------------------------------------------------------------------------
# Scalar unit conversion (mirrors convert_units from band_corrections.py)
# ---------------------------------------------------------------------------

_PREFIX = {
    'n': 1e-9, 'u': 1e-6, 'm': 1e-3,
    'k': 1e3,  'M': 1e6,  'G': 1e9,
    'K': 1.0,  'J': 1.0,
}


def convert_units_jax(unit1, unit2, nu_ghz):
    """
    Unit conversion between K_CMB, K_RJ, and Jy/sr (JAX version).

    Parameters
    ----------
    unit1, unit2 : str   e.g. 'uK_CMB', 'K_RJ', 'Jysr'
    nu_ghz       : array-like, GHz

    Returns
    -------
    conversion_factor : jnp.ndarray, same shape as nu_ghz
    """
    nu_ghz = jnp.asarray(nu_ghz, dtype=jnp.float64)

    base1 = unit1.lstrip('nuμmkMG')
    base2 = unit2.lstrip('nuμmkMG')

    if 'K_CMB' in base1:
        if 'Jysr' in base2:
            cf = K_CMB2Jysr_jax(nu_ghz)
        elif 'K_RJ' in base2:
            cf = K_CMB2Jysr_jax(nu_ghz) / K_RJ2Jysr_jax(nu_ghz)
        else:
            cf = jnp.ones_like(nu_ghz)
    elif 'K_RJ' in base1:
        if 'Jysr' in base2:
            cf = K_RJ2Jysr_jax(nu_ghz)
        elif 'K_CMB' in base2:
            cf = K_RJ2Jysr_jax(nu_ghz) / K_CMB2Jysr_jax(nu_ghz)
        else:
            cf = jnp.ones_like(nu_ghz)
    else:  # Jysr
        if 'K_RJ' in base2:
            cf = 1.0 / K_RJ2Jysr_jax(nu_ghz)
        elif 'K_CMB' in base2:
            cf = 1.0 / K_CMB2Jysr_jax(nu_ghz)
        else:
            cf = jnp.ones_like(nu_ghz)

    prefac  = _PREFIX.get(unit1[0], 1.0)
    postfac = 1.0 / _PREFIX.get(unit2[0], 1.0) if unit2[0] in _PREFIX else 1.0

    return cf * prefac * postfac
