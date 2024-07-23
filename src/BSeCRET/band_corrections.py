#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: elenadelahoz
"""

import sys
import numpy as np
import scipy.constants as cte
from functools import wraps
from numba import jit
import pysm3.units as u

def broadcast_unit_conv(f):
    @wraps(f)
    def wrapper(nu, *pos_args, uds_conv=None, sp="I", **kwargs):
        uds_conv = np.array([1]) if uds_conv is None else uds_conv
    
        try:
            ndim = pos_args[0].ndim
            if (ndim > 0) and (len(pos_args[0]) > 1): 
                axis = tuple(1 + i for i in range(pos_args[0].ndim))
                nu = np.expand_dims(nu, axis=axis)
                uds_conv = np.expand_dims(uds_conv, axis=axis)
        except AttributeError:
            pass
        

        if len(sp) == 2: 
            pars = pos_args[0]
            if pars[0].ndim == 0:
                pos_args = [np.array([pars[0], pars[1]]), *pars[2:]]
            elif pars[0].ndim > 0:
                pos_args = [np.vstack([pars[0], pars[1]]), *pars[2:]]
 

        return f(nu, *pos_args, uds_conv=uds_conv, **kwargs)

    return wrapper


def include_bandpass_correction(d_bandpass):
    def bandpass_correction(f):
        @wraps(f)
        def wrapper(bands, *pos_args, **kwargs):
            integrated_signal = np.zeros((bands.size) + pos_args[0].shape)
            
            for idx, band in enumerate(bands):
                band_freqs = d_bandpass[band]["freqs"]
                band_weights = d_bandpass[band]["weights"]
                
                integrated_signal[idx] = trapz(band_freqs, band_weights,
                                               f(band_freqs, *pos_args, **kwargs))

            return integrated_signal
    
        return wrapper
    return bandpass_correction


def include_bandpass_unit_correction(d_bandpass):
    def bandpass_correction(f):
        @wraps(f)
        def wrapper(bands, *pos_args, sp="I", **kwargs):
            if len(sp) == 2: 
                pars = pos_args[0]
                if pars[0].ndim == 0:
                    pos_args = [np.array([pars[0], pars[1]]), *pars[2:]]
                elif pars[0].ndim > 0:
                    pos_args = [np.vstack([pars[0], pars[1]]), *pars[2:]]
                    
            try:
                integrated_signal = np.zeros((bands.size,) + pos_args[0].shape)
            except AttributeError:
                integrated_signal = np.zeros((bands.size,))

            
            for idx, band in enumerate(bands):
                # Bandpass
                band_freqs = d_bandpass[band]["freqs"]
                band_weights = d_bandpass[band]["weights"]
                
                bandpass = np.vstack([band_freqs, band_weights]).T
                
                # Broadcast
                try:
                    ndim = pos_args[0].ndim
                    if (ndim > 0) and (len(pos_args[0]) > 1): 
                        axis = tuple(1 + i for i in range(pos_args[0].ndim))
                        band_freqs_broad = np.expand_dims(band_freqs, axis=axis)
                except AttributeError:
                    pass

                
                mixmat = f(band_freqs_broad, *pos_args, **kwargs)
                if mixmat.shape != ((band_freqs.size,) + integrated_signal.shape[1:]):
                    if ((mixmat.shape[0] != integrated_signal.shape[0]) and 
                        (integrated_signal.ndim - mixmat.ndim == 1)):
                        mixmat = np.repeat(mixmat[np.newaxis], band_freqs.size, axis=0)
                        
                integrated_signal[idx] = np.trapz(band_weights[..., np.newaxis] * mixmat, 
                                                  x=band_freqs, axis=0) / TCMB_conv(bandpass)
     
            return integrated_signal 
    
        return wrapper
    return bandpass_correction



# =============================================================================
# Bandpass correction
# =============================================================================

@jit
def trapz(x, y):
    return 0.5 * ((x[1:] - x[:-1]) * (y[1:] + y[:-1])).sum()


def normalize_weights(freqs, weights):
    """Normalize bandpass weights to support integration "in K_RJ"

    Bandpasses are assumed to be in power units, i.e. Jy/sr
    this function takes the input weights and multiplies them
    by the conversion factor from RJ to Jy/sr, so that when
    we do the integration with foregrounds defined in RJ units
    using these weights, we first convert to power and do the
    integration in power.
    Then they are also all multiplied by the integrated conversion
    factor from Jy/sr to RJ, so that the output of the integral
    is transformed back to RJ.

    Parameters
    ----------
    freqs : np.array
        array of frequency in GHz, without units
    weights : np.array
        array of weights, without units, if None, a top-hat
        bandpass (in power units) will be used

    Returns
    -------
    normalized_weights : np.array
        Normalized weights
    """
    if len(freqs) == 1:
        return np.array([1.0])
    else:
        if weights is None:
            weights = np.ones(len(freqs), dtype=np.float64)
        weights = weights / np.trapz(weights, freqs)
        weights = (weights * u.uK_RJ).to_value(
            (u.Jy / u.sr), equivalencies=u.cmb_equivalencies(freqs * u.GHz)
        )
        return weights / np.trapz(weights, freqs)



# =============================================================================
# Unit conversion
# =============================================================================

def TCMB_conv(nu):
    """
    Conversion from thermodynamic to antenna temperature
    
    nu: frequency, in GHz, *or* bandpass array with shape (N,2)
    
    """
    # Physical constants
    #h = 6.6e-27 # erg s
    h = 6.62607015e-27 # erg s
    #k = 1.4e-16 # erg K^-1
    k = 1.380649e-16 # erg K^-1
    #T_CMB = 2.73 # K
    T_CMB = 2.72548
    
    if np.isscalar(nu):
        x = h * nu * 1.0e9 / (k * T_CMB)
        conv = x**2 * np.exp(x) / (np.exp(x) - 1.0)**2
    else:
        x = h * nu[:,0] * 1.0e9 / (k * T_CMB)
        conv = x**2 * np.exp(x) / (np.exp(x) - 1.0)**2
        conv = np.trapz(conv * nu[:,1], x=nu[:,0]) / np.trapz(nu[:,1], x=nu[:,0])
    return conv


def FloatOrArray(model):
    """Decorator to modify models to allow computation across an array of
    frequencies, and for a single float.

    :param model: model function which we will decorate.
    :type model: function
    :return: wrapped function -- function

    """
    def decorator(nu, **kwargs):
        """Evaluate if nu is a float."""
        try:
            nu_float = float(nu)
            nu_float = np.array(nu)
            return model(nu_float, **kwargs) 
        except TypeError:
            try:
                """If not float, check if nu is one dimensional"""
                nu_1darray = np.asarray(nu)
                if not (nu_1darray.ndim == 1):
                    print("Frequencies must be float or convertable to 1d array.")
                    sys.exit(1)
                    """If it is 1d array evaluate model function over all its elements."""
                return np.array([model(x, **kwargs) for x in nu_1darray])
            except ValueError:
                """Fail if not convertable to 1d array"""
                print("Frequencies must be either float or convertable to array.")
                raise
                sys.exit(1)
    return decorator

def convert_units(unit1, unit2, nu):
    """Function to do unit conversions between Rayleigh-Jeans units, CMB
    units, and flux units.

    :param unit1: unit from which we are converting.
    :type unit1: str.
    :param unit2: unit to which we are converting.
    :type unit2: str.
    :param nu: frequency at which to calculate unit conversion.
    :type nu: float, np.ndarray.
    :returns: unit conversion coefficient - float, numpy.ndarray.
    """
    if "K_CMB" in unit1:
        #first deal with the unit conversion
        if "Jysr" in unit2:
            conversion_factor = K_CMB2Jysr(nu)
        elif "K_RJ" in unit2:
            conversion_factor = K_CMB2Jysr(nu) / K_RJ2Jysr(nu)
        elif "K_CMB" in unit2:
            conversion_factor = np.ones_like(nu)
        else:
            print("Incorrect format or unit.")

    elif "K_RJ" in unit1:
        if "Jysr" in unit2:
            conversion_factor = K_RJ2Jysr(nu)
        elif "K_CMB" in unit2:
            conversion_factor = K_RJ2Jysr(nu) / K_CMB2Jysr(nu)
        elif "K_RJ" in unit2:
            conversion_factor = np.ones_like(nu)
        else:
            print("Incorrect format or unit.")

    elif "Jysr" in unit1:
        if "Jysr" in unit2:
            conversion_factor = np.ones_like(nu)
        elif "K_RJ" in unit2:
            conversion_factor = 1. / K_RJ2Jysr(nu)
        elif "K_CMB" in unit2:
            conversion_factor = 1. / K_CMB2Jysr(nu)
        else:
            print("Incorrect format or unit.")

    # Now deal with the magnitude
    if "n" in unit1[0]:
        prefac = 1.e-9
    elif "u" in unit1[0]:
        prefac = 1.e-6
    elif "m" in unit1[0]:
        prefac = 1.e-3
    elif "k" in unit1[0]:
        prefac = 1.e3
    elif "M" in unit1[0]:
        prefac = 1.e6
    elif "G" in unit1[0]:
        prefac = 1.e9
    elif "K" in unit1[0]:
        prefac = 1.
    elif "J" in unit1[0]:
        prefac = 1.
    else:
        print("Invalid format for unit1 in convert_units")
        sys.exit(1)

    if "n" in unit2[0]:
        postfac = 1.e9
    elif "u" in unit2[0]:
        postfac = 1.e6
    elif "m" in unit2[0]:
        postfac = 1.e3
    elif "k" in unit2[0]:
        postfac = 1.e-3
    elif "M" in unit2[0]:
        postfac = 1.e-6
    elif "G" in unit2[0]:
        postfac = 1.e-9
    elif "K" in unit2[0]:
        postfac = 1.
    elif "J" in unit2[0]:
        postfac = 1.
    else:
        print("Invalid format for unit2 in convert_units")
        sys.exit(1)

    return np.array(conversion_factor * prefac * postfac)

@FloatOrArray
def K_CMB2Jysr(nu): 
    """Kelvin_CMB to Janskies per steradian. Nu is in GHz.

    :param nu: frequency in GHz at which to calculate unit conversion.
    :type nu: float, numpy.ndarray
    :return: unit conversion coefficient - float.
    
    """
    return dB(nu, 2.7255) * 1.e26

@FloatOrArray
def K_RJ2Jysr(nu):
    """Kelvin_RJ to Janskies per steradian. Nu is in GHz.

    :param nu: frequency in GHz at which to calculate unit conversion.
    :type nu: float, numpy.ndarray.                                                                                                                      
    :return: unit conversion coefficient - float. 
    
    """
    return  2. * (nu * 1.e9 / cte.c) ** 2 * cte.k * 1.e26

def B(nu, T):
    """Planck function. 

    :param nu: frequency in GHz at which to evaluate planck function.
    :type nu: float.
    :param T: temperature of black body. 
    :type T: float.
    :return: float -- black body brightness.

    """
    x = cte.h * nu * 1.e9 / cte.k / T
    return 2. * cte.h * (nu * 1.e9) ** 3 / cte.c ** 2 / np.expm1(x)

def dB(nu, T):
    """Differential planck function. 
    
    :param nu: frequency in GHz at which to evaluate differential planck function.
    :type nu: float.
    :param T: temperature of black body. 
    :type T: float.
    :return: float -- differential black body function. 

    """
    x = cte.h * nu * 1.e9 / cte.k / T
    return B(nu, T) / T * x * np.exp(x) / np.expm1(x)
