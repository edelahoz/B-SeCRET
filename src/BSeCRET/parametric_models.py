#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: elenadelahoz
"""


import numpy as np
import astropy.units as unit
import scipy.constants as cte


# =============================================================================
# Sky components models
# =============================================================================

def get_powlaw(nu, a, beta, nu_ref=None, uds_conv=1., 
               *args, **kwargs):
    """
    Function that calculates the sky emission as a powerlaw.

    Parameters
    ----------
    nu : nd-array
        Frequency at which the model is evaluated.
    a : nd-array
        Amplitude of the sky at nu_ref.
    beta : nd-array
        Exponent of the power law.
    nu_ref : Float
        Frequency at which the a is given.

    uds_conv : nd-array, optional
        Unit conversion factor. If uds_conv is None, then the units are not 
        changed. The default is None.

    Returns
    -------
    nd-array
        Sky emission modeled as: a * ((nu / nu_ref) ** beta).

    """     
    
    return a * ((nu / nu_ref) ** beta) * uds_conv
 
   
def get_powlawcurv(nu, a, beta, curv, nu_ref=None, nu_c=None, 
                   uds_conv=1., *args, **kwargs):
    """
    Function that calculates the sky emission as a powerlaw with a running 
    parameter.

    Parameters
    ----------
    nu : nd-array
        Frequency at which the model is evaluated.
    a : nd-array
        Amplitude of the sky at nu_ref.
    beta : nd-array
        Exponent of the power law.
    c : nd-array
        Curvature parameter.
    nu_ref : float
        Frequency at which the a is given.
    nu_c : float, optional
        Frequency at which curv is calculated. If the parameter is None then 
        nu_c = nu_ref. The default is None.
    share_pol : boolean, optional
        If True, it takes into account that Q and U values are provided in the 
        a. The default is False.
    uds_conv : nd-array, optional
        Unit conversion factor. If uds_conv is None, then the units are not 
        changed. The default is None.

    Returns
    -------
    nd-array
        Sky emission modeled as: a * (nu / nu_ref) ** (beta + curv * np.log(nu / nu_c))

    """     
    
    if nu_c is None: nu_c = nu_ref

    return a * (nu / nu_ref) ** (beta + curv * np.log(nu / nu_c)) * uds_conv


def get_ame_IAC(nu, a, nu_peak, sigma, uds_conv=1., **kwargs):
    """
    Function that evaluates the spinning dust model from the IAC.
    In flux log S = log A - 1/2 ((log(nu)-log(nu_peak))^2/sigma^2)).
    Ta = c^2/(2*k*nu^2) S antenna temperature where S is signal in flux.
    
    Parameters
    ----------
    AmpMap : float/array
        AmpMap is the amplitude at nu_ref in antenna temperature.
    nu : array
        DESCRIPTION.
    sigma : float
        Model factor.
    nuPeak : float
        frequency at which the Spinning dust model has a peak.
    nu_ref : float
        nu_ref is the frequency at which AmpMap is given.

    Returns
    -------
    Tant :float/array
        AME emission in antenna units.

    """
    
    #factor = convert_units("MJysr","uK_RJ",nu) 
    factor = (1 * unit.Jy / unit.sr).to(unit.K, equivalencies=unit.brightness_temperature(nu_peak * unit.GHz)).value * 1e6
    
    logS_ref = np.log(a / factor)
    B = np.log(nu / nu_peak) ** 2
    logS = logS_ref - 0.5 * B / sigma ** 2 
    T_thermo = np.exp(logS) * factor * uds_conv
    return T_thermo


def get_ame_IAC_ref(nu, a, nu_peak, sigma,  nu_ref=None, 
                uds_conv=1., **kwargs):
    """
    Function that evaluates the spinning dust model from the IAC.
    In flux log S = log A - 1/2 ((log(nu)-log(nu_peak))^2/sigma^2)).
    Ta = c^2/(2*k*nu^2) S antenna temperature where S is signal in flux.
    
    Parameters
    ----------
    AmpMap : float/array
        AmpMap is the amplitude at nu_ref in antenna temperature.
    nu : array
        DESCRIPTION.
    sigma : float
        Model factor.
    nuPeak : float
        frequency at which the Spinning dust model has a peak.
    nu_ref : float
        nu_ref is the frequency at which AmpMap is given.

    Returns
    -------
    Tant :float/array
        AME emission in antenna units.

    """
    
    #factor = convert_units("MJysr","uK_RJ",nu) 
    factor = (1 * unit.Jy / unit.sr).to(unit.K, equivalencies=unit.brightness_temperature(nu_ref * unit.GHz)).value * 1e6
    
    
    logS_ref = np.log(a / factor)
    Bo = np.log(nu_ref / nu_peak) ** 2
    B = np.log(nu / nu_peak) ** 2
    logS = logS_ref - 0.5 * (B-Bo) / sigma ** 2 
    Tant = np.exp(logS) * factor * uds_conv
    return Tant 

  
  
def get_cmb(nu, cmb, uds_conv=1., *args, **kwargs):
    """
    Function that calculates the sky emission as a constant.

    Parameters
    ----------
    cmb : nd-array
        Amplitude of the sky at nu_ref.
    nu : nd-array
        Frequency at which the model is evaluated.
    uds_conv : nd-array, optional
        Unit conversion factor. If uds_conv is None, then the units are not 
        changed. The default is None.

    Returns
    -------
    nd-array
        Sky emission modeled as: a 

    """
    
    return cmb * uds_conv
     
    

def get_mbb(nu, a, beta, T, nu_ref=None, uds_conv=1., 
            *args, **kwargs):
    """
    Function that calculates the sky emission as a modified black-body emission.

    Parameters
    ----------
    a : nd-array
        Amplitude of the sky at nu_ref.
    nu : nd-array
        Frequency at which the model is evaluated.
    beta : nd-array
        Emissivity of the modified black-body.
    T : nd-array
        Temperature of the modified black-body.
    nu_ref : float
        Frequency at which the a is given.
    share_pol : boolean, optional
        If True, it takes into account that Q and U values are provided in the 
        a. The default is False.
    uds_conv : nd-array, optional
        Unit conversion factor. If uds_conv is None, then the units are not 
        changed. The default is None.

    Returns
    -------
    nd-array
        Sky emission modeled as: a * ((nu/nu_ref)**beta) * factor 
        where factor is B(nu, T), the black-body function.
        
        If a division by zero occurs, the function returns -np.inf

    """   
    
    with np.errstate(divide='raise'):
        try:
            x_ref = cte.h * nu_ref * 1e9 / (cte.k * T)
            x = cte.h * nu * 1e9 / (cte.k * T)
            factor = (nu / nu_ref) ** 3 * (np.expm1(x_ref) / np.expm1(x))
            return  a * ((nu / nu_ref) ** beta) * factor * uds_conv
        except Exception:
            return -np.inf
        
        
def find_EM(a, nu, T_e):
    """
    Find EM from the freefree map at nu given T_e. 
    
    Parameters
    ----------
    AmpMap : array
        amplitude map in Antenna units.
    nu : float
        frequency (GHz).
    T_e : array
        Electron temperature (K).

    Returns
    -------
    EM : array
        Emission measure.

    """
    T4 = T_e * 1E-4
    gff = np.log( np.exp(5.960 - np.sqrt(3) / np.pi * np.log(nu * T4 ** (-1.5))) + np.exp(1))
    B = 0.05468 * T_e ** (-1.5)
    A = 10 ** 6 * T_e
    C = B * nu ** (-2) * gff
    EM = - (np.log(1 -a / A)) / C
    return EM
    

def get_draine(nu, a, T_e, EM=True, nu_ref=None, uds_conv=1., 
               **kwargs):
    """
    Function that calculates free-free emission (antenna units)

    Parameters
    ----------
    AmpMap : array
        IF EM is True, AmpMap = EM. Otherwise, AmpMap is the freefree emission 
        at nu_ref.
    nu : float/array
        Frequency at which the free-free emission is calculated (GHz).
    T_e : array
        Electron temperature (K).
    nu_ref : float
        If EM is False, nu_ref is the frequency at which AmpMap is given.
    EM : boolean, optional
        IF EM is True, AmpMap = EM. Otherwise, AmpMap is the freefree emission 
        at nu_ref. The default is True.

    Returns
    -------
    Fmap : array
        Free-free emission in antenna units.

    """
    
    EM = a if EM else find_EM(a, nu_ref, T_e)
    T4 = T_e * 1E-4

    gff = np.log( np.exp(5.960 - np.sqrt(3) / np.pi * np.log(nu * T4 **(-1.5))) + np.exp(1))
    tau = 0.05468 * T_e **(-1.5) * nu **(-2) * EM * gff
    Fmap = 10 ** 6 * T_e * (1.0 - np.exp(-tau))
    return Fmap * uds_conv
    

