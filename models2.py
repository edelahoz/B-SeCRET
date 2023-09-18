#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 29 15:41:11 2023

@author: elenadelahoz
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sky models and prior functions.

@author: elenadelahoz
"""

import os
import sys
import inspect
import numpy as np
import xarray as xr
import astropy.units as unit
import scipy.constants as cte
from functools import wraps, lru_cache, partial


try:
    from .fastcc.fastcc import fastcc_setup
    from .fastcc.interpcc import interpcc_setup
except ImportError:
    from fastcc.fastcc import fastcc_setup
    from fastcc.interpcc import interpcc_setup

# =============================================================================
# Sky components models
# =============================================================================

class Model:
    
    def __init__(self, d_comp, sp=None, d_sys=None, subsets=None, 
                 fixed_pars=None, **kwargs):
        
        
        assert isinstance(d_comp, dict), """d_comp must be a dictionary with 
        the name of the component as key and the function as value"""
        
        
        self.components = list(d_comp.keys())
        self.comp_models = d_comp
        
        self.sp = sp
        self.parameters = {}
        self.idx_par = {}
        self.parnames = []
        
        idx_par = 0 # initialize parameter index
        for comp, func in zip(self.components, self.comp_models.values()):
            sig = inspect.signature(func)
            aux = [par.name for par in sig.parameters.values() if self._cond(par)][1:]
            if self.sp is not None:
                self.parameters[comp] = [f"{aux[0]}{'_' + comp[0] if aux[0] == 'a' else ''}{sp_par}" for sp_par in sp ]
            else:
                self.parameters[comp] = [f"{aux[0]}_{comp[0]}"] 
            self.parameters[comp] += [f"{p}_{comp[0]}" for p in aux[1:]]
            self.idx_par[comp] = np.arange(idx_par, idx_par + len(self.parameters[comp]))
            self.parnames.extend(self.parameters[comp])
            idx_par += len(self.parameters[comp])
                
        if d_sys is not None:
            self.systematics = list(d_sys.keys())
            self.syst_models = d_sys.values()
            
            for syst, func in zip(self.systematics, self.syst_models.values()):
                raise NotImplementedError('check where the emission goes')
                sig = inspect.signature(func)
                aux = [par.name for par in sig.parameters.values() if self._cond(par)][2:]
                self.parameters[syst] = aux
                
                self.idx_par[syst] = np.arange(idx_par, idx_par + len(self.parameters[syst]))
                self.parnames.append(self.parameters[syst])
                idx_par += len(self.parameters[syst])
        else:
            self.systematics = None
            self.sys_models = None
        
        self.fixed_pars = fixed_pars
        self.subsets = subsets
        self.kwargs = kwargs
        
        
    @property
    def subsets(self):
        return self._subsets

    @subsets.setter
    def subsets(self, d_subpar):
        if d_subpar is None:
            self._subsets = None
        else:
            user_parnames = set()
            for pars in d_subpar.values():
                user_parnames.update(pars)
            if set(self.parnames) != user_parnames: 
                raise ValueError("The input parnames are different from the model parameters")

            self._subsets = d_subpar
        
    
    @staticmethod
    def _cond(par: inspect.Parameter) -> bool:
        if par.default != inspect._empty:
            return False
        elif par.name in ["args", "kwargs"]:
            return False
        else:
            return True
        
    def get_fit_par(self, subset=None):
        if self.subsets is None:
            return np.ones(len(self.parnames))
        else:
            if subset is None: raise ValueError('Must specify subset')
            return np.in1d(self.parnames, self.subsets[subset])
        
    
    def generate_model(self, subset=None, fit_clusters=False, **kwargs):
        """
        Return a function model that requires only freqs, theta_fit and ,
        optionally cond_theta.

        Parameters
        ----------
        subset : TYPE, optional
            DESCRIPTION. The default is None.
        fit_clusters : TYPE, optional
            DESCRIPTION. The default is False.
        **kwargs : TYPE
            DESCRIPTION.

        Raises
        ------
        ValueError
            DESCRIPTION.

        Returns
        -------
        model : TYPE
            DESCRIPTION.

        """
            
        def _reshape_parameters(pars, sp, **kwargs):
            n_sp = len(sp)
            if n_sp > 1 and pars.ndim == 1:
                return [np.vstack([p for p in pars[:n_sp]]), *pars[n_sp:]]
            elif n_sp > 1 and pars.ndim > 1:
                return [np.squeeze(np.vstack([p for p in pars[:n_sp]])), *pars[n_sp:] ]  
            else:
                return [*pars]
            
        def _model(freqs, theta_fit, cond_theta=None, fit_par=None, 
                   fixed_pars=None, comp_models=None, sys_models=None, 
                   idx_par=None, fit_clusters=False, sp=None, **kwargs):
            
            if fixed_pars is None: fixed_pars = {}
            if sp is None: sp = 'I'
            
            # Theta
            if fit_par is not None:
                theta_fit = iter(theta_fit)
                theta_fixed = iter(cond_theta)
                
                if not fit_clusters:
                    theta = np.array([next(theta_fit) if bpar else next(theta_fixed) for bpar in fit_par])
                else: 
                    clus_npix = cond_theta.shape[-1]
                    theta = np.array([np.repeat(next(theta_fit), clus_npix) if bpar else next(theta_fixed) for bpar in fit_par])
                    theta = np.squeeze(theta)
                
            else:
                if fit_clusters: 
                    raise NotImplementedError("Need to check")
                    clus_npix = next(kwargs["clus_npix"])
                theta = theta_fit
                
        
            emission = 0
            for comp, comp_model in comp_models.items():
                emission = emission + comp_model(freqs, theta[idx_par[comp]], sp=sp,
                                       **fixed_pars[comp], **kwargs)
                
            if fit_clusters and (clus_npix == 1) and (emission.ndim == 1): emission = emission[..., np.newaxis]
                  
            if sys_models is not None:
                for syst, sys_model in sys_models.items():
                    emission = sys_model(freqs, emission, theta[idx_par[syst]], **kwargs)
                
            return emission
        
        
        if self.subsets is not None:
            if subset is None:
                raise ValueError("User must specify which subspace is going to be sampled")
            else:
                parnames_fit = self.subsets[subset]
        
            fit_par = np.in1d(self.parnames, parnames_fit)
        else:
            fit_par = None
        
        model = partial(_model, fit_par=fit_par, fixed_pars=self.fixed_pars,
                        comp_models=self.comp_models, sys_models=self.sys_models,
                        idx_par=self.idx_par, sp=self.sp, fit_clusters=fit_clusters, 
                        **self.kwargs,  **kwargs)
        return model


    
    
    

def broadcast(f):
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


@broadcast
def get_powlaw(nu, a, beta, nu_ref=None, uds_conv=None, 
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
 
@broadcast        
def get_powlawcurv(nu, a, beta, curv, nu_ref=None, nu_c=None, 
                   uds_conv=None, *args, **kwargs):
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

@broadcast
def get_ame_IAC(nu, a, nu_peak, sigma, uds_conv=None, **kwargs):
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

@broadcast
def get_ame_IAC_ref(nu, a, nu_peak, sigma,  nu_ref=None, 
                uds_conv=None, **kwargs):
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

  
@broadcast   
def get_cmb(nu, cmb, uds_conv=None, *args, **kwargs):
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
     
    
@broadcast
def get_mbb(nu, a, beta, T, nu_ref=None, uds_conv=None, 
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
    
@broadcast
def get_draine(nu, a, T_e, EM=True, nu_ref=None, uds_conv=None, 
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
    

# =============================================================================
# Priors model
# =============================================================================

class Prior:
    def __init__(self, prior_list, parnames, **kwargs):
        self.priors = []
        
        for prior in prior_list:
            idx_prior = np.where(np.in1d(parnames, prior[0]))[0]
            
            if hasattr(prior[1], '__call__'): # check if it is a function
                prior_func = prior[1]
            elif isinstance(prior[1], str):
                prior_func = getattr(self, f"log_{prior[1]}")
            
            p_args = prior[2:] if len(prior) >= 3 else []
                
            self.priors.append((idx_prior, prior_func, *p_args))
    
    def generate_prior(self, fit_clusters=False, fit_par=None):
        

        def prior_model(theta, cond_theta=None):
            
            if cond_theta is not None:
                theta_fit = iter(theta)
                theta_fixed = iter(cond_theta)
            
                if not fit_clusters:
                    theta = np.array([next(theta_fit) if bpar else next(theta_fixed) for bpar in fit_par])
                else: 
                    clus_npix = cond_theta.shape[-1]
                    theta = np.array([np.repeat(next(theta_fit), clus_npix) if bpar else next(theta_fixed) for bpar in fit_par])
                    theta = np.squeeze(theta)
            out = 0
            for idx, p_func, p_args in self.priors:
                vals = theta[idx]
                if fit_clusters and fit_par[idx] and vals.shape[-1] > 1:
                    vals = vals.squeeze()[0]

                out += p_func(vals, *p_args)
            return out
            
        return prior_model
    
    @staticmethod
    def log_positive(value, *args, **kwargs):
        """
        Funtion that returns the log function of the step function.
    
        Parameters
        ----------
        value : float
            Input value.
    
        Returns
        -------
        float
            Returns zero if value is positive, -infinity otherwise.
    
        """
        return -np.inf if value < 0 else 0
    
    @staticmethod
    def log_gaussian(value, mean, std, *args, **kwargs):
        """
        Funtion that returns the logarithm of the Gaussian distribution.
    
        Parameters
        ----------
        value : float
            Input value.
        mean : float
            Mean of the distribution.
        std : float
            Standard deviation of the distribution.
    
        Returns
        -------
        float
            Returns -0.5 * ((value - mean) ** 2 / (std ** 2) + np.log(2 * np.pi * std ** 2)).
    
        """
        return -0.5 * ((value - mean) ** 2 / (std ** 2) + np.log(2 * np.pi * std ** 2))
    
    @staticmethod
    def log_gaussian_positive(value, mean, std, *args, **kwargs):
        """
        Funtion that returns the logarithm of the Gaussian distribution if the input
        value is positive.
    
        Parameters
        ----------
        value : float
            Input value.
        mean : float
            Mean of the distribution.
        std : float
            Standard deviation of the distribution.
    
        Returns
        -------
        float
            Returns -0.5 * ((value - mean) ** 2 / (std ** 2) + np.log(2 * np.pi * std ** 2))
            if the input value is positive, -infinity otherwise.
    
        """
        if value < 0:
            return -np.inf 
        else:
            return -0.5 * ((value - mean) ** 2 / (std ** 2) + np.log(2 * np.pi * std ** 2))
    
    @staticmethod
    def log_uniform(value, vmin, vmax, *args, **kwargs):
        """
        Funtion that returns the logarithm of the uniform distribution U(vmin, vmax).
    
        Parameters
        ----------
        value : float
            Input value.
        vmin : float
            Interval's minimum.
        vmin : float
            Interval's maximum.    
    
        Returns
        -------
        float
            Returns zero if the input value belongs to the inverval [vmin, vmax], 
            -infinity otherwise.
    
        """
        return 0.0 if vmin <= value <= vmax else -np.inf
    
    @staticmethod
    def log_uniform_gaussian(value, vmin, vmax, mean, std, *args, **kwargs):
        """
        Funtion that returns the logarithm of the Gaussian distribution if the input
        value belongs to the inverval [vmin, vmax].
    
        Parameters
        ----------
        value : float
            Input value.
        vmin : float
            Interval's minimum.
        vmin : float
            Interval's maximum.    
        mean : float
            Mean of the distribution.
        std : float
            Standard deviation of the distribution.
    
        Returns
        -------
        float
            Returns -0.5 * ((value - mean) ** 2 / (std ** 2) + np.log(2 * np.pi * std ** 2))
            if the input value belongs to the inverval [vmin, vmax], -infinity otherwise.
    
        """
        return -0.5 * ((value - mean) ** 2 / (std ** 2) + np.log(2 * np.pi * std ** 2)) if vmin <= value <= vmax else -np.inf

# =============================================================================
# Systematics
# =============================================================================

def add_abs_cal(freqs, theta, signal, **kwargs):
    
    
    if (theta.shape== signal.shape):
        return theta * signal
    elif (theta.shape == freqs.shape) and signal.ndim == 2:
        return (theta * signal.T).T
    else:
        raise ValueError("calibration factors must be a 1dim array of size N_freq or same shape as the signal")


def get_comp_cc(comp, comp_model, theta, freqs, channels=None, 
                nu_c=None, nu_ref=None, path_cc=None, **kwargs):
    
    if theta.ndim == 2:
        cc = np.ones((freqs.size, theta.shape[1]))
    else:
        cc = np.ones(freqs.shape)
    
    if path_cc is None: path_cc = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fastcc")
    file = os.path.join(path_cc, 'ricardo_cc/c_td_10-40_beta_hfi_bps_pr3.fits')
    
    mbb_channels = ['P100', 'P143', 'P217', 'P353', 'P545', 'P857']
    
    d_fcc = {'Q311': {"td":False, "detector":True, "debug":False, "option":3},
             'Q313': {"td":False, "detector":True, "debug":False, "option":3},
             'WK': {"td":False, "detector":False, "debug":False, "option":3},
             'WKa': {"td":False, "detector":False, "debug":False, "option":3},
             'WQ': {"td":False, "detector":False, "debug":False, "option":3},
             'WV': {"td":False, "detector":False, "debug":False, "option":3},
             'WW': {"td":False, "detector":False, "debug":False, "option":3},
             'P30': {"td":False, "detector":False, "debug":False, "option":3},
             'P44': {"td":False, "detector":False, "debug":False, "option":3}, 
             'P70': {"td":False, "detector":False, "debug":False, "option":3}, 
             'P100': {"td":False, "detector":False, "debug":False, "option":3}, 
             'P143': {"td":False, "detector":False, "debug":False, "option":3},  
             'P217': {"td":False, "detector":False, "debug":False, "option":3}, 
             'P353': {"td":False, "detector":False, "debug":False, "option":3}, 
             'P545': {"td":False, "detector":False, "debug":False, "option":3},  
             'P857': {"td":False, "detector":False, "debug":False, "option":3}, }

    d_icc = {'P100': {"infile":file, "band":'P100', "method":3}, 
             'P143': {"infile":file, "band":'P143', "method":3},  
             'P217': {"infile":file, "band":'P217', "method":3}, 
             'P353': {"infile":file, "band":'P353', "method":3}, 
             'P545': {"infile":file, "band":'P545', "method":3},  
             'P857': {"infile":file, "band":'P857', "method":3}, }
    
    var_f = False
    if comp == "cmb":
        return cc
    elif comp == "synch":
        if comp_model == "pl":
            alpha = 2 + theta[1]
        elif comp_model == "plc":
            if nu_c is None: nu_c = nu_ref
            var_f = True
            if theta.ndim == 2:
                alpha = 2 + theta[1] + theta[2] * np.log(freqs[..., np.newaxis] / nu_c)
            else:
                alpha = 2 + theta[1] + theta[2] * np.log(freqs / nu_c)
    elif comp == "freefree":
        alpha = 2 - np.array([2.14])
    elif comp == "ame":
        var_f = True
        if theta.ndim == 2:
            alpha = 2 - np.log(freqs[..., np.newaxis] / theta[1]) / theta[2] ** 2
        else:
            alpha = 2 - np.log(freqs / theta[1]) / theta[2] ** 2
    elif comp == "dust":
        alpha = 2 + theta[1]
        bd, td = theta[1], theta[2]
        

            
    for i, channel in enumerate(channels):
        if comp == "dust" and (channel in mbb_channels):
            cc[i] = interpcc_setup(**d_icc[channel])(bd=bd + 2, td=td)
        elif channel in d_fcc.keys():                
            if var_f:
                cc[i] = fastcc_setup(channel, **d_fcc[channel])(alpha[i])
            else:
                cc[i] = fastcc_setup(channel, **d_fcc[channel])(alpha)
        else:
            pass
        
    return cc


def np_cache(function):
    @wraps(function)
    def wrapper(np_array, np_array2, *args, **kwargs):
        hashable_array = array_to_tuple(np_array)
        hashable_array2 = array_to_tuple(np_array2)
        return cached_wrapper(hashable_array, hashable_array2, *args, **kwargs)

    @lru_cache
    def cached_wrapper(hashable_array, hashable_array2, *args, **kwargs):
        array = np.array(hashable_array)
        array2 = np.array(hashable_array2)
        return function(array, array2, *args, **kwargs)

    def array_to_tuple(np_array):
        """Iterates recursivelly."""
        try:
            return tuple(array_to_tuple(_) for _ in np_array)
        except TypeError:
            return np_array

    # copy lru_cache attributes over too
    wrapper.cache_info = cached_wrapper.cache_info
    wrapper.cache_clear = cached_wrapper.cache_clear

    return wrapper


@np_cache
def get_comp_cc2(freqs, theta, comp, comp_model, channels=None, 
                 nu_c=None, nu_ref=None, path_cc=None, **kwargs):
    
    if theta.ndim == 2:
        cc = np.ones((freqs.size, theta.shape[1]))
    else:
        cc = np.ones(freqs.shape)
    
    if path_cc is None: path_cc = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fastcc")
    file = os.path.join(path_cc, 'ricardo_cc/c_td_10-40_beta_hfi_bps_pr3.fits')
    
    mbb_channels = ['P100', 'P143', 'P217', 'P353', 'P545', 'P857']
    
    d_fcc = {'Q311': {"td":False, "detector":True, "debug":False, "option":3},
             'Q313': {"td":False, "detector":True, "debug":False, "option":3},
             'WK': {"td":False, "detector":False, "debug":False, "option":3},
             'WKa': {"td":False, "detector":False, "debug":False, "option":3},
             'WQ': {"td":False, "detector":False, "debug":False, "option":3},
             'WV': {"td":False, "detector":False, "debug":False, "option":3},
             'WW': {"td":False, "detector":False, "debug":False, "option":3},
             'P30': {"td":False, "detector":False, "debug":False, "option":3},
             'P44': {"td":False, "detector":False, "debug":False, "option":3}, 
             'P70': {"td":False, "detector":False, "debug":False, "option":3}, 
             'P100': {"td":False, "detector":False, "debug":False, "option":3}, 
             'P143': {"td":False, "detector":False, "debug":False, "option":3},  
             'P217': {"td":False, "detector":False, "debug":False, "option":3}, 
             'P353': {"td":False, "detector":False, "debug":False, "option":3}, 
             'P545': {"td":False, "detector":False, "debug":False, "option":3},  
             'P857': {"td":False, "detector":False, "debug":False, "option":3}, }

    d_icc = {'P100': {"infile":file, "band":'P100', "method":3}, 
             'P143': {"infile":file, "band":'P143', "method":3},  
             'P217': {"infile":file, "band":'P217', "method":3}, 
             'P353': {"infile":file, "band":'P353', "method":3}, 
             'P545': {"infile":file, "band":'P545', "method":3},  
             'P857': {"infile":file, "band":'P857', "method":3}, }
    
    var_f = False
    if comp == "cmb":
        return cc
    elif comp == "synch":
        if comp_model == "pl":
            alpha = 2 + theta[0]
        elif comp_model == "plc":
            if nu_c is None: nu_c = nu_ref
            var_f = True
            if theta.ndim == 2:
                alpha = 2 + theta[0] + theta[1] * np.log(freqs[..., np.newaxis] / nu_c)
            else:
                alpha = 2 + theta[0] + theta[1] * np.log(freqs / nu_c)
    elif comp == "freefree":
        alpha = 2 - np.array([2.14])
    elif comp == "ame":
        if comp_model == 'IAC':
            var_f = True
            if theta.ndim == 2:
                alpha = 2 - np.log(freqs[..., np.newaxis] / theta[0]) / theta[1] ** 2
            else:
                alpha = 2 - np.log(freqs / theta[0]) / theta[1] ** 2
        elif comp_model == 'IACr':
            alpha = 2 - np.log(theta[0] / nu_ref) / theta[1] ** 2
            
    elif comp == "dust":
        alpha = 2 + theta[0]
        bd, td = theta[0], theta[1]
        

            
    for i, channel in enumerate(channels):
        if comp == "dust" and (channel in mbb_channels):
            cc[i] = interpcc_setup(**d_icc[channel])(bd=bd + 2, td=td)
        elif channel in d_fcc.keys():                
            if var_f:
                cc[i] = fastcc_setup(channel, **d_fcc[channel])(alpha[i])
            else:
                cc[i] = fastcc_setup(channel, **d_fcc[channel])(alpha)
        else:
            pass
        
    return cc

def add_color_corr(freqs, theta, signal, path_cc=None, channels=None,
                   idx_par=None, precomp_cc=False, **kwargs):
    
    cc = np.ones(signal.shape)
    
    if path_cc is None: path_cc = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fastcc")
    file = os.path.join(path_cc, 'ricardo_cc/c_td_10-40_beta_hfi_bps_pr3.fits')
    
    mbb_channels = ['P100', 'P143', 'P217', 'P353', 'P545', 'P857']
    
    d_fcc = {'Q311': {"td":False, "detector":True, "debug":False, "option":3},
             'Q313': {"td":False, "detector":True, "debug":False, "option":3},
             'WK': {"td":False, "detector":False, "debug":False, "option":3},
             'WKa': {"td":False, "detector":False, "debug":False, "option":3},
             'WQ': {"td":False, "detector":False, "debug":False, "option":3},
             'WV': {"td":False, "detector":False, "debug":False, "option":3},
             'WW': {"td":False, "detector":False, "debug":False, "option":3},
             'P30': {"td":False, "detector":False, "debug":False, "option":3},
             'P44': {"td":False, "detector":False, "debug":False, "option":3}, 
             'P70': {"td":False, "detector":False, "debug":False, "option":3}, 
             'P100': {"td":True, "detector":False, "debug":False, "option":3}, 
             'P143': {"td":True, "detector":False, "debug":False, "option":3},  
             'P217': {"td":True, "detector":False, "debug":False, "option":3}, 
             'P353': {"td":True, "detector":False, "debug":False, "option":3}, 
             'P545': {"td":True, "detector":False, "debug":False, "option":3},  
             'P857': {"td":True, "detector":False, "debug":False, "option":3}, }

    d_icc = {'P100': {"infile":file, "band":'P100', "method":3}, 
             'P143': {"infile":file, "band":'P143', "method":3},  
             'P217': {"infile":file, "band":'P217', "method":3}, 
             'P353': {"infile":file, "band":'P353', "method":3}, 
             'P545': {"infile":file, "band":'P545', "method":3},  
             'P857': {"infile":file, "band":'P857', "method":3}, }
    
    
    if precomp_cc:
        mask = ~np.in1d(channels, mbb_channels)
        cc[mask] = theta[2:]
        bd, td = theta[:2]
        for i, channel in zip(np.argwhere( ~ mask)[:,0], mbb_channels):  
            cc[i] = interpcc_setup(**d_icc[channel])(bd=bd + 2, td=td)
    else:
        
        def func(y):
            mask = signal[ini:end +1] > 0
            if mask.sum() >= 2:
                return np.polyfit(np.log(freqs[ini : end + 1][mask]), np.log(y[ini :end + 1][mask]), deg=1)[0]
            else: 
                raise ValueError('Negative signal')
                
        for i, channel in enumerate(channels):
            if channel in mbb_channels:
                bd, td = theta
                
                cc[i] = interpcc_setup(**d_icc[channel])(bd=bd + 2, td=td)
            elif channel in d_fcc.keys():                
                ini = i - 1 if i - 1 >= 0 else i
                end = i + 1 if i + 1 < signal.shape[0] else i
                
                try:
                    alpha = xr.apply_ufunc(func, signal)
                except Exception:
                    import pdb
                    pdb.set_trace()
                cc[i] = fastcc_setup(channel, **d_fcc[channel])(alpha)
            else:
                pass
        
    return signal / cc
# =============================================================================
# Unit conversion
# =============================================================================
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
