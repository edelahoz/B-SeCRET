import os
import numpy as np
from functools import wraps, lru_cache

from .fastcc.fastcc import fastcc_setup
from .fastcc.interpcc import interpcc_setup



# =============================================================================
# Systematics
# =============================================================================

def add_abs_cal(freqs, theta, signal, **kwargs):
    """Apply multiplicative absolute-calibration factors to a signal.

    Parameters
    ----------
    freqs : numpy.ndarray
        Frequencies associated with the signal.
    theta : numpy.ndarray
        Calibration factors, either matching ``signal`` or containing one
        factor per frequency.
    signal : numpy.ndarray
        Model signal to calibrate.

    Returns
    -------
    numpy.ndarray
        Calibrated signal.

    Raises
    ------
    ValueError
        If the calibration factors cannot be broadcast over the signal.
    """
    
    if (theta.shape== signal.shape):
        return theta * signal
    elif (theta.shape == freqs.shape) and signal.ndim == 2:
        return (theta * signal.T).T
    else:
        raise ValueError("calibration factors must be a 1dim array of size N_freq or same shape as the signal")


def get_comp_cc(comp, comp_model, theta, freqs, channels=None, 
                nu_c=None, nu_ref=None, path_cc=None, **kwargs):
    """Calculate color-correction factors for a model component.

    The function dispatches to the bundled ``fastcc`` or ``interpcc``
    calibration tables according to the component and instrument channel.

    Parameters
    ----------
    comp : str
        Component name, such as ``"synch"`` or ``"dust"``.
    comp_model : str
        Component model variant.
    theta : numpy.ndarray
        Component parameters, optionally with a cluster axis.
    freqs : numpy.ndarray
        Channel frequencies.
    channels : sequence of str, optional
        Instrument channel names.
    nu_c, nu_ref : float, optional
        Curvature and reference frequencies used by curved spectra.
    path_cc : str, optional
        Location of the color-correction data directory.

    Returns
    -------
    numpy.ndarray
        Correction factor for each channel (and cluster, when applicable).
    """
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
    """Cache a function whose first two arguments are NumPy arrays.

    Arrays are converted to recursively nested tuples for use as keys in an
    unbounded :func:`functools.lru_cache`.  The returned wrapper exposes the
    cache's ``cache_info`` and ``cache_clear`` methods.
    """
    @wraps(function)
    def wrapper(np_array, np_array2, *args, **kwargs):
        """Convert array arguments to hashable keys and call the cache."""
        hashable_array = array_to_tuple(np_array)
        hashable_array2 = array_to_tuple(np_array2)
        return cached_wrapper(hashable_array, hashable_array2, *args, **kwargs)

    @lru_cache(maxsize=None)
    def cached_wrapper(hashable_array, hashable_array2, *args, **kwargs):
        """Reconstruct arrays and evaluate the original function."""
        array = np.array(hashable_array)
        array2 = np.array(hashable_array2)
        return function(array, array2, *args, **kwargs)

    def array_to_tuple(np_array):
        """Convert nested array-like values into hashable tuples."""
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
    """Cached color-correction calculation for component parameters.

    This variant caches the result using the frequency and parameter arrays,
    and uses the parameter ordering expected by the newer component-model
    interface.

    Parameters are the same as :func:`get_comp_cc`, with ``comp`` and
    ``comp_model`` selecting the component implementation.

    Returns
    -------
    numpy.ndarray
        Correction factors for the requested channels.
    """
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
    """Apply color corrections to a component signal.

    Parameters
    ----------
    freqs : numpy.ndarray
        Frequencies associated with the channels.
    theta : numpy.ndarray
        Spectral parameters and, when ``precomp_cc`` is true, precomputed
        non-millimetre color corrections.
    signal : numpy.ndarray
        Signal to correct.
    path_cc : str, optional
        Location of the color-correction data directory.
    channels : sequence of str, optional
        Instrument channel names.
    idx_par : optional
        Reserved parameter-index information accepted by the public API.
    precomp_cc : bool, default=False
        Use supplied corrections for non-millimetre channels.

    Returns
    -------
    numpy.ndarray
        Signal divided by the channel color-correction factors.
    """
    import xarray as xr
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
            """Estimate a local spectral index from positive signal values."""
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
                except Exception as exc:
                    raise RuntimeError(
                        "Could not estimate the local spectral index for "
                        f"channel {channel!r}."
                    ) from exc
                cc[i] = fastcc_setup(channel, **d_fcc[channel])(alpha)
            else:
                pass
        
    return signal / cc
