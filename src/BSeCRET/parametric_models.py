import numpy as np
import astropy.units as unit
import scipy.constants as cte


# =============================================================================
# Sky components models
# =============================================================================

def get_powlaw(nu, a, beta, nu_ref=None, uds_conv=1., 
               *args, **kwargs):
    """Evaluate a power-law sky-emission model.

    Parameters
    ----------
    nu : array-like
        Frequency in GHz at which the model is evaluated.
    a : array-like
        Amplitude at ``nu_ref``.
    beta : array-like
        Power-law spectral index.
    nu_ref : float
        Reference frequency in GHz.
    uds_conv : array-like, default=1.
        Multiplicative unit-conversion factor.

    Returns
    -------
    nd-array
        Sky emission ``a * (nu / nu_ref)**beta * uds_conv``.

    """     
    
    return a * ((nu / nu_ref) ** beta) * uds_conv
 
   
def get_powlawcurv(nu, a, beta, curv, nu_ref=None, nu_c=None, 
                   uds_conv=1., *args, **kwargs):
    """Evaluate a power law with logarithmically varying spectral index.

    Parameters
    ----------
    nu : array-like
        Frequency in GHz at which the model is evaluated.
    a : array-like
        Amplitude at ``nu_ref``.
    beta : array-like
        Spectral index at the curvature reference frequency.
    curv : array-like
        Spectral-curvature coefficient.
    nu_ref : float
        Reference frequency in GHz for the amplitude.
    nu_c : float, optional
        Frequency in GHz used in the curvature term. Defaults to ``nu_ref``.
    uds_conv : array-like, default=1.
        Multiplicative unit-conversion factor.

    Returns
    -------
    nd-array
        Sky emission ``a * (nu / nu_ref)**(beta + curv*log(nu/nu_c))``.

    """     
    
    if nu_c is None: nu_c = nu_ref

    return a * (nu / nu_ref) ** (beta + curv * np.log(nu / nu_c)) * uds_conv


def get_ame_IAC(nu, a, nu_peak, sigma, uds_conv=1., **kwargs):
    """Evaluate the IAC spinning-dust/AME spectrum.
    
    Parameters
    ----------
    nu : array-like
        Frequency in GHz.
    a : array-like
        Amplitude in antenna temperature units.
    nu_peak : float
        Peak frequency in GHz.
    sigma : float
        Log-frequency width of the spectrum.
    uds_conv : array-like, default=1.
        Multiplicative unit-conversion factor.

    Returns
    -------
        numpy.ndarray
        AME emission in antenna-temperature units.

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
    """Evaluate the IAC AME spectrum normalized at a reference frequency.
    
    Parameters
    ----------
    nu : array-like
        Frequency in GHz.
    a : array-like
        Amplitude in antenna temperature units at ``nu_ref``.
    nu_peak : float
        Peak frequency in GHz.
    sigma : float
        Log-frequency width of the spectrum.
    nu_ref : float
        Frequency in GHz at which ``a`` is defined.
    uds_conv : array-like, default=1.
        Multiplicative unit-conversion factor.

    Returns
    -------
        numpy.ndarray
        AME emission in antenna-temperature units.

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
    """Evaluate a frequency-independent CMB component.

    Parameters
    ----------
    nu : array-like
        Frequency array.  It determines the output shape but does not change
        the intrinsic CMB amplitude.
    cmb : array-like
        CMB amplitude.
    uds_conv : array-like, default=1.
        Multiplicative unit-conversion factor.

    Returns
    -------
    nd-array
        Frequency-independent CMB emission multiplied by ``uds_conv``.

    """
    
    return cmb * uds_conv
     
    

def get_mbb(nu, a, beta, T, nu_ref=None, uds_conv=1., 
            *args, **kwargs):
    """Evaluate a modified-black-body (MBB) emission model.

    Parameters
    ----------
    nu : array-like
        Frequency in GHz.
    a : array-like
        Amplitude at ``nu_ref``.
    beta : array-like
        Dust emissivity index.
    T : array-like
        Dust temperature in kelvin.
    nu_ref : float
        Reference frequency in GHz.
    uds_conv : array-like, default=1.
        Multiplicative unit-conversion factor.

    Returns
    -------
    nd-array
        MBB emission proportional to ``a * (nu/nu_ref)**beta`` times the
        Planck-function ratio.  Invalid numerical evaluations return
        ``-numpy.inf``.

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
    """Infer emission measure from free-free antenna temperature.
    
    Parameters
    ----------
    a : array-like
        Free-free antenna temperature.
    nu : float
        Frequency in GHz.
    T_e : array-like
        Electron temperature in kelvin.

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
    """Evaluate the Draine free-free emission model.

    Parameters
    ----------
    nu : float or array-like
        Frequency in GHz.
    a : array-like
        Emission measure when ``EM`` is true; otherwise, free-free amplitude
        at ``nu_ref``.
    T_e : array-like
        Electron temperature in kelvin.
    EM : bool, default=True
        Interpret ``a`` as an emission measure when true.
    nu_ref : float, optional
        Reference frequency in GHz used when ``EM`` is false.
    uds_conv : array-like, default=1.
        Multiplicative unit-conversion factor.

    Returns
    -------
        numpy.ndarray
        Free-free emission in antenna-temperature units.

    """
    
    EM = a if EM else find_EM(a, nu_ref, T_e)
    T4 = T_e * 1E-4

    gff = np.log( np.exp(5.960 - np.sqrt(3) / np.pi * np.log(nu * T4 **(-1.5))) + np.exp(1))
    tau = 0.05468 * T_e **(-1.5) * nu **(-2) * EM * gff
    Fmap = 10 ** 6 * T_e * (1.0 - np.exp(-tau))
    return Fmap * uds_conv
    

