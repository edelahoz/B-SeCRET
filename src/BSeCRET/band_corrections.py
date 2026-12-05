import re
from functools import wraps

import numpy as np
from astropy import units as u


# Use one CMB temperature consistently for all thermodynamic conversions.
T_CMB = 2.72548 * u.K

_PREFIXES = {
    "": 1.0,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "M": 1e6,
    "G": 1e9,
}
_UNIT_PATTERN = re.compile(r"^(?P<prefix>[numkMG]?)(?P<kind>K_CMB|K_RJ|Jysr)$")


def _frequency_quantity(nu):
    """Return frequencies as an Astropy quantity in GHz."""
    if isinstance(nu, u.Quantity):
        return nu.to(u.GHz, equivalencies=u.spectral())
    return np.asarray(nu) * u.GHz


def _parse_unit(unit):
    """Parse the legacy B-SeCRET unit strings used by ``convert_units``."""
    if not isinstance(unit, str):
        raise TypeError("unit must be a string such as 'uK_CMB' or 'MJysr'")

    match = _UNIT_PATTERN.fullmatch(unit)
    if match is None:
        raise ValueError(
            f"Unsupported unit {unit!r}; use a prefixed K_CMB, K_RJ, or Jysr "
            f"unit (for example 'uK_CMB' or 'MJysr')."
        )

    return match.group("kind"), _PREFIXES[match.group("prefix")]


def _to_jysr(value, kind, scale, nu):
    """Convert a value from a parsed unit to Jy/sr."""
    if kind == "Jysr":
        return np.asarray(value) * scale

    frequency = _frequency_quantity(nu)
    quantity = np.asarray(value) * scale * u.K
    if kind == "K_CMB":
        equivalency = u.thermodynamic_temperature(frequency, T_CMB)
    else:
        equivalency = u.brightness_temperature(frequency)
    return quantity.to_value(u.Jy / u.sr, equivalencies=equivalency)


def _from_jysr(value, kind, scale, nu):
    """Convert a Jy/sr value to a parsed target unit."""
    if kind == "Jysr":
        return np.asarray(value) / scale

    frequency = _frequency_quantity(nu)
    quantity = np.asarray(value) * u.Jy / u.sr
    if kind == "K_CMB":
        equivalency = u.thermodynamic_temperature(frequency, T_CMB)
    else:
        equivalency = u.brightness_temperature(frequency)
    return quantity.to_value(u.K, equivalencies=equivalency) / scale


def _trapezoid(y, x):
    """Integrate along the frequency axis with NumPy's modern API."""
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is None:
        trapezoid = np.trapz
    return trapezoid(y, x=x, axis=0)


def _bandpass_average(values, weights, frequencies):
    """Average frequency-dependent values over a bandpass."""
    if frequencies.size == 1:
        return np.asarray(values)[0]
    return _trapezoid(values * weights, frequencies) / _trapezoid(
        weights, frequencies
    )


def broadcast_unit_conv(f):
    """Decorate a model so frequency and conversion arrays broadcast safely.

    The wrapper also normalizes the two-parameter Stokes representation used
    by the component models before calling ``f``.
    """
    @wraps(f)
    def wrapper(nu, *pos_args, uds_conv=None, sp="I", **kwargs):
        """Broadcast inputs and call the decorated model."""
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
    """Decorate a model with numerical integration over instrument bands.

    Parameters
    ----------
    d_bandpass : dict
        Mapping from band identifiers to dictionaries containing ``freqs``
        and ``weights`` arrays.
    """
    def bandpass_correction(f):
        """Return a band-integrating version of ``f``."""
        @wraps(f)
        def wrapper(bands, *pos_args, **kwargs):
            """Evaluate ``f`` across each band and integrate its signal."""
            integrated_signal = np.zeros((bands.size,) + pos_args[0].shape)
            
            for idx, band in enumerate(bands):
                band_freqs = d_bandpass[band]["freqs"]
                band_weights = d_bandpass[band]["weights"]
                
                signal = f(band_freqs, *pos_args, **kwargs)
                integrated_signal[idx] = _trapezoid(
                    band_weights * signal, band_freqs
                )

            return integrated_signal
    
        return wrapper
    return bandpass_correction


def include_bandpass_unit_correction(d_bandpass):
    """Decorate a mixing-matrix model with bandpass unit conversion.

    The thermodynamic-to-Rayleigh--Jeans normalization is calculated through
    :func:`convert_units` and Astropy's unit equivalencies for each bandpass.

    Parameters
    ----------
    d_bandpass : dict
        Mapping from band identifiers to frequency and weight arrays.
    """
    def bandpass_correction(f):
        """Return a band-integrating and unit-converting wrapper."""
        @wraps(f)
        def wrapper(bands, *pos_args, sp="I", **kwargs):
            """Evaluate a mixing matrix and convert each bandpass result."""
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
                
                # Broadcast
                band_freqs_broad = band_freqs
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
                        
                bandpass_factor = _bandpass_average(
                    convert_units("K_CMB", "K_RJ", band_freqs),
                    band_weights,
                    band_freqs,
                )
                integrated_signal[idx] = _trapezoid(
                    band_weights[..., np.newaxis] * mixmat, band_freqs
                ) / bandpass_factor
     
            return integrated_signal 
    
        return wrapper
    return bandpass_correction



# =============================================================================
# Bandpass correction
# =============================================================================

def trapz(x, y):
    """Integrate sampled values along the first axis.

    ``trapz`` is retained as a compatibility wrapper for the existing
    bandpass decorators; internally it uses NumPy's ``trapezoid`` when
    available and falls back to ``trapz`` for older NumPy versions.
    """
    return _trapezoid(y, x)

# =============================================================================
# Unit conversion
# =============================================================================

def convert_units(unit1, unit2, nu):
    """Return the conversion factor between legacy B-SeCRET unit strings.

    Parameters
    ----------
    unit1, unit2 : str
        Units such as ``"uK_CMB"``, ``"uK_RJ"``, or ``"MJysr"``.
    nu : float, array-like, or astropy.units.Quantity
        Frequency in GHz.  Quantities with another spectral unit are
        converted to GHz by Astropy.

    Returns
    -------
    numpy.ndarray
        Multiplicative conversion factor from ``unit1`` to ``unit2``.

    Notes
    -----
    The string interface is retained for compatibility with the existing
    notebooks, but the calculations use Astropy unit equivalencies rather
    than manually parsed metric prefixes and physical constants.
    """
    source_kind, source_scale = _parse_unit(unit1)
    target_kind, target_scale = _parse_unit(unit2)
    jysr = _to_jysr(1.0, source_kind, source_scale, nu)
    return np.asarray(_from_jysr(jysr, target_kind, target_scale, nu))
