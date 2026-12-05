import numpy as np


def calculate_inv_noise_mat(sigma):
    """Build inverse diagonal noise covariance matrices.

    Parameters
    ----------
    sigma : numpy.ndarray
        Standard deviations with frequency along the first axis.

    Returns
    -------
    numpy.ndarray
        Inverse covariance matrices for the supplied samples.
    """
    def get_inv_mat(x):
        """Return the inverse diagonal covariance for one sample."""
        return np.linalg.inv(np.diag(x))
    
    invs_covmat = np.apply_along_axis(get_inv_mat, 0, sigma ** 2).T
    return invs_covmat

def calculate_mixing_matrix(freqs, comp_models, pars, comp_idx, fixed_pars):
    """Evaluate the unit-amplitude mixing matrix for model components.

    Parameters
    ----------
    freqs : numpy.ndarray
        Frequencies at which to evaluate the component functions.
    comp_models : dict
        Component names mapped to model callables.
    pars : numpy.ndarray
        Parameter array whose last axis indexes pixels or samples.
    comp_idx : dict
        Component names mapped to parameter indices.
    fixed_pars : dict
        Fixed keyword arguments passed to each component function.

    Returns
    -------
    numpy.ndarray
        Mixing matrix with axes ``(pixel, frequency, component)``.
    """
    mixing_mat = np.ones((pars.shape[-1], freqs.size, len(comp_models)))
    
    
    for i, (comp, model) in enumerate(comp_models.items()):
        mixing_mat[...,i]= model(freqs, np.ones(pars.shape[-1]), 
                                 *pars[comp_idx[comp]], **fixed_pars[comp]).T
        
    return mixing_mat



def calculate_weights(invs_noise_covmat, mixing_mat, sp='IQU', **kwargs):
    """Compute generalized least-squares component-separation weights.

    Parameters
    ----------
    invs_noise_covmat : numpy.ndarray
        Inverse noise covariance matrices.
    mixing_mat : numpy.ndarray
        Matrix with shape ``(pixel, frequency, component)``.
    sp : str, optional
        Stokes components for which to calculate weights.

    Returns
    -------
    numpy.ndarray
        Weights with shape ``(pixel, stokes, component, frequency)``.
    """
    
    Npix, Nfreqs, Ncomp = mixing_mat.shape
    
    # Calculate_weights
    W = np.zeros((Npix, len(sp), Ncomp, Nfreqs))
    
    if invs_noise_covmat.ndim == 3: 
        invs_noise_covmat = np.expand_dims(invs_noise_covmat, axis=1)

    for i in range(len(sp)):
        ATinvN = np.einsum('pfc,pfg->pcg', mixing_mat, invs_noise_covmat[:, i])
    
        ATinvNA = np.einsum('pcf,pfd->pcd', ATinvN, mixing_mat)
    
        W[:, i] = np.einsum('pcd,pdf->pcf', np.linalg.inv(ATinvNA), ATinvN)
    return W
