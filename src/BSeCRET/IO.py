import os
import numpy as np
import healpy as hp


def read_par_map(path, parname, extension='', niter=None, read_std=False):
    """Read one fitted parameter map from a FITS file.

    Parameters
    ----------
    path : str or path-like
        Directory containing the map files.
    parname : str
        Parameter name used in the filename.
    extension : str, default=''
        Filename suffix inserted after ``parname``.
    niter : int, optional
        Iteration number appended as ``_niter<niter>``.
    read_std : bool, default=False
        Also read the corresponding ``std_`` map.

    Returns
    -------
    numpy.ndarray or tuple of numpy.ndarray
        The parameter map, or ``(map, standard_deviation_map)`` when
        ``read_std`` is true.

    """
    str_iter = f'_niter{niter}' if niter is not None else ''
    par_map = hp.read_map(os.path.join(path, f'{parname}{extension}{str_iter}.fits'))
    if read_std: std_map = hp.read_map(os.path.join(path, f'std_{parname}{extension}{str_iter}.fits'))    
    
    return (par_map, std_map) if read_std else  par_map


def read_maps(path, stds=True, parnames=None, extension=''):
    """Read a collection of fitted parameter maps from FITS files.

    Parameters
    ----------
    path : str or path-like
        Directory containing the map files.
    stds : bool, default=True
        Also read the corresponding standard-deviation maps.
    parnames : sequence of str
        Parameter names used in the filenames.
    extension : str, default=''
        Filename suffix inserted after each parameter name.

    Returns
    -------
    numpy.ndarray or tuple of numpy.ndarray
        Stacked parameter maps, optionally paired with stacked standard-
        deviation maps.

    """
    par_maps = []
    if stds: stds_maps = []
    for name in parnames:
        par_maps.append(hp.read_map(os.path.join(path, f'{name}{extension}.fits')))
        if stds: stds_maps.append(hp.read_map(os.path.join(path, f'std_{name}{extension}.fits')))    
    
    return (np.array(par_maps), np.array(stds_maps)) if stds else np.array(par_maps)



def write_out_maps(path, values, stds=None, parnames=None, extension='', 
                   indices=None, nside=None, clusters=None, niter=None,
                   mpi=False, rank=None, **kwargs):
    """Write fitted parameter maps and optional uncertainties to FITS files.

    Parameters
    ----------
    path : str or path-like
        Output directory, created when it does not exist.
    values : numpy.ndarray
        Parameter values, with parameters along the first axis.
    stds : numpy.ndarray, optional
        Parameter standard deviations with the same leading dimension.
    parnames : sequence of str
        Names used for the output files.
    extension : str, default=''
        Filename suffix inserted after each parameter name.
    indices : array-like, optional
        Pixel indices where the supplied values should be placed.
    nside : int, optional
        HEALPix resolution used when constructing full-sky maps.
    clusters : iterable, optional
        Pixel clusters whose fitted values should be placed in full-sky maps.
    niter : int, optional
        Iteration number appended as ``_niter<niter>``.
    mpi : bool, default=False
        Whether only rank zero should write files.
    rank : int, optional
        MPI rank used with ``mpi``.

    Returns
    -------
    None
        Files are written in ``path``; the function has no return value.

    """
    if not os.path.exists(path): os.makedirs(path)
    
    if (not mpi) or (mpi and rank==0):
        if clusters is not None:
            maps = np.zeros((values.shape[0], 12 * nside ** 2))
            if stds is not None: std_maps = np.zeros((stds.shape[0], 12 * nside ** 2))
            iter_mcmc = None
            for cluster_idx in clusters:
                if iter_mcmc is not None:
                    iter_mcmc = np.arange(len(cluster_idx)) + iter_mcmc[-1] + 1
                else:
                    iter_mcmc  = np.arange(len(cluster_idx))
                maps[:, cluster_idx] = values[:, iter_mcmc]
                if stds is not None: std_maps[:, cluster_idx] = stds[:, iter_mcmc]
                
        elif (indices is not None) and indices.size <= 12 * nside ** 2:
            maps = np.zeros((values.shape[0], 12 * nside ** 2))
            maps[:, indices] = values
            if stds is not None:
                std_maps = np.zeros((stds.shape[0], 12 * nside ** 2))
                std_maps[:, indices] = stds 
        else:
            maps = values
            if stds is not None: std_maps = stds
    
        str_iter = f'_niter{niter}' if niter is not None else ''
        for i, p in enumerate(parnames):
            hp.write_map(os.path.join(path, f'{p}{extension}{str_iter}.fits'), maps[i], 
                         dtype='float64', overwrite=True)
            if stds is not None: hp.write_map(os.path.join(path, f'std_{p}{extension}{str_iter}.fits'), 
                                              std_maps[i], dtype='float64', overwrite=True)
    
    
    
    
    
