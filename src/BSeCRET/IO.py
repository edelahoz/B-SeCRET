#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: elenadelahoz
"""

import os
import numpy as np
import healpy as hp


import warnings
warnings.filterwarnings('ignore', '.*dtype of read_map().*', )


def read_par_map(path, parname, extension='', niter=None, read_std=False):
    """
    Function that stores in a file parname_extension.fits the results 
    from the MCMC fit.

    Parameters
    ----------
    path : TYPE
        DESCRIPTION.
    nside : TYPE
        DESCRIPTION.
    values : TYPE
        DESCRIPTION.
    stds : TYPE, optional
        DESCRIPTION. The default is None.
    parnames : TYPE, optional
        DESCRIPTION. The default is None.
    extension : TYPE, optional
        DESCRIPTION. The default is ''.

    Returns
    -------
    None.

    """
    str_iter = f'_niter{niter}' if niter is not None else ''
    par_map = hp.read_map(os.path.join(path, f'{parname}{extension}{str_iter}.fits'))
    if read_std: std_map = hp.read_map(os.path.join(path, f'std_{parname}{extension}{str_iter}.fits'))    
    
    return (par_map, std_map) if read_std else  par_map


def read_maps(path, stds=True, parnames=None, extension=''):
    """
    Function that stores in a file parname_extension.fits the results 
    from the MCMC fit.

    Parameters
    ----------
    path : TYPE
        DESCRIPTION.
    nside : TYPE
        DESCRIPTION.
    values : TYPE
        DESCRIPTION.
    stds : TYPE, optional
        DESCRIPTION. The default is None.
    parnames : TYPE, optional
        DESCRIPTION. The default is None.
    extension : TYPE, optional
        DESCRIPTION. The default is ''.

    Returns
    -------
    None.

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
    """
    Function that stores in a file parname_extension.fits the results 
    from the MCMC fit.

    Parameters
    ----------
    path : TYPE
        DESCRIPTION.
    nside : TYPE
        DESCRIPTION.
    values : TYPE
        DESCRIPTION.
    stds : TYPE, optional
        DESCRIPTION. The default is None.
    parnames : TYPE, optional
        DESCRIPTION. The default is None.
    extension : TYPE, optional
        DESCRIPTION. The default is ''.

    Returns
    -------
    None.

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
    
    
    
    
    
