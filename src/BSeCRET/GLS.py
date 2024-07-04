#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generalized Least Squares Weight Matrix

@author: elenadelahoz
"""

import numpy as np


def calculate_inv_noise_mat(sigma):
    def get_inv_mat(x):
        return np.linalg.inv(np.diag(x))
    
    invs_covmat = np.apply_along_axis(get_inv_mat, 0, sigma ** 2).T
    return invs_covmat

def calculate_mixing_matrix(freqs, comp_models, pars, comp_idx, fixed_pars):
    mixing_mat = np.ones((pars.shape[-1], freqs.size, len(comp_models)))
    
    
    for i, (comp, model) in enumerate(comp_models.items()):
        mixing_mat[...,i]= model(freqs, np.ones(pars.shape[-1]), 
                                 *pars[comp_idx[comp]], **fixed_pars[comp]).T
        
    return mixing_mat



def calculate_weights(invs_noise_covmat, mixing_mat, sp='IQU', **kwargs):
    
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
