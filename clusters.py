#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr  8 13:17:45 2019

@author: Elena
"""

import numpy as np
import healpy as hp

def get_equivalent_pixels(pix, nside_in, nside_out, in_nest=False,
                          out_nest=False):
    """
    Function to evaluate the pixel indices of the pixels at nside_out 
    within the pixel pix at nside_in. The pixel indices returned can
    be at either ring or nest scheme. The default scheme for the pix
    index is ring.
    """
    def get_pixel_tree(ind_pix,nside):
        if nside == 1:
            return [ind_pix]
        if ind_pix == 0: 
            return np.zeros(int(np.log2(nside) + 1))
        
        remainder = ind_pix
        pixel_tree = []
        Npix = nside ** 2
        if remainder == 0: pixel_tree = np.zeros(np.log2(nside)+1)
        while Npix >= 1:
            pixel_tree.append(remainder // Npix)
            remainder = remainder % Npix
            Npix *= 0.25
        return pixel_tree
    
    def get_pixel_indices(pixel_tree,nside):
        lowerlimit = np.sum([el_tree * nside ** 2 / 4 ** k for k, el_tree in enumerate(pixel_tree)])
        upperlimit = (pixel_tree[0] + 1) * nside ** 2
        upperlimit += -np.sum([(3 - el_tree) * nside ** 2 / 4 ** (k + 1) for k, el_tree in enumerate(pixel_tree[1:])])        
        return np.arange(int(lowerlimit), int(upperlimit))
    
    if not np.log2(nside_in).is_integer() or not np.log2(nside_out).is_integer():
        if nside_in == 0 and pix == 0:
            return np.arange(12 * nside_out ** 2)
        else:
            raise ValueError('nside must be a power of 2')
    
    if not in_nest: pix = hp.ring2nest(nside_in,pix)
    
    pixel_tree = get_pixel_tree(pix, nside_in)
    ind_pixels = get_pixel_indices(pixel_tree, nside_out)
    
    return ind_pixels if out_nest else hp.nest2ring(nside_out, ind_pixels)

if __name__ == "__main__":
    example = True
    ex_clusters = False
    
    if example:
        ind_pix = 0
        nside_in = 1
        nside_out = 16
        
        cond = False
        
    
        pix = get_equivalent_pixels(ind_pix, nside_in, nside_out, in_nest=cond,
                                    out_nest=False)
        
        map_in = np.zeros(12 * nside_in ** 2)
        map_in[ind_pix] = 1 
        hp.mollview(map_in, nest=cond)
        
        map_out = np.zeros(12 * nside_out ** 2)
        map_out[pix] = 1
        hp.mollview(map_out, nest=False)  
        
    if ex_clusters:
        from fit_iterative import get_mask_pixels
        
        nside = 64
        nside_res = 8
        mask_pixels = get_mask_pixels(nside)
        clusters = []
        for idx in range(12 * nside_res ** 2):
            pix_cluster = np.intersect1d(get_equivalent_pixels(idx, nside_res, nside, in_nest=False, out_nest=False), mask_pixels)
            if pix_cluster.size > 0: clusters.append(pix_cluster)
        
        
