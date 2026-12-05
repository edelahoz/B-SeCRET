import numpy as np
import healpy as hp

def get_equivalent_pixels(pix, nside_in, nside_out, in_nest=False,
                          out_nest=False):
    """
    Return pixels at one HEALPix resolution contained by another pixel.

    Parameters
    ----------
    pix : int
        Input pixel index.
    nside_in, nside_out : int
        Input and output HEALPix resolutions. They must be powers of two.
    in_nest, out_nest : bool, optional
        Whether the input and output indices use nested ordering.

    Returns
    -------
    numpy.ndarray
        Output pixel indices at ``nside_out``.
    """
    def get_pixel_tree(ind_pix,nside):
        """Represent a nested pixel index as its hierarchical tree."""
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
        """Expand a pixel tree into the corresponding output indices."""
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
        

        
