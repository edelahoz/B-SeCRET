#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: elenadelahoz
"""


from BSeCRET.fitter import Fitter
from BSeCRET.model import Model, Prior
from BSeCRET.IO import read_par_map, write_out_maps, read_maps

# GPU path (requires jax + blackjax)
try:
    from BSeCRET.fitter_jax import FitterGPU
    from BSeCRET.model_jax import ModelJAX, PriorJAX
    from BSeCRET.MCMC_jax import run_mcmc_pixels, make_prior_jax
    from BSeCRET.GLS_jax import (
        calculate_inv_noise_mat as calculate_inv_noise_mat_jax,
        calculate_mixing_matrix as calculate_mixing_matrix_jax,
        calculate_weights as calculate_weights_jax,
    )
    from BSeCRET.band_corrections_jax import (
        make_bandpass_model, make_bandpass_model_from_dict,
        normalize_weights_jax, TCMB_conv_jax, convert_units_jax,
    )
    from BSeCRET.plot import cornerplot_gpu
except ImportError:
    pass
