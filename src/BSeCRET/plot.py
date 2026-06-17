#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: elenadelahoz
"""


from corner import corner
import matplotlib.pyplot as plt

import numpy as np


def plot_chain(chain, theta, n_discard=None, parnames=None, start=0,
               save=False, extension='', title=""):
    
    n_walkers, n_runs, ndim = chain.shape


    try:
        plt.style.use('seaborn-v0_8-paper')
    except OSError:
        plt.style.use('default')
        
    if ndim >= 8:
        ncols = 2
        nrows = int(np.ceil(ndim / ncols))
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, 
                                 sharex=True, figsize=(16,10))
        
        for j in np.arange(ndim):
            for i in np.arange(n_walkers):
                axes[j//2, j % 2].plot(np.arange(start, n_runs), chain[i, start:, j],'k')
                if n_discard is not None: axes[j//2, j % 2].axvline(x=n_discard)
                axes[j//2, j % 2].axhline(y=theta[j], xmin=0, xmax=n_runs, color='r')
                if parnames is not None: axes[j//2, j % 2].set_ylabel(parnames[j])
        if j < nrows * ncols:
            for k in range(j+1, nrows * ncols):
                axes[k//2, k % 2].set_axis_off()
            

    else:
        fig, axes = plt.subplots(nrows=ndim,ncols=1,sharex=True,figsize=(12,6))
        
        for j in np.arange(ndim):
            for i in np.arange(n_walkers):
                try:
                    axes[j].plot(np.arange(start, n_runs), chain[i,start:,j],'k')
                    axes[j].axvline(x=n_discard)
                    axes[j].axhline(y=theta[j], xmin=0, xmax=n_runs, color='r')
                    if parnames is not None: axes[j].set_ylabel(parnames[j])
                except TypeError:
                    axes.plot(np.arange(start, n_runs), chain[i, start:,j],'k')
                    axes.axvline(x=n_discard)
                    axes.axhline(y=theta[j], xmin=0, xmax=n_runs, color='r')
                    
    if save: fig.savefig(f'walkers_path{extension}.png')

    fig.suptitle(title)
    return fig, axes
        
  
    

def cornerplot(chain, n_discard, parameters=None, save=False, extension='', truths=None,
               fig=None, **kwargs):

    ndim = chain.shape[-1]
    mean_walkers = np.mean(chain[:, n_discard:], axis=1)
    mu, sigma = np.mean(mean_walkers, axis=0), np.std(mean_walkers, axis=0)
    z = np.amax(np.abs((mean_walkers - mu ) / sigma), axis=1)
    idx_walkers = np.where(z < 5)[0]
    samples = chain[idx_walkers, n_discard:,:].reshape((-1, ndim))
    
    fig = corner(samples, labels=parameters, quantiles=[0.16, 0.5, 0.84],
                 show_titles=True, labels_kwargs={"fontsize": 14},
                 title_kwargs={"fontsize": 12}, title_fmt='.4f', truths=truths,
                 truths_kwargs={"linestyle": '--'},
                 truth_color='dimgray', plot_datapoints=False, fill_contours=True, 
                 levels=(0.68, 0.95), fig=fig, **kwargs)
                   
    if save: fig.savefig(f"corner_plot{extension}.png")
    return fig


def cornerplot_gpu(chains, pixel=0, parameters=None, save=False, extension='',
                   truths=None, fig=None, **kwargs):
    """
    Corner plot for a single pixel from a GPU (BlackJAX NUTS) chain.

    The GPU path produces chains of shape (n_pixels, n_samples, n_params),
    whereas the CPU emcee path produces (n_walkers, n_runs, n_params).
    This function selects one pixel and passes its samples directly to corner.

    Parameters
    ----------
    chains : array-like, shape (n_pixels, n_samples, n_params)
        Full MCMC chains returned by FitterGPU.fit_parameters(return_chains=True).
    pixel : int
        Index into the pixel axis to plot.
    parameters : list of str, optional
        Parameter names for axis labels.
    save : bool
        If True, save as f'corner_plot_gpu{extension}.png'.
    extension : str
    truths : array-like, optional
        True parameter values to overlay.
    fig : matplotlib.figure.Figure, optional
        Existing figure to plot into.
    **kwargs
        Forwarded to corner.corner().

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    samples = np.asarray(chains[pixel])   # (n_samples, n_params)

    fig = corner(samples, labels=parameters, quantiles=[0.16, 0.5, 0.84],
                 show_titles=True, labels_kwargs={"fontsize": 14},
                 title_kwargs={"fontsize": 12}, title_fmt='.4f', truths=truths,
                 truths_kwargs={"linestyle": '--'},
                 truth_color='dimgray', plot_datapoints=False, fill_contours=True,
                 levels=(0.68, 0.95), fig=fig, **kwargs)

    if save: fig.savefig(f"corner_plot_gpu{extension}.png")
    return fig
