from corner import corner
import matplotlib.pyplot as plt

import numpy as np


def plot_chain(chain, theta, n_discard=None, parnames=None, start=0,
               save=False, extension='', title=""):
    """Plot MCMC walker traces and fitted parameter values.

    Parameters
    ----------
    chain : numpy.ndarray
        Walker chain with shape ``(n_walkers, n_steps, n_parameters)``.
    theta : array-like
        Parameter values shown as horizontal reference lines.
    n_discard : int, optional
        Burn-in step to mark on the plots.
    parnames : sequence of str, optional
        Labels for the parameter axes.
    start : int, default=0
        First chain step to display.
    save : bool, default=False
        Save the figure as ``walkers_path{extension}.png``.
    extension : str, default=''
        Filename suffix used when saving.
    title : str, default=''
        Figure title.

    Returns
    -------
    tuple
        Matplotlib figure and axes objects.
    """
    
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
    """Create a corner plot after burn-in and walker outlier rejection.

    Parameters
    ----------
    chain : numpy.ndarray
        Walker chain with shape ``(n_walkers, n_steps, n_parameters)``.
    n_discard : int
        Number of initial steps to omit.
    parameters : sequence of str, optional
        Parameter labels.
    save : bool, default=False
        Save the figure as ``corner_plot{extension}.png``.
    extension : str, default=''
        Filename suffix used when saving.
    truths : array-like, optional
        Reference values to show on the plot.
    fig : matplotlib.figure.Figure, optional
        Existing figure passed to ``corner.corner``.
    **kwargs
        Additional keyword arguments passed to ``corner.corner``.

    Returns
    -------
    matplotlib.figure.Figure
        The generated corner plot.
    """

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
 
