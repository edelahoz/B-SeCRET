import time
import emcee
import numpy as np
import multiprocessing as mp

# =============================================================================
# Likelihoods, priors and posterior functions
# =============================================================================


def log_likelihood(theta, iter_fixed_theta, x, y, err, model=None, 
                   fit_clusters=False, **kwargs):
    """Evaluate the Gaussian log-likelihood of model predictions.

    Parameters
    ----------
    theta : array-like
        Fitted model parameters.
    iter_fixed_theta : array-like or None
        Parameters held fixed during this likelihood evaluation.
    x, y : array-like
        Independent-variable frequencies and observed signal.
    err : array-like
        Standard deviations for diagonal errors, or covariance matrices.
    model : callable
        Model callable evaluated as ``model(x, theta, cond_theta=...)``.
    fit_clusters : bool, default=False
        Enable the cluster-shaped likelihood path.
    **kwargs
        Additional arguments passed to ``model``.

    Returns
    -------
    float
        Log-likelihood value.
    """
    emission = model(x, theta, cond_theta=iter_fixed_theta, **kwargs)

    # To expand emission within a clusters
    if fit_clusters:
        if isinstance(err, list):
            try:
                if len(y.shape) == 2:
                    mask = ~np.all(np.isnan(emission), axis=0)
                    out = -0.5 * (np.einsum("ij,ijk,ik->", (y-emission).T[mask], np.array(err)[mask], (y-emission).T[mask]) + sum(mask) * np.log(2 * np.pi) + sum(np.log(1 / np.linalg.det(np.array(err)[mask]))))
                elif len(y.shape) == 3:
                    raise NotImplementedError("Need to be debugged")
                    mask = ~np.all(np.isnan(emission), axis=(0,1))
                    out = -0.5 * (np.einsum("ijk,ijkl,ijl->", np.moveaxis(y-emission, -1, 0)[mask], np.array(err)[mask], np.moveaxis(y-emission, -1, 0)[mask]) + sum(mask) * np.log(2 * np.pi) + sum(np.log(1 / np.linalg.det(np.array(err)[mask]))))
            except ValueError as exc:
                raise ValueError(
                    "Could not evaluate the clustered likelihood with the "
                    "provided covariance matrices."
                ) from exc
        else:
            if err.shape == y.shape:
                if (y.shape[-1] == 1) and (y.ndim - emission.ndim  == 1):
                    if y.shape[:-1] == emission.shape:
                        emission = emission[..., np.newaxis]
                    else:
                        raise ValueError(f"operands could not be broadcast together with shapes {y.shape} {emission.shape}")
                mask = ~np.all(np.isnan(emission), axis=tuple(range(y.ndim-1)))
                out = -0.5 * (np.sum(((y - emission)[...,mask] / err[...,mask]) ** 2) + y[...,mask].size * np.log(2 * np.pi) + 2 * np.sum(np.log(err[...,mask])))
            else:
                raise NotImplementedError("Likelihood in the case of clusters with different err and signal shapes case not implemented")
            
    else: 
        if err.shape == y.shape:
            out = -0.5 * (np.sum(((y - emission) / err) ** 2) + y.size * np.log(2 * np.pi) + 2 * np.sum(np.log(err)))
        else: 
            if y.ndim == 1:
                out = -0.5*(((y - emission)[np.newaxis] @ err @ (y - emission)[...,np.newaxis])[0,0] + x.size * np.log(2 * np.pi) + np.log(1 / np.linalg.det(err)))
            else:
                out = 0
                for s, m, icm in zip(y, emission, err):
                    out += -0.5*(((s - m)[np.newaxis] @ icm @ (s - m)[...,np.newaxis])[0,0] + x.size*np.log(2*np.pi) + np.log(1 / np.linalg.det(icm)))
        
        
    if np.isnan(out): 
        print('Likelihood is Nan')
    return out


def log_posterior(theta, iter_fixed_theta,# fit_par,
                  x, y, err,
                  fit_clusters=False, prior=None, model=None, **kwargs):
    """Evaluate the log posterior as prior plus Gaussian log-likelihood.

    A non-finite prior contribution immediately returns ``-numpy.inf``.

    Parameters
    ----------
    theta, iter_fixed_theta, x, y, err : array-like
        Inputs forwarded to the prior and likelihood functions.
    fit_clusters : bool, default=False
        Enable the cluster-shaped likelihood path.
    prior, model : callable
        Prior and emission-model callables.
    **kwargs
        Additional arguments forwarded to the likelihood and model.

    Returns
    -------
    float
        Log-posterior value.
    """ 

    # Prior
    prior_contribution = prior(theta, cond_theta=iter_fixed_theta)
    if not np.isfinite(prior_contribution):
        return -np.inf
    
    # Likelihood
    likelihood_contribution = log_likelihood(theta, iter_fixed_theta, x, y, err, 
                                             model=model,
                                             fit_clusters=fit_clusters, **kwargs)
    
    return prior_contribution + likelihood_contribution




def run_mcmc(idx, theta_fit, iter_fixed_theta,# fit_par, 
             x, y, err, n_discard=0, label=False, n_runs=None,
             time_mcmc=False, show_progress=False, n_walkers=None,
             emcee_par=False, n_cores=None, return_chains=False, **kwargs):
    
    """Sample a model posterior with an ``emcee`` ensemble sampler.

    The function initializes walkers around ``theta_fit``, runs burn-in and
    production steps, removes walkers whose means are more than five standard
    deviations from the ensemble mean, and summarizes the remaining samples.

    Parameters
    ----------
    idx : int or array-like
        Identifier of the signal or pixel being fitted.
    theta_fit : array-like
        Initial parameter vector.
    iter_fixed_theta : array-like or None
        Parameters held fixed during sampling.
    x, y : array-like
        Frequencies and observed signal.
    err : array-like
        Signal uncertainties or covariance matrices.
    n_discard : int, default=0
        Number of initial chain steps to discard.
    label : bool, default=False
        Include ``idx`` in the return value.
    n_runs : int
        Number of MCMC steps.
    time_mcmc : bool, default=False
        Print elapsed sampling time.
    show_progress : bool, default=False
        Show emcee's progress bar.
    n_walkers : int
        Number of ensemble walkers.
    emcee_par : bool, default=False
        Use a multiprocessing pool for sampling.
    n_cores : int, optional
        Number of worker processes in multiprocessing mode.
    return_chains : bool, default=False
        Include the sampler chain in the return value.
    **kwargs
        Arguments forwarded to :func:`log_posterior`.

    Returns
    -------
    tuple
        Median parameters and standard deviations, optionally preceded by
        ``idx`` and followed by the sampler chain.
    """

    # Random initial walkers' position
    ndim = len(theta_fit)
    pos = [theta_fit + 1e-1 * np.random.randn(ndim) for i in range(n_walkers)]

                                                                                                                                    
    try:
        # Run MCMC
        if emcee_par:

            with mp.Pool(processes=n_cores if n_cores is not None else mp.cpu_count()) as pool:
                sampler = emcee.EnsembleSampler(n_walkers, ndim, log_posterior, pool=pool,
                                                args=(iter_fixed_theta,# fit_par, 
                                                      x, y, err), 
                                                kwargs={**kwargs, **{'idx': idx}})
                try:
                    if time_mcmc: start = time.perf_counter()
                    sampler.run_mcmc(pos, n_runs, progress=show_progress)
                    if time_mcmc:
                        end = time.perf_counter()
                        multi_time = end - start
                        print("Multiprocessing took {0:.3f} seconds".format(multi_time))

                    # Remove outliers
                    mean_walkers = np.mean(sampler.chain[:, n_discard:], axis=1)
                    mu, sigma = np.mean(mean_walkers, axis=0), np.std(mean_walkers, axis=0)
                    z = np.amax(np.abs((mean_walkers - mu ) / sigma), axis=1)
                    idx_walkers = np.where(z < 5)[0]
                    samples = sampler.chain[idx_walkers, n_discard:,:].reshape((-1, ndim))
                except ValueError as err:
                    raise err(f'Value error while computing log posterior (idx = {idx}).')


        else:

            sampler = emcee.EnsembleSampler(n_walkers, ndim, log_posterior,
                                            args=(iter_fixed_theta,# fit_par, 
                                                  x, y, err),
                                            kwargs={**kwargs, **{'idx': idx}})


            try:
                if time_mcmc: t0 = time.perf_counter()

                sampler.run_mcmc(pos, n_runs, progress=show_progress)

                if time_mcmc:
                    t1 = time.perf_counter()
                    time_run = (t1-t0)
                    print("Time taken to run MC was {0:.3f} seconds".format(time_run))

                # Remove outliers
                mean_walkers = np.mean(sampler.chain[:, n_discard:], axis=1)
                mu, sigma = np.mean(mean_walkers, axis=0), np.std(mean_walkers, axis=0)
                z = np.amax(np.abs((mean_walkers - mu ) / sigma), axis=1)
                idx_walkers = np.where(z < 5)[0]
                samples = sampler.chain[idx_walkers, n_discard:,:].reshape((-1, ndim))
            except ValueError as err:
                print(f'Value error while computing log posterior (idx = {idx}). Continue with nan')   
                print(err)
                                                      
                samples = np.empty((n_walkers*(n_runs-n_discard), ndim,))                                                               
                samples[:] = np.nan 
    except Exception as err:
        print(f"Error raise at idx = {idx}")
        raise err


    
    
    # Return median and standard deviation as parameters uncertainty 
    if not isinstance(idx,(list, tuple, np.ndarray)):
        par = np.median(samples, axis=0)
        std_par = np.std(samples, axis=0)
    else:
        par = np.median(samples, axis=0)[..., np.newaxis]
        std_par = np.std(samples, axis=0)[..., np.newaxis]

    if return_chains:
        return (idx, par, std_par, sampler.chain) if label else (par, std_par, sampler.chain)
    else:
        return (idx, par, std_par) if label else (par, std_par)


