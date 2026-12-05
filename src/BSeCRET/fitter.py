import sys
import numpy as np
from tqdm.contrib import tzip

from .MCMC import run_mcmc



class Fitter:
    """Class to prepare data before MCMC fitting.

    Parameters
    ----------
    signal : numpy.ndarray
        Observed signal, with frequency along the first axis and pixels or
        samples along the last axis.
    model_func : callable
        Emission model used by the likelihood.
    freqs : array-like
        Frequencies corresponding to the signal.
    initial_parameters : numpy.ndarray
            Initial parameter values, typically one parameter vector per pixel.
    sigma : array-like, optional
        Diagonal noise standard deviations.  Use either ``sigma`` or
        ``cov_mat``.
    cov_mat : array-like, optional
        Noise covariance matrices.  Use either ``cov_mat`` or ``sigma``.
    prior_func : callable, optional
        Log-prior callable used by the MCMC sampler.
    indices : array-like, optional
        Pixel indices to fit.  Defaults to all pixels implied by ``nside``.
    nside : int, optional
        HEALPix resolution used to construct default indices.
    sp : str, default="I"
        Stokes components represented by the signal.
    **kwargs
        Additional options retained and passed to the fitting routines.

    Attributes
    ----------
    signal, freqs, sigma, cov_mat : object
        Observations, frequencies, and their noise description.
    model_func, prior_func : callable
        Model and prior used for each MCMC fit.
    initial_parameters, indices : numpy.ndarray
        Starting parameters and selected pixel indices.
    nside, sp, kwargs : object
        HEALPix resolution, Stokes specification, and additional options.
    """
    
    def __init__(self, signal, model_func, freqs, 
                 initial_parameters, sigma=None, 
                 cov_mat=None,  prior_func=None, 
                 indices=None, nside=None, sp="I", **kwargs):
        """Store data, model, prior, and sampling configuration.

        Supply either ``sigma`` or ``cov_mat`` as the noise description.
        ``indices`` defaults to every pixel implied by ``nside``.
        """

        self.signal = signal
        self.freqs = freqs
        self.model_func = model_func
        self.initial_parameters = initial_parameters
        self.sigma = sigma
        self.cov_mat = cov_mat
        self.prior_func = prior_func
        self.indices = indices if indices is not None else np.arange(12 * nside ** 2)
        self.nside = nside
        self.kwargs = kwargs
        self.sp = sp



    def fit_parameters(self, n_runs=None, n_discard=0, iter_fixed_theta=None,
                       n_walkers=None, n_cores=None,  mpi=False, rank=None, 
                       clusters=None, size=None, comm=None, 
                       time_mcmc=False, show_progress=False, show_global_progress=False, 
                       emcee_par=False, return_chains=False, **kwargs):
        """Fit model parameters independently for pixels or pixel clusters.

        Parameters
        ----------
        n_runs : int
            Number of MCMC steps for each signal.
        n_discard : int, default=0
            Number of initial MCMC steps to discard.
        iter_fixed_theta : array-like, optional
            Parameters fixed during each fit.
        n_walkers : int
            Number of even-valued ``emcee`` walkers.
        n_cores : int, optional
            Number of processes used when parallelizing over signals.
        mpi : bool, default=False
            Distribute inputs and gather results with MPI.
        rank, size : int, optional
            MPI rank and communicator size.
        clusters : sequence of array-like, optional
            Pixel groups to fit as cluster signals.
        comm : MPI communicator, optional
            Communicator used when ``mpi`` is true.
        time_mcmc : bool, default=False
            Print sampling time for each fit.
        show_progress : bool, default=False
            Show the progress bar for each MCMC run.
        show_global_progress : bool, default=False
            Show the outer fitting progress bar.
        emcee_par : bool, default=False
            Use a multiprocessing pool inside each MCMC run.
        return_chains : bool, default=False
            Return the MCMC chain for every fitted signal.
        **kwargs
            Additional options forwarded to :func:`BSeCRET.MCMC.run_mcmc`.

        Returns
        -------
        tuple
            ``(values, standard_deviations)`` or, when ``return_chains`` is
            true, ``(values, standard_deviations, chains)``.  In MPI mode,
            non-root ranks return ``None`` for gathered outputs.
        """

        assert n_runs is not None, "n_runs must be specified"
        assert n_walkers is not None, "n_walkers must be specified"
        assert n_walkers % 2 == 0, "n_walkers needs to be even integer" 
        
        #if fit_par is None: fit_par = np.ones(self.initial_parameters.size, dtype=bool)
        
        theta_fit = self.initial_parameters#[fit_par]
        # theta_fixed = np.array([])
        
        fit_clusters = clusters is not None 
        

        # Redistribute inputs for MCMC
        if mpi: 
            out = self._distribute_inputs_mpi(theta_fit, rank, size, 
                                              clusters=clusters, 
                                              iter_fixed_theta=iter_fixed_theta, 
                                              **kwargs, **self.kwargs)            
            
        else:
            out = self._distribute_inputs(theta_fit, clusters=clusters, 
                                          iter_fixed_theta=iter_fixed_theta, 
                                          **kwargs, **self.kwargs)
            

        iter_mcmc, signal, uncertainty, values, stds, theta_fit, iter_fixed_theta = out
        
        
        # Run MCMC  
        if return_chains: chains = []
        # multiprocessing
        if n_cores is not None and not emcee_par:
            import multiprocessing as mp
            from functools import partial
            
            with mp.Pool(processes=n_cores) as pool:
                results = pool.starmap(partial(run_mcmc, model=self.model_func,
                                               prior=self.prior_func, 
                                               n_runs=n_runs, 
                                               n_discard=n_discard, 
                                               n_walkers=n_walkers, 
                                               time_mcmc=time_mcmc, 
                                               label=True,
                                               show_progress=show_progress,
                                               fit_clusters=fit_clusters, **kwargs,
                                               return_chains=return_chains,
                                               **self.kwargs), 
                                               zip(iter_mcmc, theta_fit, 
                                                   iter_fixed_theta, 
                                                   #len(iter_mcmc) * [fit_par],
                                                   np.repeat(self.freqs[np.newaxis], len(iter_mcmc), axis=0), 
                                                   signal , uncertainty))
                
    
    
            results.sort()
            idx,val,std = zip(*results)
            if clusters is not None:
                for i, v, s in zip(idx, val, std):
                    values[:,i], stds[:,i] = v, s
                
            else:
                values[:,idx] = np.stack(val).T
                stds[:,idx] = np.stack(std).T
            
    
        # mpi and serial
        else:
            hide_bar = (not show_global_progress) or (mpi and rank != 0)
            for sig, par_fit, par_fixed, err, i in tzip(
                signal, theta_fit, iter_fixed_theta, uncertainty, iter_mcmc,
                disable=hide_bar, 
                file=sys.stdout  ): 
            #for sig, par_fit, err, i in zip(signal, theta_fit, uncertainty, iter_mcmc): 
                out = run_mcmc(i, par_fit, par_fixed, #fit_par,
                                                  self.freqs, sig, err, 
                                                  model=self.model_func, 
                                                  prior=self.prior_func,
                                                  n_runs=n_runs, 
                                                  n_discard=n_discard, 
                                                  n_walkers=n_walkers,
                                                  time_mcmc=time_mcmc, 
                                                  show_progress=show_progress,
                                                  fit_clusters=fit_clusters,  
                                                  emcee_par=emcee_par,
                                                  return_chains=return_chains,
                                                  n_cores=n_cores, **kwargs, 
                                                  **self.kwargs)
                
                
                if return_chains:
                    values[:,i], stds[:,i], chain = out
                    chains.append(chain)
                else:
                    values[:,i], stds[:,i] = out
                    
                    
                
        
        if fit_clusters and not mpi:
            values = values[:, np.concatenate(clusters)]
            stds = stds[:, np.concatenate(clusters)]
            
            
            
        if mpi:
            comm.Barrier()
            # gather takes elements from each process and gathers them 
            # to the root process. The elements are ordered by the rank 
            # of the process from which they were received
            values = comm.gather(values, root=0)
            stds = comm.gather(stds, root=0)
            if return_chains:
                chains = comm.gather(chains, root=0)

            if clusters is not None:
                try:
                    clusters = np.concatenate(clusters)
                except ValueError:
                    clusters = np.array([], dtype=np.int)
                clusters = comm.gather(clusters, root=0)
            
            
            # Return values
            if rank == 0:
                values = np.squeeze(np.hstack(values))
                stds = np.squeeze(np.hstack(stds))
                if return_chains: 
                    aggregated_chains = []
                    for el in chains:
                        aggregated_chains.extend(el)
                        
                    chains = aggregated_chains


            else:
                values, stds = None, None
                if return_chains: chains = None
            
        # Return results
        if return_chains:
            
            return values, stds, chains
        else:
            return values, stds
    
    

    def calculate_chi2(self, theta, cond_theta=None, 
                       cluster_idx=None, **kwargs):
        """Calculate chi-squared values for supplied parameters.

        Returns one value per selected pixel or cluster and supports diagonal
        uncertainties as well as covariance matrices.
        """
        out = self._distribute_inputs(theta, iter_fixed_theta=cond_theta)
        
        
        _, signal, uncertainty, _, _, theta_fit, iter_fixed_theta = out
        del out
        
        if cluster_idx is not None:
            signal = signal[cluster_idx]
            uncertainty = uncertainty[cluster_idx]
            iter_fixed_theta = iter_fixed_theta[cluster_idx]

        emission = self.model_func(self.freqs, theta_fit.T, 
                                   cond_theta=iter_fixed_theta.T,
                                   fit_clusters=False)
        emission = np.moveaxis(emission, -1, 0)
        
        
        
        if uncertainty.shape == signal.shape:
            chi2 = np.sum(((signal - emission) / uncertainty) ** 2, axis=tuple([i for i in range(signal.ndim)][1:])) 
        else: 
            if signal.ndim == 1:
                chi2 = ((signal - emission)[np.newaxis] @ uncertainty @ (signal - emission)[...,np.newaxis])[0,0] 
            else:
                
                chi2 = np.einsum("ij,ijk,ik->i", (signal - emission), uncertainty, (signal - emission))

        return chi2
        
    

    def _distribute_inputs_mpi(self, theta_fit, rank, size, clusters=None, 
                               iter_fixed_theta=None, **kwargs):
        """Partition fitting inputs for one MPI rank."""
        if clusters is not None:
            # Prepare clusters 
            N_clus = len(clusters)
            
            
            if N_clus < size: 
                clusters = [clusters[rank]] if rank < N_clus else []
            else:

                # determine the size of each sub-task
                quotient, remainder = divmod(len(clusters), size) # returns the quotient and the remainder
                counts = [quotient + 1 if p < remainder else quotient for p in range(size)]
            
                # determine the starting and ending indices of each sub-task
                start = sum(counts[:rank]) 
                end = sum(counts[:rank+1]) 
            
                # converts list of arrays 
                clusters = clusters[start:end] 
                
               
            
            iter_mcmc = [] 
            for cluster_idx in clusters:
                if iter_mcmc:
                    iter_mcmc.append(np.arange(len(cluster_idx)) +  iter_mcmc[-1][-1] + 1) 
                else:
                    iter_mcmc.append(np.arange(len(cluster_idx))) 
             
            if iter_mcmc:
                num_idx = np.concatenate(iter_mcmc).size  
            else:
                num_idx = 0
                
            
            values = np.zeros((theta_fit.shape[0], num_idx)) # Npar x Nclus
            stds = np.zeros((theta_fit.shape[0], num_idx)) # Npar x Nclus
            
            # continue only with each rank's clusters
            
            if num_idx > 0:
                if self.sigma is not None: 
                    if len(self.signal.shape) == len(self.sigma.shape):
                        uncertainty = [self.sigma[..., cluster_idx] for cluster_idx in clusters]
                        
                    elif (len(self.signal.shape) > len(self.sigma.shape)):
                        uncertainty = [np.repeat(self.sigma[..., np.newaxis], len(cluster_idx), axis=-1) for cluster_idx in clusters]
                        
                elif self.cov_mat is not None:
                    invs_cm = np.linalg.inv(self.cov_mat)
                    uncertainty = [[invs_cm[idx] for idx in clusters_idx] for clusters_idx in clusters]

                signal = [self.signal[..., cluster_idx] for cluster_idx in clusters]
                theta_fit = [np.median(theta_fit[...,cluster_idx], axis=-1) for cluster_idx in clusters]
                if iter_fixed_theta is not None: 
                    iter_fixed_theta = [iter_fixed_theta[...,cluster_idx] for cluster_idx in clusters]
                else:
                    iter_fixed_theta = [None for _ in clusters]
            else:
                # --- Define empty arrays/lists for ranks with NO clusters ---
                uncertainty = []
                signal = []
                theta_fit = []
                iter_fixed_theta = []

            
        else:
            # Split pixels among processors
            quotient, remainder = divmod(self.indices.size, size) 
            counts = [quotient + 1 if p < remainder else quotient for p in range(size)]
    
            # determine the starting and ending indices of rank
            start = sum(counts[:rank])
            end = sum(counts[:rank+1]) 
            
            # continue only with each rank's pixels
            
            if self.signal.shape[-1] != self.indices.size:
                rank_indices = self.indices[start:end]
            else:
                rank_indices = np.arange(start, end)
                
            signal = np.moveaxis(self.signal[..., rank_indices], -1, 0)
            iter_mcmc = np.arange(signal.shape[0])
            if self.sigma is not None:
                if len(self.signal.shape) == len(self.sigma.shape):
                    sigma = (self.sigma[..., rank_indices])
                    uncertainty = np.moveaxis(sigma, -1, 0)
                elif self.signal.ndim - self.sigma.ndim == 1:
                    uncertainty = np.repeat(self.sigma[..., np.newaxis], len(iter_mcmc), axis=-1)
                    uncertainty = np.moveaxis(uncertainty, -1, 0)
            elif self.cov_mat is not None:
                uncertainty = np.linalg.inv((self.cov_mat[rank_indices]))
            
            theta_fit = (theta_fit[:, start:end]).T
            if iter_fixed_theta is not None: 
                iter_fixed_theta = (iter_fixed_theta[:, start:end]).T
            else:
                iter_fixed_theta = np.array([None for _ in range(end - start)])
        
            values = np.zeros((theta_fit.shape[-1], signal.shape[0])) # Npar x Npix
            stds = np.zeros((theta_fit.shape[-1], signal.shape[0])) # Npar x Npix
            
        return iter_mcmc, signal, uncertainty, values, stds, theta_fit, iter_fixed_theta
    
    
    def _distribute_inputs(self, theta, clusters=None, iter_fixed_theta=None, 
                           **kwargs):
        """Prepare serial pixel or cluster inputs for the MCMC runner."""
        
        values = np.zeros((theta.shape[0], self.indices.size)) # Npar x Npix
        stds = np.zeros((theta.shape[0], self.indices.size)) # Npar x Npix
        
        
        if clusters is not None:
            if self.sigma is not None:
                if len(self.sigma.shape) < len(self.signal.shape):
                    uncertainty = [np.repeat(self.sigma[..., np.newaxis], len(cluster_idx), axis=-1) for cluster_idx in clusters]
                else:
                    uncertainty = [self.sigma[..., cluster_idx] for cluster_idx in clusters]
            elif self.cov_mat is not None:
                invs_cm = np.linalg.inv(self.cov_mat)
                uncertainty = [[invs_cm[idx] for idx in clusters_idx] for clusters_idx in clusters]
            else:
                raise ValueError("Either sigma or invs cm must be given as input")
                
            if not np.log2(np.sqrt(self.indices.size / 12)).is_integer():
                raise NotImplementedError("Implementear caso indices no tood el mapa")
            else:
                iter_mcmc, signal, theta_fit = [], [], []
                dist_iter_fixed_theta = []
                for cluster_idx in clusters:
                    iter_mcmc.append(self.indices[cluster_idx])
                    signal.append(self.signal[..., cluster_idx])

                    theta_fit.append(np.median(theta[...,cluster_idx], axis=-1))
                    if iter_fixed_theta is not None: 
                        dist_iter_fixed_theta.append(iter_fixed_theta[...,cluster_idx])
                    else:
                        dist_iter_fixed_theta.append(None)

        else:
            iter_mcmc = np.arange(self.indices.size)
            theta_fit = theta.T
            if iter_fixed_theta is not None: 
                dist_iter_fixed_theta = iter_fixed_theta.T 
            else:
                dist_iter_fixed_theta = np.array([None for _ in range(self.indices.size)])
            
            if self.sigma is not None:
                if len(self.sigma.shape) == 1 and len(self.sigma) == self.freqs.size:
                    uncertainty = np.copy(self.sigma)
                    for i, s_size in enumerate(self.signal.shape[1:]):
                        uncertainty = np.repeat(uncertainty[..., np.newaxis], s_size, axis=1+i)
                    uncertainty = uncertainty.T
                if len(self.sigma.shape) == 2:
                    if self.sigma.shape == (self.freqs.size, len(self.sp)):
                        uncertainty = np.repeat(self.sigma[..., np.newaxis], len(iter_mcmc), axis=-1)  
                    elif self.sigma.shape == (self.freqs.size, iter_mcmc.size):
                        uncertainty = self.sigma
                    uncertainty = np.moveaxis(uncertainty, -1, 0)
                else:
                    if (self.sigma.shape[-1] != len(iter_mcmc)):
                        uncertainty = np.repeat(self.sigma[..., np.newaxis], len(iter_mcmc), axis=-1)  
                    else: 
                        uncertainty = self.sigma
                    uncertainty = np.moveaxis(uncertainty, -1, 0)
            
            else:
                uncertainty = np.linalg.inv(self.cov_mat)

            if self.signal.shape[-1] != self.indices.size: 
                signal = np.moveaxis(self.signal[..., self.indices], -1, 0)
            else:
                signal = np.moveaxis(self.signal, -1, 0)

        return iter_mcmc, signal, uncertainty, values, stds, theta_fit, dist_iter_fixed_theta
    
    
