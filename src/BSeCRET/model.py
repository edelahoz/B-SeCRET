import inspect
import numpy as np
from functools import partial


class Model:
    """Describe a parametric emission model and its free parameters.

    Parameters
    ----------
    d_comp : dict
        Mapping from component names (for example ``"cmb"`` or ``"dust"``)
        to callables implementing those components.
    sp : iterable of str, optional
        Stokes parameters used by the component models.  If omitted, one
        amplitude-like parameter is generated per component.
    d_sys : dict, optional
        Systematic-model definitions.  The current implementation reserves
        this interface but does not yet support systematics during model
        construction.
    subsets : dict, optional
        Mapping from subset names to the parameter names sampled in each
        subset.
    fixed_pars : dict, optional
        Fixed keyword arguments passed to each component model.
    **kwargs
        Additional keyword arguments passed to the generated model.

    Attributes
    ----------
    components : list
        Component names in insertion order.
    comp_models : dict
        Component-name to callable mapping.
    parameters : dict
        Parameter names grouped by component.
    idx_par : dict
        Integer indices selecting each component's parameters from a full
        parameter vector.
    parnames : list
        Full ordered list of parameter names.
    """
    
    def __init__(self, d_comp, sp=None, d_sys=None, subsets=None, 
                 fixed_pars=None, **kwargs):
        """Initialize a model description from component callables."""
        
        assert isinstance(d_comp, dict), """d_comp must be a dictionary with 
        the name of the component as key and the function as value"""
        
        
        self.components = list(d_comp.keys())
        self.comp_models = d_comp
        
        self.sp = sp
        self.parameters = {}
        self.idx_par = {}
        self.parnames = []
        
        idx_par = 0 # initialize parameter index
        for comp, func in zip(self.components, self.comp_models.values()):
            sig = inspect.signature(func)
            aux = [par.name for par in sig.parameters.values() if self._cond(par)][1:]
            if self.sp is not None:
                self.parameters[comp] = [f"{aux[0]}{'_' + comp[0] if aux[0] == 'a' else ''}{sp_par}" for sp_par in sp ]
            else:
                self.parameters[comp] = [f"{aux[0]}_{comp[0]}"] 
            self.parameters[comp] += [f"{p}_{comp[0]}" for p in aux[1:]]
            self.idx_par[comp] = np.arange(idx_par, idx_par + len(self.parameters[comp]))
            self.parnames.extend(self.parameters[comp])
            idx_par += len(self.parameters[comp])
                
        if d_sys is not None:
            self.systematics = list(d_sys.keys())
            self.syst_models = d_sys.values()
            
            for syst, func in zip(self.systematics, self.syst_models.values()):
                raise NotImplementedError('check where the emission goes')
                sig = inspect.signature(func)
                aux = [par.name for par in sig.parameters.values() if self._cond(par)][2:]
                self.parameters[syst] = aux
                
                self.idx_par[syst] = np.arange(idx_par, idx_par + len(self.parameters[syst]))
                self.parnames.append(self.parameters[syst])
                idx_par += len(self.parameters[syst])
        else:
            self.systematics = None
            self.sys_models = None
        
        self.fixed_pars = fixed_pars
        self.subsets = subsets
        self.kwargs = kwargs
        
        
    @property
    def subsets(self):
        """Return the configured parameter subsets, if any."""
        return self._subsets

    @subsets.setter
    def subsets(self, d_subpar):
        """Validate and store a mapping of subset names to parameters."""
        if d_subpar is None:
            self._subsets = None
        else:
            user_parnames = set()
            for pars in d_subpar.values():
                user_parnames.update(pars)
            if set(self.parnames) != user_parnames: 
                raise ValueError("The input parnames are different from the model parameters")

            self._subsets = d_subpar
        
    
    @staticmethod
    def _cond(par: inspect.Parameter) -> bool:
        """Return whether an inspected argument is a required parameter."""
        if par.default != inspect._empty:
            return False
        elif par.name in ["args", "kwargs"]:
            return False
        else:
            return True
        
    def get_fit_par(self, subset=None):
        """Return a boolean mask identifying parameters fitted in a subset.

        Parameters
        ----------
        subset : str, optional
            Name of the configured subset.  Required when subsets were
            supplied to the model.

        Returns
        -------
        numpy.ndarray
            Boolean mask over :attr:`parnames`.
        """
        if self.subsets is None:
            return np.ones(len(self.parnames))
        else:
            if subset is None: raise ValueError('Must specify subset')
            return np.in1d(self.parnames, self.subsets[subset])
        
    
    def generate_model(self, subset=None, fit_clusters=False, **kwargs):
        """Create a callable that evaluates the configured emission model.

        Parameters
        ----------
        subset : str, optional
            Subset of parameters to fit when ``self.subsets`` is configured.
        fit_clusters : bool, default=False
            Whether parameters and emissions should be broadcast over pixel
            clusters.
        **kwargs
            Additional fixed arguments passed to the generated callable.

        Returns
        -------
        callable
            Function accepting ``freqs`` and a parameter vector, plus the
            optional ``cond_theta`` and fitting arguments used by B-SeCRET.

        Raises
        ------
        ValueError
            If subsets are configured but no subset name is provided.
        """
                        
        def _model(freqs, theta_fit, cond_theta=None, fit_par=None, 
                   fixed_pars=None, comp_models=None, sys_models=None, 
                   idx_par=None, fit_clusters=False, sp=None, **kwargs):
            """Evaluate component models and sum their emission."""
            
            if fixed_pars is None: fixed_pars = {}
            if sp is None: sp = 'I'
            
            # Theta
            if fit_par is not None:
                theta_fit = iter(theta_fit)
                theta_fixed = iter(cond_theta)
                
                if not fit_clusters:
                    theta = np.array([next(theta_fit) if bpar else next(theta_fixed) for bpar in fit_par])
                else: 
                    clus_npix = cond_theta.shape[-1]
                    theta = np.array([np.repeat(next(theta_fit), clus_npix) if bpar else next(theta_fixed) for bpar in fit_par])
                    theta = np.squeeze(theta)
                
            else:
                if fit_clusters: 
                    raise NotImplementedError("Need to check")
                    clus_npix = next(kwargs["clus_npix"])
                theta = theta_fit
                
        
            emission = 0
            for comp, comp_model in comp_models.items():
                emission = emission + comp_model(freqs, theta[idx_par[comp]], sp=sp,
                                       **fixed_pars[comp], **kwargs)
                
            if fit_clusters and (clus_npix == 1) and (emission.ndim == 1): emission = emission[..., np.newaxis]
                  
            if sys_models is not None:
                for syst, sys_model in sys_models.items():
                    emission = sys_model(freqs, emission, theta[idx_par[syst]], **kwargs)
                
            return emission
        
        
        if self.subsets is not None:
            if subset is None:
                raise ValueError("User must specify which subspace is going to be sampled")
            else:
                parnames_fit = self.subsets[subset]
        
            fit_par = np.in1d(self.parnames, parnames_fit)
        else:
            fit_par = None
        
        model = partial(_model, fit_par=fit_par, fixed_pars=self.fixed_pars,
                        comp_models=self.comp_models, sys_models=self.sys_models,
                        idx_par=self.idx_par, sp=self.sp, fit_clusters=fit_clusters, 
                        **self.kwargs,  **kwargs)
        return model


    
class Prior:
    """Build log-prior functions for named model parameters.

    Parameters
    ----------
    prior_list : iterable of tuple
        Entries of the form ``(parameter_name, prior, *prior_args)``.  The
        prior may be a callable or the name of a built-in ``log_*`` method.
    parnames : sequence of str
        Ordered model parameter names used to resolve prior indices.
    **kwargs
        Reserved for compatibility with caller code.

    Attributes
    ----------
    priors : list
        Tuples containing parameter indices, prior callables, and their
        positional arguments.
    """

    def __init__(self, prior_list, parnames, **kwargs):
        """Resolve prior specifications against the model parameter names."""
        self.priors = []
        
        for prior in prior_list:
            idx_prior = np.where(np.in1d(parnames, prior[0]))[0]
            
            if hasattr(prior[1], '__call__'): # check if it is a function
                prior_func = prior[1]
            elif isinstance(prior[1], str):
                prior_func = getattr(self, f"log_{prior[1]}")
            
            p_args = prior[2:] if len(prior) >= 3 else []
                
            self.priors.append((idx_prior, prior_func, *p_args))
    
    def generate_prior(self, fit_clusters=False, fit_par=None):
        """Create a callable that evaluates the total log prior.

        Parameters
        ----------
        fit_clusters : bool, default=False
            Whether fitted parameters are expanded over cluster pixels.
        fit_par : array-like of bool, optional
            Mask identifying fitted parameters when conditional parameters
            are supplied.

        Returns
        -------
        callable
            Function accepting ``theta`` and optional ``cond_theta``.
        """

        def prior_model(theta, cond_theta=None):
            """Evaluate all configured priors and sum their contributions."""
            
            if cond_theta is not None:
                theta_fit = iter(theta)
                theta_fixed = iter(cond_theta)
            
                if not fit_clusters:
                    theta = np.array([next(theta_fit) if bpar else next(theta_fixed) for bpar in fit_par])
                else: 
                    clus_npix = cond_theta.shape[-1]
                    theta = np.array([np.repeat(next(theta_fit), clus_npix) if bpar else next(theta_fixed) for bpar in fit_par])
                    theta = np.squeeze(theta)
            out = 0
            for idx, p_func, p_args in self.priors:
                vals = theta[idx]
                if fit_clusters and fit_par[idx] and vals.shape[-1] > 1:
                    vals = vals.squeeze()[0]

                out += p_func(vals, *p_args)
            return out
            
        return prior_model
    
    @staticmethod
    def log_positive(value, *args, **kwargs):
        """
        Funtion that returns the log function of the step function.
    
        Parameters
        ----------
        value : float
            Input value.
    
        Returns
        -------
        float
            Returns zero if value is positive, -infinity otherwise.
    
        """
        return -np.inf if value < 0 else 0
    
    @staticmethod
    def log_gaussian(value, mean, std, *args, **kwargs):
        """
        Funtion that returns the logarithm of the Gaussian distribution.
    
        Parameters
        ----------
        value : float
            Input value.
        mean : float
            Mean of the distribution.
        std : float
            Standard deviation of the distribution.
    
        Returns
        -------
        float
            Returns -0.5 * ((value - mean) ** 2 / (std ** 2) + np.log(2 * np.pi * std ** 2)).
    
        """
        return -0.5 * ((value - mean) ** 2 / (std ** 2) + np.log(2 * np.pi * std ** 2))
    
    @staticmethod
    def log_gaussian_positive(value, mean, std, *args, **kwargs):
        """
        Funtion that returns the logarithm of the Gaussian distribution if the input
        value is positive.
    
        Parameters
        ----------
        value : float
            Input value.
        mean : float
            Mean of the distribution.
        std : float
            Standard deviation of the distribution.
    
        Returns
        -------
        float
            Returns -0.5 * ((value - mean) ** 2 / (std ** 2) + np.log(2 * np.pi * std ** 2))
            if the input value is positive, -infinity otherwise.
    
        """
        if value < 0:
            return -np.inf 
        else:
            return -0.5 * ((value - mean) ** 2 / (std ** 2) + np.log(2 * np.pi * std ** 2))
    
    @staticmethod
    def log_uniform(value, vmin, vmax, *args, **kwargs):
        """
        Funtion that returns the logarithm of the uniform distribution U(vmin, vmax).
    
        Parameters
        ----------
        value : float
            Input value.
        vmin : float
            Interval's minimum.
        vmin : float
            Interval's maximum.    
    
        Returns
        -------
        float
            Returns zero if the input value belongs to the inverval [vmin, vmax], 
            -infinity otherwise.
    
        """
        return 0.0 if vmin <= value <= vmax else -np.inf
    
    @staticmethod
    def log_uniform_gaussian(value, vmin, vmax, mean, std, *args, **kwargs):
        """
        Funtion that returns the logarithm of the Gaussian distribution if the input
        value belongs to the inverval [vmin, vmax].
    
        Parameters
        ----------
        value : float
            Input value.
        vmin : float
            Interval's minimum.
        vmin : float
            Interval's maximum.    
        mean : float
            Mean of the distribution.
        std : float
            Standard deviation of the distribution.
    
        Returns
        -------
        float
            Returns -0.5 * ((value - mean) ** 2 / (std ** 2) + np.log(2 * np.pi * std ** 2))
            if the input value belongs to the inverval [vmin, vmax], -infinity otherwise.
    
        """
        return -0.5 * ((value - mean) ** 2 / (std ** 2) + np.log(2 * np.pi * std ** 2)) if vmin <= value <= vmax else -np.inf


