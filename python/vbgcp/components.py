import numpy as np
from vbgcp.utils import get_dim_factors, rand_factors, check_rank_factors, eyes_precisions, \
    zeros_factors, compact_to_full_offset

from jax.scipy.stats import beta


class FitParams:
    def __init__(self, tensor_shape, tensor_rank, observed_data=1, fit_offset_dim=None, fit_factors_dim=None,
                 fit_shape_param=True, shape_update='MM-G', shared_precision_dim=None, shared_precision_mode=None,
                 neuron_groups=None, ite_max=1000, disppct=1, time_index=None):
        """ Variational Inference Parameters
        :param tensor_shape: Shape of the observed tensor
        :param tensor_rank: Assumed Rank of the observed tensor
        :param observed_data: Missing Data
        :param fit_offset_dim: Offset dimensions to fit
        :param fit_factors_dim: Factors dimensions to fit
        :param fit_shape_param: Do fit shape parameter
        :param shape_update: Method to estimate PG-KL in free energy (ELBO)
        :param shared_precision_dim: Share precision (ARD)
        :param shared_precision_mode: Share precision (Mode-wise)
        :param neuron_groups: Define groups for this mode
        :param ite_max: Variational Expectation Maximization iterations
        :param time_index: index of the temporal component (used in GP-based implementation)
        """

        # Dimensions of the problem
        self.rank = tensor_rank
        self.shape = list(tensor_shape)

        # Missing Data (Default: None)
        self.observed_data = observed_data
        if np.all(observed_data) == 1:
            self.observed_data = 1

        # Fit offset (Default: No)
        if (fit_offset_dim is None) or np.all(fit_offset_dim == np.zeros(len(self.shape))):
            self.fit_offset = False
            self.fit_offset_dim = np.zeros(len(self.shape), dtype=bool)
        else:
            assert len(fit_offset_dim) == len(self.shape), 'Incorrect offset dimensions'
            self.fit_offset = True
            self.fit_offset_dim = fit_offset_dim

        # Shape parameter and fitting method
        self.fit_shape_param = fit_shape_param
        self.shape_update = shape_update

        # Fit factors
        if fit_factors_dim is None:
            fit_factors_dim = np.ones(len(self.shape), dtype=bool)
        else:
            assert len(fit_factors_dim) == len(self.shape), 'Incorrect factors dimensions'
        self.fit_factors_dim = fit_factors_dim

        # ARD-type procedures
        if shared_precision_dim is None:
            shared_precision_dim = np.zeros(len(self.shape), dtype=bool)
        else:
            assert len(shared_precision_dim) == len(self.shape), 'Incorrect shared precision dimensions'
        self.shared_precision_dim = shared_precision_dim

        if not(shared_precision_mode is None):
            assert not(neuron_groups is None), 'No mode groups provided'
            assert (self.shape[shared_precision_mode] == neuron_groups.shape[0]), 'Groups and Mode dimension mismatch'

        self.neuron_groups = neuron_groups
        self.shared_precision_mode = shared_precision_mode

        self.ite_max = ite_max
        self.disppct = disppct

        if time_index is not None:
            self.time_index = time_index


class VBGCPPriors:
    def __init__(self, fit_params: FitParams, factors_mean=None, factors_precision=None,
                 offset_mean=None, offset_precision=None, a_shared=1, b_shared=100, a_mode=100, b_mode=1,
                 ard_hyperopt='none', ard_hyperopt_lr=0.01):
        """ Priors for Variational Inference
        :param fit_params: FITParams:  Variational Inference Parameters
        :param factors_mean: Prior mean for the CP factors
        :param factors_precision: Prior Diagonal Precision Matrices  for the CP factors
        :param offset_mean: Prior mean  for the offset
        :param offset_precision: Prior precision  for the offset
        :param a_shared: 1st Gamma parameter for across-mode precision matrices. Default a_shared=1, b_shared=100: prior mean
            precision a/b = 0.01, the factors' initial prior precision (see factors_precision), with a large variance.
        :param b_shared: 2nd Gamma parameter for across-mode precision matrices
        :param a_mode: 1st Gamma parameter for within-mode precision matrices
        :param b_mode: 2nd Gamma parameter for within-mode precision matrices
        :param ard_hyperopt: 'none' (fixed a_shared, b_shared), 'b' or 'ab': update them by empirical Bayes
            after each ARD precision update (see Mixin._update_ard_hyperparameters)
        :param ard_hyperopt_lr: damping of those updates, in log space (1: no damping)
        """

        # Factors: Mean
        if factors_mean is None:
            factors_mean = zeros_factors(fit_params.shape, fit_params.rank)
        self.factors_mean = factors_mean

        # Factors: Precision
        if factors_precision is None:
            factors_precision = eyes_precisions(fit_params.shape, fit_params.rank, weight=0.01)
        self.factors_precision = factors_precision

        # Offset: Mean (compact form)
        offset_shape = [fit_params.shape[ii] for ii in np.where(fit_params.fit_offset_dim)[0]]
        if offset_mean is None:
            offset_mean = np.zeros(offset_shape)
        self.offset_mean = offset_mean

        # Offset: Precision (compact form)
        if offset_precision is None:
            offset_precision = 1e-5 * np.ones(offset_shape)
        self.offset_precision = offset_precision

        # Precision priors parameters
        self.a_shared = a_shared
        self.b_shared = b_shared
        self.a_mode = a_mode
        self.b_mode = b_mode
        self.ard_hyperopt = ard_hyperopt
        self.ard_hyperopt_lr = ard_hyperopt_lr

        self.check_priors(fit_params)

    def check_priors(self, fit_params):

        assert get_dim_factors(self.factors_mean) == fit_params.shape, \
            'Incorrect prior factors dimensions'

        assert check_rank_factors(self.factors_mean) == fit_params.rank, \
            'Incorrect prior factors rank'

        assert get_dim_factors(self.factors_precision) == fit_params.shape, \
            'Incorrect prior precision dimensions'

        assert check_rank_factors(self.factors_precision) == fit_params.rank ** 2, \
            'Incorrect prior precision rank'

        offset_shape = [fit_params.shape[ii] for ii in np.where(fit_params.fit_offset_dim)[0]]
        assert offset_shape == list(self.offset_mean.shape) or \
        (offset_shape == [] and np.all(self.offset_mean.shape) == 0), \
            'Incorrect offset mean dimensions'

        assert offset_shape == list(self.offset_precision.shape)or \
        (offset_shape == [] and np.all(self.offset_mean.shape) == 0), \
            'Incorrect offset precision dimensions'


class VBGCPPosteriors:
    def __init__(self, fit_params: FitParams, factors_mean=None, factors_variance=None,
                 offset_mean=None, offset_variance=None, latent_mean=None):
        """ Posteriors for Variational Inference
        :param fit_params: FITParams:  Variational Inference Parameters
        :param factors_mean: Posteriors mean for the CP factors
        :param factors_variance: Posteriors Variance Matrices  for the CP factors
        :param offset_mean: Posteriors mean  for the offset
        :param latent_mean: Posteriors mean for the latent
        """

        self.latent_mean = latent_mean

        # Factors: Mean
        if factors_mean is None:
            factors_mean = rand_factors(fit_params.shape, fit_params.rank, weight=1)
        self.factors_mean = factors_mean

        # Factors: Variance
        if factors_variance is None:
            factors_variance = _init_factors_posterior_variance(fit_params.shape, fit_params.rank)
        self.factors_variance = factors_variance

        # Offset: Mean (same size as observed tensor)
        if offset_mean is None:
            if fit_params.fit_offset:
                offset_mean = _init_offset_posterior(fit_params.shape,
                                                     fit_params.fit_offset_dim,
                                                     fit_params.observed_data)
            else:
                offset_mean = np.zeros(fit_params.shape)
        self.offset_mean = offset_mean

        # Offset: Variance (same size as observed tensor)
        if offset_variance is None:
            if fit_params.fit_offset:
                offset_variance = _init_offset_posterior(fit_params.shape,
                                                         fit_params.fit_offset_dim,
                                                         fit_params.observed_data)
            else:
                offset_variance = np.zeros(fit_params.shape)
        self.offset_variance = offset_variance
        self.check_posteriors(fit_params)

    def check_posteriors(self, fit_params):

        assert get_dim_factors(self.factors_mean) == fit_params.shape, \
            'Incorrect posterior factors dimensions'

        assert check_rank_factors(self.factors_mean) == fit_params.rank, \
            'Incorrect posterior factors rank'

        assert get_dim_factors(self.factors_variance) == fit_params.shape, \
            'Incorrect posterior factor precision dimensions'

        assert check_rank_factors(self.factors_variance) == fit_params.rank ** 2, \
            'Incorrect posterior factor precision rank'

        assert fit_params.shape == list(self.offset_mean.shape), \
            'Incorrect posterior offset mean dimensions'

        assert fit_params.shape == list(self.offset_variance.shape), \
            'Incorrect posterior offset mean dimensions'


def _init_offset_posterior(tensor_shape, fit_offset_dim, observed_data):

    # Shape of the compact form
    offset_shape = [tensor_shape[ii] for ii in np.where(fit_offset_dim)[0]]

    # Compact Init (could use something else than zeros)
    compact_offset = np.zeros(offset_shape)

    # Full Offset
    offset = compact_to_full_offset(compact_offset, tensor_shape, fit_offset_dim) * observed_data

    return offset


def _init_factors_posterior_variance(tensor_shape, tensor_rank, weight=0.1):
    factors_variance = eyes_precisions(tensor_shape, tensor_rank, weight=0.1)

    for dim_ext in range(len(tensor_shape)):
        for dim_int in range(tensor_shape[dim_ext]):
            tmp = weight*np.random.normal(size=(tensor_rank, tensor_rank))
            tmp = np.transpose(tmp) @ tmp
            factors_variance[dim_ext][dim_int   , :] = np.reshape(tmp, (-1))

    return factors_variance

from warnings import warn
from functools import partial

from bayesnewton.kernels import Matern32, Independent
from bayesnewton.ops import process_noise_covariance
from bayesnewton.ops import _sequential_kf, _sequential_rts, _parallel_rts
from bayesnewton.utils import softplus, softplus_inv

from vbgcp.optimizers import BugFixAdam as Adam
from vbgcp.parallel_kf import parallel_kf

import objax
import jax 
from jax import jit, vmap
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree





def compute_As(kernel, dt):
    return vmap(kernel.state_transition)(dt)

def state_space_matrices(kernel, dt):
    Pinf = kernel.stationary_covariance()
    minf = jax.numpy.zeros([Pinf.shape[0], 1])

    As = compute_As(kernel, dt)
    Qs = vmap(process_noise_covariance, [0, None])(As, Pinf)
    H = kernel.measurement_model()
    return Pinf, minf, As, Qs, H


def all_state_space_matrices(kernel, dt, smoothing_dt):
    """
    filtering (dt) state space matrices, including smoothing matrices (smoothing_dt)
    """
    Pinf, minf, As, Qs, H = state_space_matrices(kernel, dt)
    
    smoothing_As = compute_As(kernel, smoothing_dt)
    Qfunc = vmap(process_noise_covariance, [0, None])
    smoothing_Qs = Qfunc(smoothing_As, Pinf)

    return Pinf, minf, As, smoothing_As, Qs, smoothing_Qs, H

# parallel-in-time algorithms pay off on a GPU; on CPU the sequential ones give the same result faster
_kf, _rts = (parallel_kf, _parallel_rts) if jax.default_backend() == 'gpu' else (_sequential_kf, _sequential_rts)
jit_fast_kalman_filter = jit(partial(_kf, return_predict=False))
jit_fast_rts = jit(partial(_rts, return_full=False) )
jit_fast_rts_full = jit(partial(_rts, return_full=True) )



def fast_kf_rtss(y, noise_cov, dt, smoothing_dt, kernel, return_full=False):
    mask = None
    Pinf, minf, As, smoothing_As, Qs, smoothing_Qs, H = all_state_space_matrices(kernel, dt, smoothing_dt)

    # kalman filter 
    ell, f_means, f_covs = jit_fast_kalman_filter(As, Qs, H, y, noise_cov, minf, Pinf, mask)

    # smoothing
    if return_full:
        s_means, s_covs, gains = jit_fast_rts_full(f_means, f_covs, smoothing_As, smoothing_Qs, H)
    else:
        s_means, s_covs, gains = jit_fast_rts(f_means, f_covs, smoothing_As, smoothing_Qs, H)

    return ell, (f_means, f_covs), (s_means, s_covs, gains)






"""
Warping utilities
"""
import matplotlib.pyplot as plt


def vectorized_beta_cdf(x, a, b, c, padding=1e-5):
    x = padding + (1 - 2 * padding) * x  
    return beta.cdf(x, a[None, ...], b[None, ...])

def kumaraswamy_cdf(x, a=1, b=1, padding=1e-5):
    x = padding + (1 - 2 * padding) * x 
    return 1 - (1 - x ** a) ** b

def vectorized_kumaraswamy_cdf(x, a, b, c=None, padding=1e-5, max_shift=0.2):
    
    # apply padding for numerical stability
    warped_x = padding + (1 - 2 * padding) * x 
    
    # apply kumaraswamy translation
    warped_x =  1 - (1 - warped_x ** a[None, ...]) ** b[None, ...]

    # optionally shift the inputs
    if c is not None:
        warped_x = vectorized_shift(warped_x, a, b, c, max_shift=max_shift)
    return warped_x

def vectorized_shift(x, a, b, c, max_shift=0.2):
    # c in (0, 1) shifts the warped time by up to +/- max_shift (as a fraction of the trial)
    return x + 2 * max_shift * (c[None, ...] - 0.5)


def inv_sigmoid(x):
  epsilon = 1e-8
  x = jnp.clip(x, epsilon, 1. - epsilon)
  return jnp.log(x / (1. - x))


def plot_warping_function(a, b):
    pts = np.linspace(0, 1, 100)[:, None]
    translated_pts = np.array(vectorized_kumaraswamy_cdf(pts, a, b))
    plt.figure()
    plt.plot(pts, translated_pts)
    plt.xlabel('Per-trial time ')
    plt.ylabel('Warped Time')
    plt.title('Learned Warping Function')
    plt.grid()
    plt.plot([0, 1], [0, 1], 'k--', label='Reference')
    plt.legend()
    plt.show()





class WarpingFunctions(objax.Module):
    def __init__(self,
                 n_warps, 
                 scale_a=0.2, 
                 scale_b=0.2,
                 reference_index=0,
                 fix_reference_index=True,
                 warping_func_type='kumaraswamy',
                 trainable=True,
                 init_a=None,
                 init_b=None,
                 max_shift=0.2):

        self.n_warps = n_warps
        self.max_shift = max_shift

        # reparameterization for a and b (softplus)
        self.transformer_func = softplus
        self.transformer_func_inv = softplus_inv

        # reparameterization for c
        self.c_transformer_func = jax.nn.sigmoid
        self.c_transformer_func_inv = inv_sigmoid

        self.warping_func = None 
        self.warping_func_type = warping_func_type


        init_a = jnp.ones([n_warps]) if init_a is None else jnp.array(init_a)
        init_b = jnp.ones([n_warps]) if init_b is None else jnp.array(init_b)
        init_c = jnp.ones([self.n_warps]) * 0.5 

        print(f'Using warping function type: {warping_func_type}')
        if warping_func_type in {'kumaraswamy', 'shift', 'kumaraswamy+shift'}:    
            self.warping_func = partial(vectorized_kumaraswamy_cdf, max_shift=max_shift)
        else:
            raise ValueError("Unsupported warping function type.")
        

        if trainable:
            self.transformed_a = objax.TrainVar(self.transformer_func_inv(init_a))
            self.transformed_b = objax.TrainVar(self.transformer_func_inv(init_b))
            
            if self.warping_func_type == 'kumaraswamy+shift':
                self.transformed_c = objax.TrainVar(self.c_transformer_func_inv(init_c))
            elif self.warping_func_type == 'kumaraswamy':
                self.transformed_c = objax.StateVar(self.c_transformer_func_inv(init_c))
            elif self.warping_func_type == 'shift':
                self.transformed_a = objax.StateVar(self.transformer_func_inv(init_a))
                self.transformed_b = objax.StateVar(self.transformer_func_inv(init_b))
                self.transformed_c = objax.TrainVar(self.c_transformer_func_inv(init_c))
        else:
            self.transformed_a = objax.StateVar(self.transformer_func_inv(init_a))
            self.transformed_b = objax.StateVar(self.transformer_func_inv(init_b))
            self.transformed_c = objax.StateVar(self.c_transformer_func_inv(init_c))


        self.transformed_scale_a = objax.TrainVar(softplus_inv(jnp.array([scale_a])))
        self.transformed_scale_b = objax.TrainVar(softplus_inv(jnp.array([scale_b])))


        # reference trial: the warp-identifiability anchor, whose warp is held fixed during each
        # warp/joint step (restore_reference). A plain int -- the energy does not depend on it.
        self.reference_index = int(reference_index)
        self.reference_index_rng = np.random.default_rng(0)
        # if True, randomize_reference() is a no-op and reference_index stays
        # fixed at the value passed in above
        self.fix_reference_index = fix_reference_index

    def randomize_reference(self):
        if self.fix_reference_index:
            return
        self.reference_index = int(self.reference_index_rng.integers(0, self.n_warps))

    def restore_reference(self, previous_values):
        # put the reference trial's warp parameters back to their values before an optimizer step,
        # so the reference never moves, whatever the gradient or optimizer state did to it
        ref = self.reference_index
        for var, previous in zip(self.warp_vars().values(), previous_values):
            var.assign(var.value.at[ref].set(previous[ref]))

    @property
    def scale_a(self):
        return softplus(self.transformed_scale_a.value)

    @property
    def scale_b(self):
        return softplus(self.transformed_scale_b.value)

    def scale_vars(self):
        return objax.VarCollection({
            'transformed_scale_a': self.transformed_scale_a,
            'transformed_scale_b': self.transformed_scale_b,
        })

    def warp_vars(self):
        return objax.VarCollection({
            'transformed_a': self.transformed_a,
            'transformed_b': self.transformed_b,
            'transformed_c': self.transformed_c,
        })

    @property
    def a(self):
        return self.transformer_func(self.transformed_a.value)

    @property
    def b(self):
        return self.transformer_func(self.transformed_b.value)

    @property
    def c(self):
        return self.c_transformer_func(self.transformed_c.value)
    
    def translate_points(self, X_input):
        return self.warping_func(X_input, self.a, self.b, self.c)
        

    @staticmethod
    def translate_points_trial_by_trial(X_input, a, b, c, warping_func=vectorized_kumaraswamy_cdf):
        """
        Warp each trial's own time points with that trial's warp.
        X_input: list of K arrays, the time points of the kth trial.
        Returns a list of K arrays, the warped time points of the kth trial.

            trial1 = np.array([0, 1, 2])/2.
            trial2 = np.array([0, 1, 2, 5])/5.
            a_s, b_s, c_s = np.array([1., 2.]), np.array([0.5, 1.]), np.array([0.5, 0.5])

            WarpingFunctions.translate_points_trial_by_trial([trial1, trial2], a_s, b_s, c_s)
            
        """
        assert len(X_input) == len(a) == len(b) == len(c), "Length of trials must match number of warps"
        return [warping_func(X_input[k], a[k], b[k], c[k]) for k in range(len(X_input))]
    
    @staticmethod
    def indices(X_input):
        # ordered indices
        return jnp.argsort(X_input)

    

    def log_prior(self):
        I = jnp.eye(self.n_warps)
        mean = self.transformer_func_inv(jnp.ones([self.n_warps]))

        log_prior = jax.scipy.stats.multivariate_normal.logpdf(self.transformed_a.value, mean, jnp.square(self.scale_a) * I) \
                    + jax.scipy.stats.multivariate_normal.logpdf(self.transformed_b.value, mean, jnp.square(self.scale_b) * I)
        
        return log_prior




class SmoothGPPriors():

    def __init__(self, 
                 T, 
                 K, 
                 tensor_rank,
                 warping_func_type='kumaraswamy',
                 warping_scale_a=0.2,
                 warping_scale_b=0.2,
                 trainable_warping_functions=True,
                 init_warping_a=None,
                 init_warping_b=None,
                 include_penalty=False,
                 shared_kernel=False,
                 reference_index=0,
                 fix_reference_index=True,
                 max_shift=0.2,
                 ):
        
    
        # number of time steps 
        self.T = T
        # number of trials 
        self.K = K

        # template times 
        self.ts = np.linspace(0.0, 1.0, self.T)


        self.pseudo_observations = None
        self.pseudo_covariance = None


        # stack of "tensor_rank" independent Matern-3/2 kernels 
        variance = 1.
        lengthscale= 0.25 
        if shared_kernel:
            kernel_ = Matern32(fix_variance=True, variance=variance, lengthscale=lengthscale)
            self.kernel = Independent(
                [ kernel_ for _ in range(tensor_rank)] 
            )
        else:
            self.kernel = Independent(
                [ Matern32(fix_variance=True, variance=variance, lengthscale=lengthscale) for _ in range(tensor_rank)] 
            )

        self.warping_funcs = WarpingFunctions(
            n_warps=K, 
            scale_a=warping_scale_a, 
            scale_b=warping_scale_b, 
            warping_func_type=warping_func_type,
            trainable=trainable_warping_functions,
            init_a=init_warping_a,
            init_b=init_warping_b,
            reference_index=reference_index,
            fix_reference_index=fix_reference_index,
            max_shift=max_shift,
            )


        # hyperparameter optimization
        self.lr = 1e-3
        self.all_vars = self.kernel.vars() + self.warping_funcs.warp_vars()

        self.optimizer = Adam(self.all_vars)

        self.kernel_optimizer = Adam(self.kernel.vars())
        self.warp_optimizer = Adam(self.warping_funcs.warp_vars())
        self.warp_scale_optimizer = Adam(self.warping_funcs.scale_vars())

        self.energy = partial(self.energy, include_penalty=include_penalty)

        # every variable the energy reads must be passed to objax.Jit -- otherwise the ones outside
        # the differentiated group (lengthscales, warps, warp scales) are baked in
        # as constants at the first call
        energy_vars = self.kernel.vars() + self.warping_funcs.vars()
        self.energy_pair = objax.Jit(objax.GradValues(self.energy, self.all_vars), energy_vars)

        self.kernel_energy_pair = objax.Jit(objax.GradValues(self.energy, self.kernel.vars()), energy_vars)
        self.warp_energy_pair = objax.Jit(objax.GradValues(self.energy, self.warping_funcs.warp_vars()), energy_vars)
        self.warp_scale_energy_pair = objax.Jit(objax.GradValues(self.warp_scale_energy, self.warping_funcs.scale_vars()), energy_vars)

        # jitted energies
        self.jit_energy = objax.Jit(self.energy, energy_vars)
        self.jit_warp_scale_energy = objax.Jit(self.warp_scale_energy, energy_vars)

        # compiled functions for the Newton-CG optimizer, built on first use
        self._newton = None





    def warp_inputs(self, add_jitter=False):

        # warp points for K trials
        warped_ts = self.warping_funcs.translate_points(self.ts[:, None]).T  # K x T

        # add a jitter to avoid zero time differences 
        jitter = jnp.arange(self.K)[:, None] * ( 1e-12 if add_jitter else 0.0)
        warped_ts = warped_ts + jitter

        # reshape to 1D array 
        warped_ts = warped_ts.T.reshape(-1)
        sorted_indices = WarpingFunctions.indices(warped_ts)
        dt = jnp.diff(warped_ts[sorted_indices])

        dt = jnp.concatenate([jnp.zeros((1,)), dt])
        smoothing_dt = jnp.concatenate([dt[1:], jnp.zeros((1,))])
        
        return warped_ts, dt, smoothing_dt, sorted_indices

    def filter_and_smooth(self, pseudo_observations, pseudo_covariance):
        _, dt, smoothing_dt, sorted_indices = self.warp_inputs()
        
        _, _, (s_mean, s_cov, gain) = fast_kf_rtss(pseudo_observations[sorted_indices], pseudo_covariance[sorted_indices], dt, smoothing_dt, self.kernel)

        # inverse sorting 
        inverse_indices = np.empty_like(sorted_indices)
        inverse_indices[sorted_indices] = np.arange(len(sorted_indices))

        s_mean = s_mean[inverse_indices, ...]
        s_cov = s_cov[inverse_indices, ...]
        gain = gain[inverse_indices, ...]

        return s_mean, s_cov, gain
    
    def log_marginal_likelihood(self, pseudo_observations, pseudo_covariance):
        _, dt, smoothing_dt, sorted_indices = self.warp_inputs()

        ell, _, _ = fast_kf_rtss(pseudo_observations[sorted_indices], pseudo_covariance[sorted_indices], dt, smoothing_dt, self.kernel)

        return ell

    def energy(self, pseudo_observations, pseudo_covariance, include_penalty=False):
        ell = self.log_marginal_likelihood(pseudo_observations, pseudo_covariance)


        # compute log prior for the warping functions
        if include_penalty:
            ell += self.warping_funcs.log_prior()

        return -1 * ell

    def warp_scale_energy(self, pseudo_observations=None, pseudo_covariance=None):
        """
        Energy restricted to the warp-scale hyperparameters (scale_a/scale_b).
        Unlike self.energy, this skips fast_kf_rtss entirely: scale_a/scale_b
        only enter through warping_funcs.log_prior() (they don't affect
        warp_inputs()/translate_points(), only the *prior* on a/b), so the
        Kalman filter/RTS smoother term is mathematically constant with
        respect to them and contributes zero gradient. pseudo_observations/
        pseudo_covariance are accepted (unused) to match self.energy's call
        signature in optimize_hyperparameters.
        """
        return -1 * self.warping_funcs.log_prior()


    def optimize_hyperparameters(self, pseudo_observations, pseudo_covariance, n_iter=1, lr=None, variables=None,
                                 backtracks=10):
        """
        Adam M-step with revert-on-energy-increase. Before reverting, try up to `backtracks`
        halvings of the rejected step (0: revert straight away).
        """
        lr = lr or self.lr
        E = 0
        # energy / gradient function and optimizer for the variable group being updated
        energy = self.jit_energy
        optimizer = self.optimizer
        if variables is None:
            energy_pair = self.energy_pair
            self.warping_funcs.randomize_reference()
        elif variables == 'kernel':
            energy_pair = self.kernel_energy_pair
            optimizer = self.kernel_optimizer
        elif variables == 'warp':
            energy_pair = self.warp_energy_pair
            optimizer = self.warp_optimizer
            self.warping_funcs.randomize_reference()
        elif variables == 'warp_scale':
            energy = self.jit_warp_scale_energy
            energy_pair = self.warp_scale_energy_pair
            optimizer = self.warp_scale_optimizer

        # compute current energy
        curr_energy = energy(pseudo_observations, pseudo_covariance)
        current_kernel_vars = [ var.value.copy() for var in self.kernel.vars() ]
        current_warping_vars = [ var.value.copy() for var in self.warping_funcs.vars() ]
        
        
        for _ in range(n_iter):
            dE, E = energy_pair(pseudo_observations, pseudo_covariance)

            dE = [ jnp.clip(jnp.nan_to_num(dE_i), -10, 10) for dE_i in dE ]
            warp_values_before = [ var.value for var in self.warping_funcs.warp_vars().values() ]
            optimizer(lr, dE)
            if variables in (None, 'warp'):
                self.warping_funcs.restore_reference(warp_values_before)

            # compute new energy
            new_energy = energy(pseudo_observations, pseudo_covariance)

            # backtracking: if the Adam step raised the energy, try 1/2, 1/4, ... of the same step (Adam's moments are
            # updated once, as without backtracking); revert below only if every shortened step fails too
            if new_energy > curr_energy and backtracks > 0:
                stepped_kernel_vars = [ var.value for var in self.kernel.vars() ]
                stepped_warping_vars = [ var.value for var in self.warping_funcs.vars() ]
                for k in range(1, backtracks + 1):
                    for var, old, new in zip(self.kernel.vars(), current_kernel_vars, stepped_kernel_vars):
                        var.assign(old + 0.5 ** k * (new - old))
                    for var, old, new in zip(self.warping_funcs.vars(), current_warping_vars, stepped_warping_vars):
                        var.assign(old + 0.5 ** k * (new - old))
                    new_energy = energy(pseudo_observations, pseudo_covariance)
                    if new_energy <= curr_energy:
                        print('INFO: [{}] Energy decreased after backtracking the step by 1/{}'.format(variables or 'joint', 2 ** k))
                        break

            if new_energy > curr_energy: # revert the step
                print('INFO: [{}] Energy increased from {} to {} -- reverting'.format(variables or 'joint', curr_energy, new_energy))
                
                # revert the step 
                for var, val in zip(self.kernel.vars(), current_kernel_vars):
                    var.assign(val)
                for var, val in zip(self.warping_funcs.vars(), current_warping_vars):
                    var.assign(val)

                break

            else:
                curr_energy = new_energy
                current_kernel_vars = [ var.value.copy() for var in self.kernel.vars() ]
                current_warping_vars = [ var.value.copy() for var in self.warping_funcs.vars() ]


        return E

    # ------------------------------------------------------------------
    # Newton-CG optimizer for the kernel lengthscales and warps
    # ------------------------------------------------------------------
    def _build_newton(self):
        """
        Compiled energy / gradient / Hessian-vector product as pure functions of a flat vector of
        the trainable kernel and warp parameters (warp scales stay fixed, as in the Adam path).
        Every other variable the energy reads is passed in explicitly, and the variables are
        restored after each trace, so nothing is baked in as a constant or leaked from a trace.
        """
        train_vc = objax.VarCollection(
            (name, var) for name, var in (self.kernel.vars() + self.warping_funcs.warp_vars()).items()
            if isinstance(var, objax.TrainVar))
        train_ids = {id(var) for var in train_vc.values()}
        other_vc = objax.VarCollection(
            (name, var) for name, var in (self.kernel.vars() + self.warping_funcs.vars()).items()
            if id(var) not in train_ids)

        _, unravel = ravel_pytree(train_vc.tensors())

        def energy_fn(theta, other, pseudo_observations, pseudo_covariance):
            original_train, original_other = train_vc.tensors(), other_vc.tensors()
            train_vc.assign(unravel(theta))
            other_vc.assign(other)
            energy = self.energy(pseudo_observations, pseudo_covariance)
            train_vc.assign(original_train)
            other_vc.assign(original_other)
            return energy

        grad_fn = jax.grad(energy_fn)

        def hvp_fn(theta, v, other, pseudo_observations, pseudo_covariance):
            return jax.jvp(lambda t: grad_fn(t, other, pseudo_observations, pseudo_covariance), (theta,), (v,))[1]

        # mask that zeroes the reference trial's warp entries (held fixed, like restore_reference)
        warp_ids = {id(var) for var in self.warping_funcs.warp_vars().values()}
        def reference_mask(reference_index):
            masks = [ jnp.ones_like(var.value).at[reference_index].set(0.) if id(var) in warp_ids
                      else jnp.ones_like(var.value) for var in train_vc.values() ]
            return ravel_pytree(masks)[0]

        self._newton = dict(
            train_vc=train_vc, other_vc=other_vc, unravel=unravel, reference_mask=reference_mask,
            energy=jax.jit(energy_fn), value_and_grad=jax.jit(jax.value_and_grad(energy_fn)), hvp=jax.jit(hvp_fn))

    def optimize_hyperparameters_using_newton_method(self, pseudo_observations, pseudo_covariance, n_iter=1,
                                                     cg_maxiter=20, max_backtracks=30):
        """
        Truncated Newton-CG (Nocedal & Wright, Algorithm 7.1) on the kernel lengthscales and warps.
        CG on the exact Hessian stops at the first direction of negative curvature and keeps the
        partial solution, so the step is always a descent direction (the first CG iterate is steepest
        descent); an Armijo backtracking line search then picks the step length.
        """
        if self._newton is None:
            self._build_newton()
        nt = self._newton
        self.warping_funcs.randomize_reference()  # as the Adam warp/joint steps do
        po, pc = jnp.asarray(pseudo_observations), jnp.asarray(pseudo_covariance)
        other = nt['other_vc'].tensors()
        mask = nt['reference_mask'](self.warping_funcs.reference_index)
        theta = ravel_pytree(nt['train_vc'].tensors())[0]

        energy = None
        for _ in range(n_iter):
            energy, g = nt['value_and_grad'](theta, other, po, pc)
            g = g * mask
            g_norm = jnp.linalg.norm(g)
            if g_norm == 0:
                break

            # truncated CG for H p = -g
            tol = jnp.minimum(0.5, jnp.sqrt(g_norm)) * g_norm
            z, r, d = jnp.zeros_like(g), g, -g
            p = -g
            for j in range(cg_maxiter):
                Hd = nt['hvp'](theta, d, other, po, pc) * mask
                dHd = d @ Hd
                if dHd <= 0:  # negative curvature: keep the CG iterate so far (steepest descent if none)
                    p = -g if j == 0 else z
                    break
                alpha = (r @ r) / dHd
                z = z + alpha * d
                r_new = r + alpha * Hd
                p = z
                if jnp.linalg.norm(r_new) < tol:
                    break
                d = -r_new + ((r_new @ r_new) / (r @ r)) * d
                r = r_new

            # Armijo backtracking line search
            slope = g @ p
            eta = 1.0
            for _ in range(max_backtracks):
                new_energy = nt['energy'](theta + eta * p, other, po, pc)
                if new_energy <= energy + 1e-4 * eta * slope:
                    break
                eta *= 0.5
            else:
                break  # no acceptable step

            theta = theta + eta * p
            energy = new_energy

        nt['train_vc'].assign(nt['unravel'](theta))
        return energy



class BatchGPPriors(SmoothGPPriors):
    """
    Batch (dense) counterpart of SmoothGPPriors. Same model -- the same kernel,
    warping functions, pseudo-observations and hyperparameter optimization --
    but the temporal-factor posterior and the log marginal likelihood come from
    an exact joint GP over all T*K warped time points and all tensor_rank
    components, instead of the Kalman filter/RTS smoother over the sorted
    points. The R x R coupling in the pseudo-observation noise is kept, so the
    result is identical to the state-space path.

    Cost is O((T*K*tensor_rank)^3): a reference for validating the Kalman path
    on small data, not meant for the full datasets.
    """

    def __init__(self, T, K, tensor_rank, jitter=1e-8, **kwargs):
        n_joint = T * K * tensor_rank
        if n_joint > 10000:
            warn(f'BatchGPPriors: dense GP over T*K*rank = {n_joint} points -- this will be slow and memory hungry', stacklevel=2)

        self.jitter = jitter
        super().__init__(T, K, tensor_rank, **kwargs)

    def _batch_terms(self, pseudo_observations, pseudo_covariance):
        # unsorted warped times, ordered t_11, t_12, ..., t_TK (same as the pseudo observations)
        warped_ts, _, _, _ = self.warp_inputs()
        X = warped_ts[:, None]
        N, R = pseudo_covariance.shape[:2]

        # prior covariance -- (N R) x (N R), point-major / component-minor
        Kf = self.kernel.K(X, X)

        # pseudo-observation noise -- block diagonal with one R x R block per point
        S = jnp.einsum('nm,nij->nimj', jnp.eye(N), pseudo_covariance).reshape(N * R, N * R)

        L = jnp.linalg.cholesky(Kf + S + self.jitter * jnp.eye(N * R))
        y = pseudo_observations.reshape(-1)

        return X, Kf, L, y

    def log_marginal_likelihood(self, pseudo_observations, pseudo_covariance):
        _, _, L, y = self._batch_terms(pseudo_observations, pseudo_covariance)
        alpha = jax.scipy.linalg.cho_solve((L, True), y)

        return -0.5 * y @ alpha - jnp.sum(jnp.log(jnp.diag(L))) - 0.5 * y.shape[0] * jnp.log(2 * jnp.pi)

    def filter_and_smooth(self, pseudo_observations, pseudo_covariance):
        _, Kf, L, y = self._batch_terms(pseudo_observations, pseudo_covariance)
        N, R = pseudo_covariance.shape[:2]
        idx = jnp.arange(N)

        alpha = jax.scipy.linalg.cho_solve((L, True), y)
        s_mean = (Kf @ alpha).reshape(N, R, 1)

        # posterior covariance Kf - V^T V -- only the R x R diagonal blocks are needed
        V = jax.scipy.linalg.solve_triangular(L, Kf, lower=True).reshape(N * R, N, R)
        prior_blocks = Kf.reshape(N, R, N, R)[idx, :, idx, :]
        s_cov = prior_blocks - jnp.einsum('mna,mnb->nab', V, V)

        # no smoother gains in the batch formulation
        return s_mean, s_cov, None

