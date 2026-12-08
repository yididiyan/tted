import numpy as np
from vbgcp.components import FitParams, VBGCPPriors, VBGCPPosteriors, SmoothGPPriors, BatchGPPriors
from vbgcp.utils import cp_to_tensor, get_AAt, pg_lap1, pg_lap2
from scipy.special import gammaln, psi, logsumexp
import scipy.optimize
from scipy.stats import nbinom, binom

import vbgcp._variational_updates


class VBGCPTensor(vbgcp._variational_updates.Mixin):
    def __init__(self, tensor_shape, tensor_rank, shape_param=None, fit_params=None, priors=None, posteriors=None,
                 likelihood='negative_binomial', n_trials=1):
        """
        Bayesian tensor CP decomposition of count data.
        Inference via approx. Variational Inference and Polya-Gamma augmentation.
        For a complete description, see Soulat et al. (2021).

        :param tensor_shape: Dimensions of the problem
        :param tensor_rank: Assumed rank of the decomposed tensor
        :param shape_param: Float, NB dispersion r (ignored for binomial likelihood)
        :param fit_params: FITParams, Variational Inference Parameters
        :param priors: VBGCPPriors, Priors for the model variables
        :param posteriors: VBGCPPosteriors, Current posterior estimates
        :param likelihood: 'negative_binomial' or 'binomial'
        :param n_trials: Number of trials n for binomial likelihood (scalar or broadcastable array)
        """
        # Dimensions of the problem
        self.rank = tensor_rank
        self.shape = list(tensor_shape)

        if fit_params is None:
            fit_params = FitParams(tensor_shape, tensor_rank)

        if priors is None:
            priors = VBGCPPriors(fit_params)

        if posteriors is None:
            posteriors = VBGCPPosteriors(fit_params)

        if not(shape_param is None):
            shape_param = float(shape_param)

        if likelihood not in ('negative_binomial', 'binomial'):
            raise ValueError(f"likelihood must be 'negative_binomial' or 'binomial', got '{likelihood}'")

        self.gp_priors = None

        # Model
        self.priors = priors
        self.posteriors = posteriors
        self.fit_params = fit_params
        self.shape_param = shape_param
        self.likelihood = likelihood
        self.n_trials = n_trials

    @property
    def smooth(self):
        """ Check if GP is enabled """
        return self.gp_priors is not None
    
    def _init_inference(self, observed_tensor):
        """ Initialize Tensor Decomposition and Variational Inference Parameters """

        # TODO: implement sparse block structure detection

        # Check Priors and Posteriors shapes
        self.priors.check_priors(self.fit_params)
        self.posteriors.check_posteriors(self.fit_params)

        # Init Shape Param
        if self.shape_param is None:
            # self.shape_param = 100
            if not (np.all(self.fit_params.observed_data == 1)):
                self.shape_param = np.mean(observed_tensor[np.where(self.fit_params.observed_data)])
            else:
                self.shape_param = np.mean(observed_tensor)

        # Fasten element wise operations
        if np.all(self.fit_params.observed_data) == 1:
            self.observed_data = 1

        # Init 1st and 2nd moments of reconstructed tensor
        factors_mean = self.posteriors.factors_mean
        factors_variance = self.posteriors.factors_variance

        # 1st moment of reconstructed tensor <[|..|]>
        self.posteriors.tensor_m1 = cp_to_tensor(factors_mean)

        # 2nd moment of reconstructed tensor <[|..|]**2>
        self.posteriors.tensor_m2 = cp_to_tensor(get_AAt(factors_mean, factors_variance))

    def variational_inference(self, observed_tensor, callback=None):
        """ Variational Expectation Maximization  """
        self._init_inference(observed_tensor)

        # Log every disppct batches.
        disppct = self.fit_params.disppct
        ite_max = self.fit_params.ite_max
        precn = np.floor(1 + np.log10(ite_max)).astype(int)

        self.loss_tot = []
        self.shape_param_tot = []

        for ite in range(ite_max):

            # Variational Expectation Update: Latent U
            self._update_latent(observed_tensor)

            # Variational Expectation Update: CP factors [|A1,..,AD|]
            if np.any(self.fit_params.fit_factors_dim):
                self._update_factors(observed_tensor)

            # Variational Expectation Update: Offset  V
            if np.any(self.fit_params.fit_offset_dim):
                self._update_offset(observed_tensor)

            # Variational Expectation Update: Precision for ARD
            if np.any(self.fit_params.shared_precision_dim):
                self._update_precision_shared_ard(observed_tensor)

            # Variational Expectation Update: Precision with mode (neuron) groups
            if not(self.fit_params.shared_precision_mode is None):
                self._update_precision_shared_mode(observed_tensor)

            # Variational Maximization Update: Shape parameter E
            if self.fit_params.fit_shape_param:
                self._update_shape_param(observed_tensor)

            if callback is not None:
                callback(self, ite)
                
            # Print Loss
            if ite % disppct == 0:
                if len(self.loss_tot) > 0:
                    loss = self.loss_tot[-1]
                    shape = self.shape_param_tot[-1]
                    print("Iterations: %s / %d | loss =   %.4f | shape =   %.4f" %
                        (str(ite).zfill(precn), ite_max, loss, shape))
                else:
                    print("Iterations: %s / %d " %
                        (str(ite).zfill(precn), ite_max))


    def _update_shape_param(self, observed_tensor):
        """Variational Maximization Step"""
        # Update method
        shape_update = self.fit_params.shape_update

        # Dear with missing entries
        observed_data = self.fit_params.observed_data
        if not np.all(observed_data == 1):
            observed_id = np.where(observed_data)
        else:
            observed_id = np.where(np.ones(self.shape))

        if shape_update == 'MM-G':

            batch_size = len(observed_id[0])

            # Observed_data
            observed_tensor_reduced = np.expand_dims(observed_tensor[observed_id], axis=1)

            # 1st and 2nd moment of low rank tensor
            tensor_m1 = np.expand_dims(self.posteriors.tensor_m1[observed_id], axis=1)
            tensor_m2 = np.expand_dims(self.posteriors.tensor_m2[observed_id], axis=1)

            # 1st and 2nd moment of offset
            offset_m1 = self.posteriors.offset_mean
            offset_m2 = self.posteriors.offset_mean**2 + self.posteriors.offset_variance

            offset_m1 = np.expand_dims(offset_m1[observed_id], axis=1)
            offset_m2 = np.expand_dims(offset_m2[observed_id], axis=1)

            # PG params
            shape_old = self.shape_param
            omega = np.sqrt(tensor_m2 + offset_m2 + 2*tensor_m1*offset_m1)

            # Moment match PG(1, Om) with Gamma(alpha0,beta0)
            alpha_0 = pg_lap1(omega + 1e-16)**2 / pg_lap2(omega + 1e-16)  # mean^2 / variance of PG(1, omega)

            # shape-independent parts, computed once: the linear coefficient, and gammaln(y + shape) grouped by count value
            linear = np.sum(alpha_0 * psi(alpha_0*(observed_tensor_reduced + shape_old))
                            - np.log(2) - 0.5 * (tensor_m1 + offset_m1) - np.log(np.cosh(omega/2)))
            counts, n_counts = np.unique(observed_tensor_reduced, return_counts=True)

            def minus_free_energy(shape_test):
                shape_test = np.atleast_1d(shape_test)
                FE = (n_counts @ gammaln(counts[:, None] + shape_test)
                      - batch_size * gammaln(shape_test)
                      - np.sum(gammaln(alpha_0*(observed_tensor_reduced + shape_test)), axis=0)
                      + shape_test * linear)
                return -FE
            # TODO: zeros the derivative of FE using psi function instead. (Faster)

            # Maximize shape dependent free energy
            shape_new = scipy.optimize.fmin(func=minus_free_energy, x0=shape_old, disp=False)

            loss_old = minus_free_energy(shape_old)
            loss_new = minus_free_energy(shape_new)

            if loss_old < loss_new:
                print('Shape optimization likely failed, continue with previous value')
                shape_new = shape_old
                loss_new = loss_old

            # Constant (wrt. shape) part of Free Energy (ELBO)
            minus_free_energy_0 = np.sum(
                - observed_tensor_reduced*(0.5*(tensor_m1 + offset_m1) - np.log(np.cosh(0.5*omega)))
                + shape_old*alpha_0*psi(alpha_0*(observed_tensor_reduced+shape_old))
                - gammaln(alpha_0*(observed_tensor_reduced+shape_old)))

            minus_free_energy_kl = self._kl_factors() \
                                   + self._kl_offset() \
                                   + self._kl_precision_shared() \
                                   + self._kl_precision_mode()

            loss_final = loss_new[0] + minus_free_energy_0 + minus_free_energy_kl

            self.shape_param = shape_new
            self.loss_tot.append(loss_final)
            self.shape_param_tot.append(shape_new[0])

        else:
            raise NameError('Shape Update Not Implemented')

        return

    def _kl_factors(self):
        """KL Divergences involving Gaussian distributed rows of the factors"""

        KL = 0.0

        if any(self.fit_params.fit_factors_dim):

            factors_posterior_mean = self.posteriors.factors_mean
            factors_posterior_variance = self.posteriors.factors_variance
            factors_priors_precision = self.priors.factors_precision

            tensor_rank = self.rank

            for dim_ext in np.arange(len(self.shape)):
                for dim_int in np.arange(self.shape[dim_ext]):
                    m = factors_posterior_mean[dim_ext][dim_int, :]
                    v = np.reshape(factors_posterior_variance[dim_ext][dim_int, :], (tensor_rank, tensor_rank))
                    p = np.reshape(factors_priors_precision[dim_ext][dim_int, :], (tensor_rank, tensor_rank))

                    ds = p @ v

                    KL += 0.5 * np.trace(ds) \
                          - np.log(np.linalg.det(ds)) \
                          - np.squeeze(np.expand_dims(m, axis=0) @ p @ np.expand_dims(m, axis=1)) \
                          - tensor_rank

        return KL


    def _kl_offset(self):
        """KL Divergences involving Gaussian distributed constrained offset"""

        if self.fit_params.fit_offset:
            to_keep = np.where(self.fit_params.fit_offset_dim)[0]
            to_remo = np.where(1-np.array(self.fit_params.fit_offset_dim))[0]

            new_order = tuple(np.concatenate((to_keep, to_remo)))
            new_length = np.prod([self.shape[i] for i in to_keep])

            means = np.reshape(np.transpose(self.posteriors.offset_mean, new_order), (-1))[:new_length]
            varis = np.reshape(np.transpose(self.posteriors.offset_variance, new_order), (-1))[:new_length]
            preci = np.reshape(self.priors.offset_precision, (-1))

            KL = np.sum(0.5 * varis *preci - np.log(varis*preci) - means**2*preci -1)

        else:
            KL = 0

        return KL




    def _kl_precision_mode(self):
        """KL Divergences involving Gamma distributed precision priors"""
        if not(self.fit_params.shared_precision_mode is None):

            a_posterior = self.posteriors.a_mode
            b_posterior = self.posteriors.b_mode

            a_prior = self.priors.a_mode
            b_prior = self.priors.b_mode

            KL = np.sum(_kl_gamma(a_posterior, a_prior, b_posterior, b_prior))

        else:
            KL = 0

        return KL

    def _kl_precision_shared(self):
        """KL Divergences involving Gamma distributed precision priors"""
        if any(self.fit_params.shared_precision_dim):
            a_posterior = self.posteriors.a_shared
            b_posterior = self.posteriors.b_shared

            a_prior = self.priors.a_shared * np.ones(len(a_posterior))
            b_prior = self.priors.b_shared * np.ones(len(a_posterior))

            KL = np.sum(_kl_gamma(a_posterior, a_prior, b_posterior, b_prior))

        else:
            KL = 0

        return KL

    def compute_loglikelihood(self, observed_tensor, mask=None):
        """ Plug-in log-likelihood: evaluated at the posterior mean of each cell's logit (see
        compute_log_predictive_density for the version that accounts for posterior uncertainty) """
        tensor_mean = self.posteriors.tensor_m1 + self.posteriors.offset_mean
        prob = 1 / (1 + np.exp(-tensor_mean))

        if mask is not None:
            observed_tensor = observed_tensor[mask]
            prob = prob[mask]

        if self.likelihood == 'binomial':
            return binom.logpmf(observed_tensor, self.n_trials, prob).mean()
        return nbinom.logpmf(observed_tensor, self.shape_param, 1 - prob).mean()

    def compute_log_predictive_density(self, observed_tensor, mask=None, n_quadrature=20, chunk_size=500_000):
        """
        Mean log predictive density, log p(y) = log E_q[p(y | psi)], which accounts for the posterior
        uncertainty in each cell's logit psi (compute_loglikelihood plugs in E_q[psi] instead).

        Per cell, psi = low-rank term + offset is approximated by a Gaussian with its exact posterior mean
        and variance under q: mean tensor_m1 + offset_mean, variance (tensor_m2 - tensor_m1^2) + offset_variance
        (mean-field: the offset is independent of the factors). The 1-d integral over psi is done by
        Gauss-Hermite quadrature, in log space.
        """
        mean = self.posteriors.tensor_m1 + self.posteriors.offset_mean
        var = np.maximum(self.posteriors.tensor_m2 - self.posteriors.tensor_m1 ** 2, 0) + self.posteriors.offset_variance

        if mask is not None:
            observed_tensor, mean, var = observed_tensor[mask], mean[mask], var[mask]
        y, mean, sd = np.ravel(observed_tensor), np.ravel(mean), np.sqrt(np.ravel(var))

        # E[f(psi)] for psi ~ N(m, s^2) = sum_i w_i f(m + sqrt(2) s x_i) / sqrt(pi)
        nodes, weights = np.polynomial.hermite.hermgauss(n_quadrature)
        log_w = np.log(weights) - 0.5 * np.log(np.pi)

        total = 0.
        for start in range(0, y.size, chunk_size):
            sl = slice(start, start + chunk_size)
            psi_q = mean[sl, None] + np.sqrt(2.) * sd[sl, None] * nodes[None, :]
            log_lik = _count_logpmf_logit(y[sl, None], psi_q, self.likelihood, self.shape_param, self.n_trials)
            total += logsumexp(log_lik + log_w[None, :], axis=1).sum()
        return total / y.size if y.size else np.nan  # no cells (e.g. no test set with --observed_pct 1.0): NaN like the other metrics


def _log_sigmoid(x):
    """log(1 / (1 + exp(-x))), finite for any x"""
    return -np.logaddexp(0., -x)


def _count_logpmf_logit(y, psi, likelihood, shape, n_trials):
    """
    log p(y | psi) from the logit psi, finite for any psi. Same values as scipy's nbinom.logpmf(y, shape, 1 - sigmoid(psi))
    and binom.logpmf(y, n_trials, sigmoid(psi)), which return NaN once 1 - sigmoid(psi) rounds to 0 (psi >= ~36.7).
    """
    if likelihood == 'binomial':
        return (gammaln(n_trials + 1) - gammaln(y + 1) - gammaln(n_trials - y + 1)
                + y * _log_sigmoid(psi) + (n_trials - y) * _log_sigmoid(-psi))
    return gammaln(y + shape) - gammaln(shape) - gammaln(y + 1) + shape * _log_sigmoid(-psi) + y * _log_sigmoid(psi)


def _kl_gamma(alpha1, alpha2, beta1, beta2):
    """" KL divergence of Gamma distributions """

    alpha1 = np.reshape(alpha1, (-1))
    alpha2 = np.reshape(alpha2, (-1))
    beta1 = np.reshape(beta1, (-1))
    beta2 = np.reshape(beta2, (-1))

    k1 = (alpha1 - alpha2) * psi(alpha1)
    k2 = gammaln(alpha2) - gammaln(alpha1)
    k3 = alpha2 * (np.log(beta1) - np.log(beta2))
    k4 = alpha1 * (beta2 - beta1) / beta1

    return k1 + k2 + k3 + k4





class TimeWarpedVBGCPTensor(VBGCPTensor):
    def __init__(self,
                 tensor_shape,
                 tensor_rank,
                 shape_param=None,
                 fit_params=None,
                 priors=None,
                 posteriors=None,
                 warping_func_type='kumaraswamy',
                 warping_scale_a=0.2,
                 warping_scale_b=0.2,
                 trainable_warping_functions=True,
                 include_warping_penalty=False,
                 init_warping_a=None,
                 init_warping_b=None,
                 reference_index=0,
                 fix_reference_index=True,
                 gp_inference='kalman',
                 likelihood='negative_binomial',
                 n_trials=1,
                 max_shift=0.2):
        """
        Time Warped Bayesian tensor CP decomposition of count data with time warping.
        Inference via approx. Variational Inference and Polya-Gamma augmentation.
        For a complete description, see Soulat et al. (2021).
        """
        super().__init__(tensor_shape, tensor_rank, shape_param, fit_params, priors, posteriors,
                         likelihood=likelihood, n_trials=n_trials)
        # Additional initialization for time warping can be added here

        # todo: make this required 
        if getattr(fit_params, "time_index", None) is None or getattr(fit_params, "trial_index", None) is None:
            raise ValueError("fit_params must have time_index and trial_index attributes for TimeWarpedVBGCPTensor")
        
        # construct the GP kernels with hyperparameters for temporal factors 
        T, K = self.shape[fit_params.time_index], self.shape[fit_params.trial_index]
        # 'kalman': state-space filtering/smoothing; 'batch': exact dense GP (small-data reference)
        if gp_inference == 'kalman':
            gp_priors_class = SmoothGPPriors
        elif gp_inference == 'batch':
            gp_priors_class = BatchGPPriors
        else:
            raise ValueError(f"Unsupported gp_inference '{gp_inference}' -- expected 'kalman' or 'batch'")
        self.gp_priors = gp_priors_class(
            T, K, 
            tensor_rank, 
            warping_func_type=warping_func_type,
            warping_scale_a=warping_scale_a,
            warping_scale_b=warping_scale_b,
            trainable_warping_functions=trainable_warping_functions,
            init_warping_a=init_warping_a,
            init_warping_b=init_warping_b,
            include_penalty=include_warping_penalty,
            reference_index=reference_index,
            fix_reference_index=fix_reference_index,
            max_shift=max_shift,
            )


    def _init_inference(self, observed_tensor):
        """ Initialize Tensor Decomposition and Variational Inference Parameters """

        trial = self.fit_params.trial_index
        if not self.fit_params.fit_factors_dim[trial]:  # trial factor not fitted (staged start): exactly 1
            self.posteriors.factors_mean[trial] = np.ones_like(self.posteriors.factors_mean[trial])
            self.posteriors.factors_variance[trial] = np.zeros_like(self.posteriors.factors_variance[trial])

        super()._init_inference(observed_tensor)


        # expand the factor posteriors for time factors along the trial dimension
        self.posteriors.factors_mean[self.fit_params.time_index] = self.posteriors.factors_mean[self.fit_params.time_index][:, None, :] * np.ones((1, self.shape[self.fit_params.trial_index], 1))
        self.posteriors.factors_variance[self.fit_params.time_index] = self.posteriors.factors_variance[self.fit_params.time_index][:, None, :] * np.ones((1, self.shape[self.fit_params.trial_index], 1))
    

    def _kl_temporal_factors(self):
        # TODO: implement KL divergence for temporal factors with GP prior
        return 0.0 

    def _kl_factors(self):
        """KL Divergences involving Gaussian distributed rows of the factors"""

        KL = 0.0

        if any(self.fit_params.fit_factors_dim):

            factors_posterior_mean = self.posteriors.factors_mean
            factors_posterior_variance = self.posteriors.factors_variance
            factors_priors_precision = self.priors.factors_precision

            tensor_rank = self.rank

            for dim_ext in np.arange(len(self.shape)):
                if dim_ext != self.fit_params.time_index and self.fit_params.fit_factors_dim[dim_ext]:  # fixed factor: no KL
                    for dim_int in np.arange(self.shape[dim_ext]):
                        m = factors_posterior_mean[dim_ext][dim_int, :]
                        v = np.reshape(factors_posterior_variance[dim_ext][dim_int, :], (tensor_rank, tensor_rank))
                        p = np.reshape(factors_priors_precision[dim_ext][dim_int, :], (tensor_rank, tensor_rank))

                        ds = p @ v

                        KL += 0.5 * np.trace(ds) \
                            - np.log(np.linalg.det(ds)) \
                            - np.squeeze(np.expand_dims(m, axis=0) @ p @ np.expand_dims(m, axis=1)) \
                            - tensor_rank

        return KL + self._kl_temporal_factors()



  
""""
Evaluation Metrics
"""

def variance_explained(X, X_est, mask=None):
    if mask is not None:
        X = X[mask].ravel()
        X_est = X_est[mask].ravel()
    else:
        X = X.ravel()
        X_est = X_est.ravel()
    
    X_mean = np.mean(X)
    ss_res = np.sum((X - X_est)**2)
    ss_tot = np.sum((X - X_mean)**2)
    

    return 1 - (ss_res / ss_tot)


def deviance_explained(X, X_est, mask=None):
    # Poisson deviance explained
    X = X.astype(float)
    X_est = X_est.astype(float)

    if mask is not None:
        X = X[mask].ravel()
        X_est = X_est[mask].ravel()
    else:
        X = X.ravel()
        X_est = X_est.ravel()

    

    # avoid zero encounter in log
    eps = 1e-10 # clip threshold
    X = np.clip(X, eps, None)
    X_est = np.clip(X_est, eps, None)
    X_mean = np.clip(np.mean(X), eps, None)


    deviance_model = 2 * np.sum(X * np.log(X / X_est) - (X - X_est))
    deviance_null = 2 * np.sum(X * np.log(X / X_mean) - (X - X_mean))
    

    return 1 - (deviance_model / deviance_null)