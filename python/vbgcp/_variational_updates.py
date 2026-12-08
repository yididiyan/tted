import numpy as np
from scipy.special import digamma, polygamma
from vbgcp.utils import get_AAt, get_AAt_modified, khatri_rao_3D, khatri_rao_AB_modified, unfold, khatri_rao, fold, compact_to_full_offset



class Mixin:
    """Variational Expectation Steps / Updates"""

    def _kappa(self, observed_tensor):
        """Polya-Gamma pseudo-sufficient statistic κ.

        NB:       κ = (y - r) / 2
        Binomial: κ = y - n / 2
        """
        if getattr(self, 'likelihood', 'negative_binomial') == 'binomial':
            return observed_tensor - self.n_trials / 2
        return (observed_tensor - self.shape_param) / 2

    def _update_factors(self, observed_tensor):
        if self.smooth:
            return self._update_factors_with_smooth_priors(observed_tensor)
        # TODO: implement block-sparse update

        # Grasp Variational Distributions
        latent = self.posteriors.latent_mean
        offset = self.posteriors.offset_mean

        # Current Factors Posteriors
        factors_posterior_mean = self.posteriors.factors_mean
        factors_posterior_variance = self.posteriors.factors_variance

        # Current Factors Priors
        factors_prior_mean = self.priors.factors_mean
        factors_prior_precision = self.priors.factors_precision

        # Dimensions to be updated
        fit_factors_dim = self.fit_params.fit_factors_dim

        # Dimensions of the problem
        tensor_rank = self.rank
        tensor_shape = self.shape

        # Diagonal Elements for Precision
        diag_id = np.arange(tensor_rank)*(tensor_rank+1)

        # Deal with missing data
        observed_data = self.fit_params.observed_data


        for dim_ext in np.arange(len(tensor_shape)):
            if fit_factors_dim[dim_ext]:
                # Loop on dimensions: n-th Unfoldings

                Z = (self._kappa(observed_tensor) - offset * latent) * observed_data
                Zn = unfold(Z, dim_ext)
                Un = unfold(latent, dim_ext)
                Bn = khatri_rao(factors_posterior_mean,
                                reverse=True, skip=[dim_ext])
                BBn = khatri_rao(get_AAt(factors_posterior_mean, factors_posterior_variance),
                                reverse=True, skip=[dim_ext])

                # Priors
                prior_mean = factors_prior_mean[dim_ext]
                prior_precision = factors_prior_precision[dim_ext]

                # <B'UB>
                BUB = Un @ BBn

                # <B'><U><Z>
                BUZ = Zn @ Bn

                # Temporary Update (precisions are diag)
                posterior_precision = prior_precision + BUB
                posterior_mean_tmp = BUZ + prior_precision[:, diag_id] * prior_mean

                # Invert Precision and Update mean
                for dim_int in np.arange(tensor_shape[dim_ext]):
                    # TODO: faster // loop on GPU
                    posterior_variance_i = np.linalg.inv(np.reshape(posterior_precision[dim_int, :],
                                                                    (tensor_rank, tensor_rank)))
                    posterior_mean_i = posterior_variance_i @ posterior_mean_tmp[dim_int, :]
                    posterior_variance_i = np.reshape(posterior_variance_i, (-1))

                    factors_posterior_mean[dim_ext][dim_int, :] = posterior_mean_i
                    factors_posterior_variance[dim_ext][dim_int, :] = posterior_variance_i
                

        # Use last unfolding to get <tensor> and <tensor^2>
        # TODO add tests for this !
        
        tensor_m1 = fold(factors_posterior_mean[dim_ext] @ np.transpose(Bn), dim_ext, tensor_shape)
        tensor_m2_tmp = np.kron(np.ones((1, tensor_rank)), factors_posterior_mean[dim_ext]) * \
            np.repeat(factors_posterior_mean[dim_ext], tensor_rank, axis=1)
        tensor_m2 = fold((tensor_m2_tmp + factors_posterior_variance[dim_ext]) @ np.transpose(BBn),
                        dim_ext, tensor_shape)

        # Save Posteriors
        self.posteriors.factors_mean = factors_posterior_mean
        self.posteriors.factors_variance = factors_posterior_variance

        # Save tensor moments
        self.posteriors.tensor_m1 = tensor_m1
        self.posteriors.tensor_m2 = tensor_m2


    def _update_factors_with_smooth_priors(self, observed_tensor):
        """
        Update the variational factors when there is a smooth temporal factor with coupling between trials.
        
        """
        # Grasp Variational Distributions
        latent = self.posteriors.latent_mean
        offset = self.posteriors.offset_mean

        # Current Factors Posteriors
        factors_posterior_mean = self.posteriors.factors_mean
        factors_posterior_variance = self.posteriors.factors_variance

        # Current Factors Priors
        factors_prior_mean = self.priors.factors_mean
        factors_prior_precision = self.priors.factors_precision

        # Dimensions to be updated
        fit_factors_dim = self.fit_params.fit_factors_dim

        # Dimensions of the problem
        tensor_rank = self.rank
        tensor_shape = self.shape

        # Diagonal Elements for Precision
        diag_id = np.arange(tensor_rank)*(tensor_rank+1)

        # Deal with missing data
        observed_data = self.fit_params.observed_data


        # resolve time and trial index
        time_index = getattr(self.fit_params, 'time_index', None)
        trial_index = getattr(self.fit_params, 'trial_index', None)

        assert time_index is not None, "time_index must be specified for smooth updates"
        assert trial_index is not None, "trial_index must be specified for smooth updates"
        assert len(tensor_shape) > 2, "Updates are only implemented for tensors with more than 2 modes"


        # jitter for matrix inversion stability
        jitter = np.eye(tensor_rank)[None, ...] * 1e-5


        self.trial_temporal_pseudo_observation = None
        self.trial_temporal_pseudo_cov = None

        for dim_ext in np.arange(len(tensor_shape)):
            if fit_factors_dim[dim_ext]:
                # Loop on dimensions: n-th Unfoldings

                Z = (self._kappa(observed_tensor) - offset * latent) * observed_data

                if dim_ext not in [time_index, trial_index]:
                    Zn = np.moveaxis(Z, [dim_ext, time_index, trial_index], [0,1,2]).reshape(self.shape[dim_ext], -1)
                    Un = np.moveaxis(latent, [dim_ext, time_index, trial_index], [0,1,2]).reshape(self.shape[dim_ext], -1)


                    # get the product of the m and (m^2 + var) for all factors except dim_ext(current mode), time and trial
                    
                    Bn_, BBn_ = self._compute_factor_expectations_with_exclusions(factors_posterior_mean, factors_posterior_variance, [dim_ext,time_index, trial_index], tensor_rank)

                    # get the product of the m and (m^2 + var) for all time and trial factors
                    Bn_time_trial, BBn_time_trial = self._compute_time_trial_factor_expectations(factors_posterior_mean, factors_posterior_variance, time_index, trial_index, tensor_rank)
                    
                    # KR product including time and trial factors
                    Bn = np.einsum('tkr,...r->tk...r', Bn_time_trial, Bn_).reshape(-1, tensor_rank)
                    BBn = np.einsum('tkr,...r->tk...r', BBn_time_trial, BBn_,).reshape(-1, tensor_rank **2)

                    # Priors
                    prior_mean = factors_prior_mean[dim_ext]
                    prior_precision = factors_prior_precision[dim_ext]

                    # <B'UB>
                    BUB = Un @ BBn

                    # <B'><U><Z>
                    BUZ = Zn @ Bn

                    # Temporary Update (precisions are diag)
                    posterior_precision = prior_precision + BUB
                    posterior_mean_tmp = BUZ + prior_precision[:, diag_id] * prior_mean


                    # Invert Precision and Update mean
                    posterior_variance = np.linalg.inv(posterior_precision.reshape(-1, tensor_rank, tensor_rank) + jitter )
                    posterior_mean = np.einsum('xrz, xz -> xr', posterior_variance, posterior_mean_tmp)

                    posterior_variance = posterior_variance.reshape(posterior_variance.shape[0], -1)
                    factors_posterior_mean[dim_ext] = posterior_mean
                    factors_posterior_variance[dim_ext] = posterior_variance

                    
                elif dim_ext == time_index:
                    assert self.gp_priors.kernel is not None, "GP prior kernel must be specified for time dimension updates"
                    assert trial_index >=0, "trial_index must be specified for time dimension updates"

                    Zn = np.moveaxis(Z, [time_index, trial_index], [0,1]).reshape(self.shape[time_index], self.shape[trial_index], -1)
                    Un = np.moveaxis(latent, [time_index, trial_index], [0,1]).reshape(self.shape[time_index], self.shape[trial_index], -1)


                    Bn_, BBn_ = self._compute_factor_expectations_with_exclusions(factors_posterior_mean, factors_posterior_variance, [time_index, trial_index], tensor_rank)

                    Bn_trial = factors_posterior_mean[trial_index]
                    BBn_trial = get_AAt_modified([factors_posterior_mean[trial_index]], [factors_posterior_variance[trial_index]])[0]

                    # contract the other modes first (one matmul), then scale by the trial factor: no T x K x N x R^2 array
                    # reshape -- ordered by time, then trial
                    # t_11, t_12, ...., t21, t22, ... t_TK 
                    T_, K_ = Un.shape[:2]
                    BUB = ((Un.reshape(T_ * K_, -1) @ BBn_.reshape(-1, tensor_rank ** 2)).reshape(T_, K_, -1) * BBn_trial).reshape(-1, tensor_rank, tensor_rank)
                    BUZ = ((Zn.reshape(T_ * K_, -1) @ Bn_.reshape(-1, tensor_rank)).reshape(T_, K_, -1) * Bn_trial).reshape(-1, tensor_rank, 1)


                    pseudo_cov = np.linalg.inv(BUB + jitter)
                    pseudo_observation = pseudo_cov @ BUZ

                    s_mean, s_cov, gain = self.gp_priors.filter_and_smooth(pseudo_observation, pseudo_cov)
                    
                    # reshape back to T x K x rank
                    T, K = self.gp_priors.T, self.gp_priors.K
                    s_mean = np.array(s_mean.squeeze(-1)).reshape(T, K, tensor_rank)
                    s_cov = np.array(s_cov.reshape(T, K, tensor_rank ** 2))
                    
                    # filtering and smoothing + projection
                    factors_posterior_mean[dim_ext] =  s_mean # T x K x rank 
                    factors_posterior_variance[dim_ext] = s_cov # T x K x rank**2 

                    
                    # Save M-step optimization intermediate values 
                    self.trial_temporal_pseudo_observation = pseudo_observation
                    self.trial_temporal_pseudo_cov = pseudo_cov
                    

                elif dim_ext == trial_index:
                    # updating the trial component here 
                    # prep pseudo observations + noise covariances
                    # unfold Zn and Un along trial and time dimension
                    Zn = np.moveaxis(Z, [trial_index, time_index], [0,1]).reshape(self.shape[trial_index], self.shape[time_index], -1)
                    Un = np.moveaxis(latent, [trial_index, time_index], [0,1]).reshape(self.shape[trial_index], self.shape[time_index], -1)


                    Bn_, BBn_ = self._compute_factor_expectations_with_exclusions(factors_posterior_mean, factors_posterior_variance, [time_index, trial_index], tensor_rank)

                    Bn_time = factors_posterior_mean[time_index]
                    BBn_time = get_AAt_modified([factors_posterior_mean[time_index]], [factors_posterior_variance[time_index]])[0]


                    n_timesteps, n_trials, _ = Bn_time.shape

                    # contract the other modes first (one matmul), then sum over time against the time factor
                    BUB = np.einsum('ktz,tkz->kz', (Un.reshape(n_trials * n_timesteps, -1) @ BBn_.reshape(-1, tensor_rank ** 2)).reshape(n_trials, n_timesteps, -1), BBn_time)
                    BUZ = np.einsum('ktr,tkr->kr', (Zn.reshape(n_trials * n_timesteps, -1) @ Bn_.reshape(-1, tensor_rank)).reshape(n_trials, n_timesteps, -1), Bn_time)


                    prior_mean = factors_prior_mean[dim_ext]
                    prior_precision = factors_prior_precision[dim_ext]

                    posterior_precision = prior_precision + BUB
                    posterior_mean_tmp = BUZ + prior_precision[:, diag_id] * prior_mean

                    # Invert Precision and Update mean
                    posterior_variance = np.linalg.inv(posterior_precision.reshape(-1, tensor_rank, tensor_rank) + jitter )
                    posterior_mean = np.einsum('xrz, xz -> xr', posterior_variance, posterior_mean_tmp)

                    posterior_variance = posterior_variance.reshape(posterior_variance.shape[0], -1)
                    factors_posterior_mean[dim_ext] = posterior_mean
                    factors_posterior_variance[dim_ext] = posterior_variance

        # M-step optimization for the updating the hyperparameters of the trial-temporal GP prior
        # if self.trial_temporal_pseudo_observation is not None and self.trial_temporal_pseudo_cov is not None:
        #     self.gp_priors.optimize_hyperparameters(self.trial_temporal_pseudo_observation, self.trial_temporal_pseudo_cov)


        # TODO add tests for this !
        Bn_, BBn_ = self._compute_factor_expectations_with_exclusions(factors_posterior_mean, factors_posterior_variance, [time_index, trial_index], tensor_rank)

        Bn_time_trial, BBn_time_trial = self._compute_time_trial_factor_expectations(factors_posterior_mean, factors_posterior_variance, time_index, trial_index, tensor_rank)
        
        curr_axes = list(range(len(self.shape)))
        target_axes = [ s for s in range(len(self.shape)) if s not in [time_index, trial_index]] + [time_index, trial_index]
        
        tensor_m1 = np.moveaxis(
            np.einsum('...z,tkz->...tk', Bn_, Bn_time_trial), curr_axes, target_axes)
        tensor_m2 = np.moveaxis(
            np.einsum('...z,tkz->...tk', BBn_, BBn_time_trial), curr_axes, target_axes)
        

        assert tuple(self.shape)  == tensor_m1.shape, "tensor_m1 has incorrect shape after moveaxis"
        assert tuple(self.shape)  == tensor_m2.shape, "tensor_m2 has incorrect shape after moveaxis"
        

        # Save Posteriors
        self.posteriors.factors_mean = factors_posterior_mean
        self.posteriors.factors_variance = factors_posterior_variance

        # Save tensor moments
        self.posteriors.tensor_m1 = tensor_m1
        self.posteriors.tensor_m2 = tensor_m2

    def _compute_factor_expectations_with_exclusions(self, factors_posterior_mean, factors_posterior_variance, exclude_indices, tensor_rank):
        if len(exclude_indices) == len(self.shape):
            ## no remaining factor after exclusion
            tensor_rank = self.rank
            # return 1 x R, 1 x R^2 tensors to avoid errors in einsum
            return np.ones(self.rank)[None, :], np.ones(self.rank ** 2)[None, :]
        
        Bn = khatri_rao_3D(factors_posterior_mean,
                                    reverse=False, skip=exclude_indices)
        BBn = khatri_rao_3D(get_AAt_modified(factors_posterior_mean, factors_posterior_variance),
                                    reverse=False, skip=exclude_indices)



        # unfolding
        filtered_indices_shapes = np.delete(self.shape, exclude_indices)
        Bn = Bn.reshape(*filtered_indices_shapes, tensor_rank)
        BBn = BBn.reshape(*filtered_indices_shapes, tensor_rank**2)
        

        return Bn, BBn


    def _compute_time_trial_factor_expectations(self, factors_posterior_mean, factors_posterior_variance, time_index, trial_index, tensor_rank):

        time_factor_mean = factors_posterior_mean[time_index]
        time_factor_quad_mean = get_AAt_modified([factors_posterior_mean[time_index]], [factors_posterior_variance[time_index]])[0]

        trial_factor_mean = factors_posterior_mean[trial_index]
        trial_factor_quad_mean = get_AAt_modified([factors_posterior_mean[trial_index]], [factors_posterior_variance[trial_index]])[0]

        # time x trials x rank (rank**2 for quad case)
        Bn_time_trial  = np.einsum('tkr, kr -> tkr', time_factor_mean, trial_factor_mean)
        BBn_time_trial = np.einsum('tkr, kr -> tkr', time_factor_quad_mean, trial_factor_quad_mean)


        return Bn_time_trial, BBn_time_trial

    def _update_offset(self, observed_tensor):
        """Variational update of the offset tensor constrained along fit_offset_dim"""

        # Current estimates and posteriors
        tensor = self.posteriors.tensor_m1
        latent = self.posteriors.latent_mean

        # Priors
        offset_prior_mean = self.priors.offset_mean
        offset_prior_precision = self.priors.offset_precision

        # Problem dimensions
        tensor_shape = self.shape

        # Constrained Dimensions
        fit_offset_dim = self.fit_params.fit_offset_dim
        observed_data = self.fit_params.observed_data
        not_fit_offset_dim = np.where(1 - np.array(fit_offset_dim, dtype=bool))[0]

        # Auxiliary variables used in the augmented Gaussian Likelihood
        Ztmp = self._kappa(observed_tensor) - tensor * latent
        Ztmp = Ztmp * observed_data

        Usum = np.sum(latent, axis=tuple(not_fit_offset_dim))
        Zsum = np.sum(Ztmp, axis=tuple(not_fit_offset_dim)) / (Usum + 1e-16)

        # Update offset mean and variance using prior mean and precision (compact form)
        offset_posterior_variance = 1 / (Usum + offset_prior_precision + 1e-16)
        offset_posterior_mean = offset_posterior_variance * (Usum * Zsum + offset_prior_precision * offset_prior_mean)

        # Tile and reshape
        offset_posterior_variance = compact_to_full_offset(offset_posterior_variance, tensor_shape, fit_offset_dim)
        offset_posterior_mean = compact_to_full_offset(offset_posterior_mean, tensor_shape, fit_offset_dim)

        # Update posteriors
        self.posteriors.offset_mean = offset_posterior_mean
        self.posteriors.offset_variance = offset_posterior_variance

        return

    def _update_latent(self, observed_tensor):
        # TODO: if sparse observation, more efficient implementation with only observed data

        # omega = E[ψ²]^{1/2} where ψ = tensor + offset is the natural parameter
        omega = np.sqrt(
            self.posteriors.tensor_m2 + self.posteriors.offset_variance + self.posteriors.offset_mean ** 2 + 2 * self.posteriors.tensor_m1 * self.posteriors.offset_mean)

        # First PG parameter b:
        #   NB:       ω ~ PG(r + y, ψ)  →  b = shape_param + observed_tensor
        #   Binomial: ω ~ PG(n, ψ)      →  b = n_trials
        if getattr(self, 'likelihood', 'negative_binomial') == 'binomial':
            pg_b = self.n_trials
        else:
            pg_b = self.shape_param + observed_tensor

        latent_mean = (pg_b / (2 * omega)) * np.tanh(omega / 2)
        self.posteriors.latent_mean = latent_mean * self.fit_params.observed_data

    def _update_precision_shared_mode(self, observed_tensor):
        # TODO implement for multiple modes

        mode = self.fit_params.shared_precision_mode
        groups = self.fit_params.neuron_groups

        # Grasp Current Factors Posteriors
        posterior_factor_mean = self.posteriors.factors_mean[mode]
        posterior_factor_variance = self.posteriors.factors_variance[mode]

        # Current Factors Priors
        prior_factor_mean = self.priors.factors_mean[mode]
        prior_factor_precision = self.priors.factors_precision[mode]

        # Mode Precision Parameters priors
        prior_a_mode = self.priors.a_mode
        prior_b_mode = self.priors.b_mode

        # Dimensions of the problem
        tensor_shape = self.shape
        tensor_rank = self.rank

        # Diagonal Element of Variance
        diag_id = np.arange(tensor_rank) * (tensor_rank + 1)

        # <(a-mu)^2> per group and component number: size R x num_group
        dCP2 = (posterior_factor_mean - prior_factor_mean)**2 + posterior_factor_variance[:, diag_id]
        dCP2 = [np.sum(dCP2 * np.expand_dims(groups[:, i], axis=1), axis=0) for i in np.arange(groups.shape[1])]
        dCP2 = np.reshape(np.concatenate(dCP2), (tensor_rank, groups.shape[1]), order='F')

        # Posterior Params: size R x num_group
        posterior_a_mode = np.tile(prior_a_mode + 0.5*np.sum(groups, axis=0), (tensor_rank, 1))
        posterior_b_mode = prior_b_mode + 0.5*dCP2

        # Precision
        mode_precision_tmp = posterior_a_mode/posterior_b_mode

        # Reorder in Ng x (RxR) precision matrix
        mode_precision = np.zeros((groups.shape[1], tensor_rank ** 2))
        mode_precision[:, diag_id] = np.transpose(mode_precision_tmp)

        # Assign each 'neuron' to the precision matrix of its group
        prior_factor_precision = mode_precision[np.argmax(groups, axis=1), :]

        # Update estimates
        self.priors.factors_precision[mode] = prior_factor_precision
        self.posteriors.a_mode = posterior_a_mode
        self.posteriors.b_mode = posterior_b_mode

        return NotImplementedError

    def _update_ard_hyperparameters(self, posterior_a, posterior_b, max_newton=50, tol=1e-8, a_max=1e6):
        """
        Empirical Bayes for the Gamma(a, b) prior on the per-component ARD precisions lambda_r, given their
        variational posteriors Gamma(posterior_a[r], posterior_b[r]). Maximises the bound's prior terms
            sum_r [ a log b - log Gamma(a) + (a - 1) E[log lambda_r] - b E[lambda_r] ].
        priors.ard_hyperopt: 'none' (keep a, b), 'b' (b = a / mean E[lambda], closed form), or 'ab' (also a,
        by Minka's generalized Newton method for the Gamma shape, with b profiled out as above).
        priors.ard_hyperopt_lr: damping -- a and b move this fraction of the way (in log space) towards their
        new estimates at each update (1: jump straight there). Damping keeps the prior near its initial value
        early on, when the components are still nearly identical and the estimate would be overconfident.
        """
        mode = getattr(self.priors, 'ard_hyperopt', 'none')
        if mode in (None, 'none'):
            return
        e_lam = posterior_a / posterior_b                          # E[lambda_r]
        e_log_lam = digamma(posterior_a) - np.log(posterior_b)     # E[log lambda_r]
        mean_lam, mean_log_lam = np.mean(e_lam), np.mean(e_log_lam)
        a = float(self.priors.a_shared)
        if mode == 'ab':
            # Minka (2002): solve log a - digamma(a) = s, with s = log mean E[lambda] - mean E[log lambda] >= 0
            s = np.log(mean_lam) - mean_log_lam
            if s <= 1e-12:      # all precisions (nearly) equal: the shape goes to infinity
                a = a_max
            else:
                a = 0.5 / s     # Minka's initial value
                for _ in range(max_newton):
                    a_new = 1. / (1. / a + (np.log(a) - digamma(a) - s) / (a ** 2 * (1. / a - polygamma(1, a))))
                    a_new = min(max(a_new, 1e-8), a_max)
                    if abs(a_new - a) < tol * a:
                        a = a_new
                        break
                    a = a_new
        elif mode != 'b':
            raise ValueError(f"Unknown ard_hyperopt '{mode}' -- expected 'none', 'b' or 'ab'")
        b = a / mean_lam
        lr = getattr(self.priors, 'ard_hyperopt_lr', 1.0)
        if lr < 1:
            a_old, b_old = float(self.priors.a_shared), float(self.priors.b_shared)
            # Geometric update: compute updates in log scale and recover back
            # this makes the steps less jumpy and robust to differences in scale
            a = float(np.exp(np.log(a_old) + lr * (np.log(a) - np.log(a_old))))
            b = float(np.exp(np.log(b_old) + lr * (np.log(b) - np.log(b_old))))
        self.priors.a_shared = a
        self.priors.b_shared = b

    def _update_precision_shared_ard(self, observed_tensor):
        if self.smooth: 
            return self._update_precision_shared_ard_with_smooth_priors(observed_tensor)
        
        shared_precision_dim = self.fit_params.shared_precision_dim

        # Grasp Current Factors Posteriors
        posterior_factors_mean = self.posteriors.factors_mean
        posterior_factors_variance = self.posteriors.factors_variance

        # Current Factors Priors
        prior_factors_mean = self.priors.factors_mean
        prior_factors_precision = self.priors.factors_precision

        # Precision Prior Params
        prior_a_shared = self.priors.a_shared
        prior_b_shared = self.priors.b_shared

        # Each column (n) of DCP contains the Rx1 vector: diag (An'An)

        # Dimensions of the problem
        tensor_shape = self.shape
        tensor_rank = self.rank

        # Each column (n) of DCP contains the Rx1 vector: diag (An'An)
        centered_factors = [post - prio for post, prio in zip(posterior_factors_mean, prior_factors_mean)]
        DCP1 = [np.diag(np.transpose(cf) @ cf) for cf in centered_factors]
        DCP1 = np.reshape(np.concatenate(DCP1), (tensor_rank, len(tensor_shape)), order='F')

        # Diagonal Element of Variance
        diag_id = np.arange(tensor_rank) * (tensor_rank + 1)
        DCP2 = np.concatenate([np.sum(ivar[:, diag_id], axis=0) for ivar in posterior_factors_variance])
        DCP2 = np.reshape(DCP2, (tensor_rank, len(tensor_shape)), order='F')

        # <(a-mu)^2>
        DCP = DCP1 + DCP2

        # Posterior Gamma parameters for shared precision diagonal
        posterior_a_shared = np.repeat(
            prior_a_shared + 0.5 * np.sum(np.array(tensor_shape) * np.array(shared_precision_dim)),
            tensor_rank)
        posterior_b_shared = prior_b_shared + 0.5 * np.sum(DCP[:, np.where(shared_precision_dim)[0]], axis=1)

        # Updated Shared Precision variational mean
        prior_factors_precision_new = np.diag(posterior_a_shared / posterior_b_shared)

        # Update relevant dimensions of precision matrix
        prior_factors_precision_new = \
            [np.tile(np.reshape(prior_factors_precision_new, (-1)), (dim_int, 1)) * do_update + (1-do_update) * old
             for dim_int, old, do_update in zip(tensor_shape, prior_factors_precision, shared_precision_dim)]

        # Update estimates
        self.priors.factors_precision = prior_factors_precision_new
        self.posteriors.a_shared = posterior_a_shared
        self.posteriors.b_shared = posterior_b_shared
        self._update_ard_hyperparameters(posterior_a_shared, posterior_b_shared)

        return

    def _update_precision_shared_ard_with_smooth_priors(self, observed_tensor):
        shared_precision_dim = self.fit_params.shared_precision_dim
        shared_precision_dim[self.fit_params.time_index] = 0  # do not update precision param along time dimension

        # Grasp Current Factors Posteriors
        posterior_factors_mean = self.posteriors.factors_mean
        posterior_factors_variance = self.posteriors.factors_variance

        # Current Factors Priors
        prior_factors_mean = self.priors.factors_mean
        prior_factors_precision = self.priors.factors_precision

        # Precision Prior Params
        prior_a_shared = self.priors.a_shared
        prior_b_shared = self.priors.b_shared

        # Each column (n) of DCP contains the Rx1 vector: diag (An'An)

        # Dimensions of the problem
        tensor_shape = [self.shape[i] for i in range(len(self.shape)) if shared_precision_dim[i]]
        tensor_rank = self.rank

        # Each column (n) of DCP contains the Rx1 vector: diag (An'An)
        centered_factors = [post - prio for i, (post, prio) in enumerate(zip(posterior_factors_mean, prior_factors_mean)) if shared_precision_dim[i]]
        DCP1 = [np.diag(np.transpose(cf) @ cf) for cf in centered_factors]
        DCP1 = np.reshape(np.concatenate(DCP1), (tensor_rank, len(tensor_shape)), order='F')

        # Diagonal Element of Variance
        diag_id = np.arange(tensor_rank) * (tensor_rank + 1)
        DCP2 = np.concatenate([np.sum(ivar[:, diag_id], axis=0) for i, ivar in enumerate(posterior_factors_variance) if shared_precision_dim[i]])
        DCP2 = np.reshape(DCP2, (tensor_rank, len(tensor_shape)), order='F')

        # <(a-mu)^2>
        DCP = DCP1 + DCP2

        # Posterior Gamma parameters for shared precision diagonal
        posterior_a_shared = np.repeat(
            prior_a_shared + 0.5 * np.sum(np.array(tensor_shape)),
            tensor_rank)
        posterior_b_shared = prior_b_shared + 0.5 * np.sum(DCP, axis=1)

        # Updated Shared Precision variational mean
        prior_factors_precision_new_ = np.diag(posterior_a_shared / posterior_b_shared)

        # Update relevant dimensions of precision matrix
        prior_factors_precision_new = []
        for i in range(len(prior_factors_precision)):
            if shared_precision_dim[i]:
                # update the prior precision
                dim_int = prior_factors_precision[i].shape[0]
                prior_factors_precision_new.append(np.tile(np.reshape(prior_factors_precision_new_, (-1)), (dim_int, 1)))
            else:
                prior_factors_precision_new.append(prior_factors_precision[i]) # shallow copy

        # Update estimates
        self.priors.factors_precision = prior_factors_precision_new
        self.posteriors.a_shared = posterior_a_shared
        self.posteriors.b_shared = posterior_b_shared
        self._update_ard_hyperparameters(posterior_a_shared, posterior_b_shared)