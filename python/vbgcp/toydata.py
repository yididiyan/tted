import numpy as np
from vbgcp.utils import cp_to_tensor, extended_cp_to_tensor
from vbgcp.components import kumaraswamy_cdf


def generate_warping_functions(num_functions, num_points, a=None, b=None, c=None, seed=0, max_shift=0.2):

    warping_func = kumaraswamy_cdf

    rng =np.random.default_rng(seed)

    a = a if a is not None else np.hstack((
            [1.], 1 + rng.uniform(0.0, 0.5, size=(num_functions-1,))
        )
    )
    b = b if b is not None else np.hstack((
            [1.], 1 - rng.uniform(0.0, 0.5, size=(num_functions-1,))
        )
    )
    # c=0.5 is no-shift
    c = c if c is not None else 0.5 * np.ones(num_functions)

    print('Warping function parameters:')
    print('A: ', a)
    print('B: ', b)
    print('C: ', c)

    x_translated = np.array([
        warping_func(np.linspace(0, 1, num_points), a[i], b[i]) + 2 * max_shift * (c[i] - 0.5)
        for i in range(num_functions)
    ])

    return x_translated # shape (num_functions, num_points)

def generate_3d_factors(tshape, indices, rank, seed=0):
    trial_index, time_index, neuron_index = indices

    # Time dynamics
    FT = np.zeros((tshape[time_index], rank))
    FT[:, 0] = np.sin(np.linspace(0, 2*np.pi,tshape[time_index] ))-1
    FT[:, 1] = (1-np.cos(np.linspace(0, 2*np.pi, tshape[time_index])))
    FT[:, 2] = np.abs(np.sin(np.linspace(0, 2*np.pi, tshape[time_index])))**2
    FT[:, 3] = np.abs(np.sin(np.linspace(0, 2*np.pi, tshape[time_index])))**2
    FT = FT - np.mean(FT, axis=0)


    FN = np.random.normal(loc=0.0, scale=2.0, size=(tshape[neuron_index], rank))


    # Trial Factor
    FK = np.zeros((tshape[trial_index], rank))
    FK[:, 0] = np.linspace(0, 1, tshape[trial_index])
    FK[:, 1] = np.linspace(1, 0, tshape[trial_index])
    FK[:, 2] = np.linspace(0, 1, tshape[trial_index])**2
    FK[:, 3] = np.linspace(1, 1, tshape[trial_index])


    return FT, FN, FK


def generate_factors(tshape, indices, rank, seed=0):
    trial_index, time_index, neuron_index, condition_index, experiment_index = indices
    
    # Time dynamics
    FT = np.zeros((tshape[time_index], rank))
    FT[:, 0] = np.sin(np.linspace(0, 2*np.pi,tshape[time_index] ))-1
    FT[:, 1] = (1-np.cos(np.linspace(0, 2*np.pi, tshape[time_index])))
    FT[:, 2] = np.abs(np.sin(np.linspace(0, 2*np.pi, tshape[time_index])))**2
    FT[:, 3] = np.abs(np.sin(np.linspace(0, 2*np.pi, tshape[time_index])))**2
    FT = FT - np.mean(FT, axis=0)

    # Neuron loadings
    FN = np.random.normal(loc=0.0, scale=2.0, size=(tshape[neuron_index], rank))

    # Neuron Groups
    neurons_groups = np.zeros((tshape[neuron_index], 3))
    neurons_groups[:, 0] = (1+np.arange(tshape[neuron_index]) < tshape[neuron_index]/3).astype(int)
    neurons_groups[:, 1] = (1+np.arange(tshape[neuron_index]) >= tshape[neuron_index]/3).astype(int)*(1+np.arange(tshape[neuron_index]) < 2*tshape[neuron_index]/3).astype(int)
    neurons_groups[:, 2] = (1+np.arange(tshape[neuron_index]) >= 2*tshape[neuron_index]/3).astype(int)

    # Assign Factors to group
    group_1_pc = np.sum(neurons_groups*[0, 1, 1], axis=1, keepdims=1)
    group_2_pc = np.sum(neurons_groups*[1, 0, 1], axis=1, keepdims=1)
    group_3_pc = np.sum(neurons_groups*[0, 1, 0], axis=1, keepdims=1)
    group_4_pc = np.sum(neurons_groups*[1, 1, 1], axis=1, keepdims=1)
    group_pc = np.concatenate((group_1_pc, group_2_pc, group_3_pc, group_4_pc), axis=1)

    # Final Neuron Loadings
    FN *= group_pc

    # Condition Factor
    FC = np.zeros((tshape[condition_index], rank))
    FC[:, 0] = [1, 1, 1]
    FC[:, 1] = [0.2, 0, 1]
    FC[:, 2] = [1, 0, 1]
    FC[:, 3] = [0, 1, 0]

    # Experiment Factor
    FE = np.ones((tshape[experiment_index], rank)) + np.random.normal(size=(tshape[experiment_index], rank))

    # Trial Factor
    FK = np.zeros((tshape[trial_index], rank))
    FK[:, 0] = np.linspace(0, 1, tshape[trial_index])
    FK[:, 1] = np.linspace(1, 0, tshape[trial_index])
    FK[:, 2] = np.linspace(0, 1, tshape[trial_index])**2
    FK[:, 3] = np.linspace(1, 1, tshape[trial_index])


    return FT, FN, FC, FE, FK, neurons_groups



def _validate_warp_params(warping_func_a, warping_func_b, warping_func_c, n_trials):
    """Shared by build_warped_toydataset and build_warped_toydataset_3_patterns."""
    if warping_func_a is not None or warping_func_b is not None or warping_func_c is not None:
        assert len(warping_func_a) == len(warping_func_b) == n_trials, \
            "Number of warping functions must match the number of trials."
        if warping_func_c is not None:
            assert len(warping_func_c) == n_trials, \
                "Number of warping functions must match the number of trials."


def _simulate_observations(Wtrue, tshape, model, nb_shape=80):
    """Shared observation-model branch (build_warped_toydataset and
    build_warped_toydataset_3_patterns only differ in `nb_shape`)."""
    if model == 'gaussian':
        noise = np.random.normal(scale=0.1, size=tshape)
        Xtrue = Wtrue
        Xobs = Xtrue + noise
        Xobs_test = Xtrue + np.random.normal(scale=0.1, size=tshape)
        model_tot = {'name': model, "scale": 0.1}

    elif model == 'poisson':
        Xtrue = np.exp(Wtrue)
        Xobs = np.random.poisson(lam=Xtrue)
        Xobs_test = np.random.poisson(lam=Xtrue)
        model_tot = {'name': model}

    elif model == 'negative_binomial':
        ashape = nb_shape * np.ones(Wtrue.shape)
        aparam = 1 / (1 + np.exp(Wtrue))
        Xobs = np.random.negative_binomial(ashape, aparam)
        Xtrue = ashape * np.exp(aparam)
        Xobs_test = np.random.negative_binomial(ashape, aparam)
        model_tot = {'name': model, "shape": nb_shape}

    return Xobs, Xtrue, Xobs_test, model_tot


def build_warped_toydataset(
        add_offset=1,
        model='negative_binomial',
        warping_func_a=None,
        warping_func_b=None,
        warping_func_c=None,):

    rank = 4

    tshape = np.array([10, 200, 100])
    # new setting  with time and trial coordinates side-by-side
    trial_index, time_index, neuron_index = 0, 1, 2

    offset_dims = {
        neuron_index: 1,
        time_index: 0,
        trial_index: 0
    }
    indices = (trial_index, time_index, neuron_index)
    _, FN, FK = generate_3d_factors(tshape, indices, rank)

    ## construct trial-temporal factors with warping functions
    n_trials = tshape[trial_index]
    n_timepoints = tshape[time_index]

    _validate_warp_params(warping_func_a, warping_func_b, warping_func_c, n_trials)

    t_warped = generate_warping_functions(
        num_functions=n_trials,
        num_points=n_timepoints,
        a=warping_func_a,
        b=warping_func_b,
        c=warping_func_c,
        )
    t_reshaped = t_warped.reshape(-1, )
    
    FT = np.zeros((n_trials * n_timepoints, rank))
    FT[:, 0] = np.sin(t_reshaped * 2*np.pi)-1
    FT[:, 1] = (1-np.cos(t_reshaped * 2*np.pi))
    FT[:, 2] = np.abs(np.sin(t_reshaped * 2*np.pi))**2
    FT[:, 3] = np.abs(np.sin(t_reshaped * 2*np.pi))**2
    FT = FT - np.mean(FT, axis=0)

    FT = FT.reshape(n_trials, n_timepoints, rank)
    
    # Full Factors
    factors_true = {
        neuron_index: FN,
        time_index: FT,
        trial_index: 0.1 * FK
    }

    factors_true = [factors_true[i][...,0:rank] for i in range(len(tshape))]

    Wtrue = extended_cp_to_tensor(factors_true) 
    # Add an offset
    # offset_dim = np.array([1, 0, 1, 0, 0])
    offset_dim = np.array([offset_dims[i] for i in range(len(tshape))])
    vtrue = np.random.rand(*(offset_dim*tshape + (1-offset_dim)))
    vtrue = 0.1*vtrue
    offset = add_offset*vtrue
    Wtrue += offset

    # Observation model
    Xobs, Xtrue, Xobs_test, model_tot = _simulate_observations(Wtrue, tshape, model, nb_shape=80)

    observed_data = 1

    Xobs = Xobs * observed_data

    params = {
        "factors": factors_true,
        "offset": offset,
        "offset_dim": offset_dim,
        "observed_data": observed_data,
        "observed_tensor": Xobs,
        "noiseless_tensor": Xtrue,
        "observed_tensor_test": Xobs_test,
        "model": model_tot,
        "warped_time_points": t_warped
    }

    return params


# Early-, mid- and late-spiking bumps (range [0, 1]) of canonical time, used by
# build_warped_toydataset_3_patterns
THREE_PATTERN_SHAPES = [
    lambda tau: np.exp(-0.5 * ((tau - 0.2) / 0.03) ** 2),         # early-spiking
    lambda tau: np.exp(-0.5 * ((tau - 0.5) / 0.03) ** 2),         # mid-spiking
    lambda tau: np.exp(-0.5 * ((tau - 0.8) / 0.03) ** 2),         # late-spiking
]


def build_warped_toydataset_3_patterns(
        rank=3,
        n_trials=10,
        n_timepoints=200,
        n_neurons=100,
        add_offset=1,
        model='negative_binomial',
        warping_func_a=None,
        warping_func_b=None,
        warping_func_c=None,):
    """Like build_warped_toydataset, but with each component an early-,
    mid-, or late-spiking bump (instead of the original's near-duplicate
    sinusoidal shapes), and neurons split into `rank` disjoint groups --
    each neuron belongs to exactly one spiking-time group, so a neuron's
    identity (early/mid/late) is unambiguous. The trial factor is constant
    across trials (no cross-fading between components trial-to-trial) so
    the thing that varies a component's -- and therefore a neuron's --
    appearance across trials is the shared per-trial warp, exactly
    matching TTeD's assumption of one warp shared across all components.
    """
    assert rank <= 3, "only 3 distinct base shapes are defined"

    trial_index, time_index, neuron_index = 0, 1, 2
    tshape = np.array([n_trials, n_timepoints, n_neurons])
    offset_dims = {neuron_index: 1, time_index: 0, trial_index: 0}

    _validate_warp_params(warping_func_a, warping_func_b, warping_func_c, n_trials)

    t_warped = generate_warping_functions(
        num_functions=n_trials, num_points=n_timepoints,
        a=warping_func_a, b=warping_func_b, c=warping_func_c,
    )  # (n_trials, n_timepoints), shared across all components

    # Early-/mid-/late-spiking bumps, evaluated at each trial's own warped
    # time -- same warp for every component within a trial. Left
    # un-centered (range [0, 1], 0 off-peak) rather than mean-subtracted --
    # the explicit `baseline_logit` below controls the off-peak firing
    # rate instead, decoupled from the peak amplitude.
    FT = np.stack([THREE_PATTERN_SHAPES[r](t_warped) for r in range(rank)], axis=-1)  # (K, T, R)

    # Neurons are split into `rank` disjoint spiking-time groups -- neuron
    # i belongs only to component i % rank. Loadings are scaled large
    # enough that, combined with baseline_logit below, off-peak firing is
    # low (~1 spike/bin) and on-peak firing is a sharp, pronounced burst
    # instead of blending into a flat background.
    rng = np.random.default_rng(0)
    amplitude = 29.0
    FN = np.zeros((n_neurons, rank))
    group = np.arange(n_neurons) % rank
    FN[np.arange(n_neurons), group] = amplitude * rng.uniform(0.75, 1.25, size=n_neurons)

    # Constant trial loading -- trial-to-trial variation comes only from
    # the shared warp above, not from a changing component mixture.
    FK = 0.1 * np.ones((n_trials, rank))

    factors_true = {neuron_index: FN, time_index: FT, trial_index: FK}
    factors_true = [factors_true[i] for i in range(len(tshape))]

    # Negative binomial mean = nb_shape*(1-p)/p with p = sigmoid(-Wtrue), so
    # Wtrue = log(mean/nb_shape) -- pick baseline_logit so off-peak (Wtrue
    # near this constant) gives a sparse, mostly-quiet background rate.
    nb_shape = 5
    baseline_rate = 0.2  # target off-peak mean spikes/bin
    baseline_logit = np.log(baseline_rate / nb_shape)

    Wtrue = extended_cp_to_tensor(factors_true) + baseline_logit
    offset_dim = np.array([offset_dims[i] for i in range(len(tshape))])
    vtrue = 0.1 * np.random.rand(*(offset_dim * tshape + (1 - offset_dim)))
    offset = add_offset * vtrue
    Wtrue += offset

    Xobs, Xtrue, Xobs_test, model_tot = _simulate_observations(Wtrue, tshape, model, nb_shape=nb_shape)

    params = {
        "factors": factors_true,
        "offset": offset,
        "offset_dim": offset_dim,
        "observed_data": 1,
        "observed_tensor": Xobs,
        "noiseless_tensor": Xtrue,
        "observed_tensor_test": Xobs_test,
        "model": model_tot,
        "warped_time_points": t_warped,
    }

    return params


def build_warped_toydataset_2_components(
        add_offset=1,
        model='negative_binomial',
        warping_func_a=None,
        warping_func_b=None,
        warping_func_c=None,
        bump_width=0.1,):
    """Simplified rank-2 version of build_warped_toydataset: the time factor
    is two Gaussian bumps -- one centered at t=0 (trial onset), one at
    t=0.5 (mid-trial, T/2) -- instead of the 4-component sin/cos mixture,
    so the ground-truth temporal structure is directly visible in a
    single-trial trace (useful for sanity-checking warp recovery)."""

    rank = 2

    tshape = np.array([10, 200, 100])
    trial_index, time_index, neuron_index = 0, 1, 2

    offset_dims = {
        neuron_index: 1,
        time_index: 0,
        trial_index: 0
    }

    n_trials = tshape[trial_index]
    n_timepoints = tshape[time_index]
    n_neurons = tshape[neuron_index]

    _validate_warp_params(warping_func_a, warping_func_b, warping_func_c, n_trials)

    t_warped = generate_warping_functions(
        num_functions=n_trials,
        num_points=n_timepoints,
        a=warping_func_a,
        b=warping_func_b,
        c=warping_func_c,
        )
    t_reshaped = t_warped.reshape(-1, )

    # Time dynamics: two Gaussian bumps on the canonical [0, 1] trial axis,
    # evaluated at each trial's own warped time.
    FT = np.zeros((n_trials * n_timepoints, rank))
    FT[:, 0] = np.exp(-0.5 * ((t_reshaped - 0.5) / bump_width) ** 2)
    FT[:, 1] = np.exp(-0.5 * (t_reshaped / bump_width) ** 2)
    FT = FT - np.mean(FT, axis=0)
    FT = FT.reshape(n_trials, n_timepoints, rank)

    FN = np.random.normal(loc=0.0, scale=2.0, size=(n_neurons, rank))

    FK = np.zeros((n_trials, rank))
    FK[:, 0] = np.linspace(0, 1, n_trials)
    FK[:, 1] = np.linspace(1, 0, n_trials)

    # Full Factors
    factors_true = {
        neuron_index: FN,
        time_index: FT,
        trial_index: 0.1 * FK
    }
    factors_true = [factors_true[i] for i in range(len(tshape))]

    Wtrue = extended_cp_to_tensor(factors_true)
    # Add an offset
    offset_dim = np.array([offset_dims[i] for i in range(len(tshape))])
    vtrue = np.random.rand(*(offset_dim*tshape + (1-offset_dim)))
    vtrue = 0.1*vtrue
    offset = add_offset*vtrue
    Wtrue += offset

    # Observation model
    Xobs, Xtrue, Xobs_test, model_tot = _simulate_observations(Wtrue, tshape, model, nb_shape=80)

    observed_data = 1

    Xobs = Xobs * observed_data

    params = {
        "factors": factors_true,
        "offset": offset,
        "offset_dim": offset_dim,
        "observed_data": observed_data,
        "observed_tensor": Xobs,
        "noiseless_tensor": Xtrue,
        "observed_tensor_test": Xobs_test,
        "model": model_tot,
        "warped_time_points": t_warped
    }

    return params
