"""
Reimplementation of affinewarp.SpikeData.bin_spikes in plain numpy
(no numba/affinewarp dependency). Verified to produce byte-identical
output to the original on the olfaction, primate_motor_cortex, and
rat_motor_cortex example datasets from
https://github.com/ahwillia/affinewarp/tree/master/examples.
"""
import numpy as np


def bin_spikes(trials, spiketimes, neurons, tmin, tmax, n_bins):
    """
    Bin spikes into a dense (n_trials, n_bins, n_neurons) array of spike
    counts. Spikes outside [tmin, tmax) are dropped. n_trials/n_neurons
    are inferred as max(id) + 1, so trial/neuron ids must already be
    dense, 0-indexed integers (this matches affinewarp's own behavior:
    trials with no spikes still get an all-zero slot in the tensor).
    """
    trials = np.asarray(trials, dtype=int)
    neurons = np.asarray(neurons, dtype=int)
    spiketimes = np.asarray(spiketimes, dtype=float)

    n_trials = int(trials.max()) + 1
    n_neurons = int(neurons.max()) + 1

    eps = 1e-9
    frac = (spiketimes - tmin) / (tmax - tmin)
    bin_ids = eps + frac * (n_bins - 2 * eps)

    binned = np.zeros((n_trials, n_bins, n_neurons), dtype=float)
    valid = (bin_ids >= 0) & (bin_ids.astype(int) < n_bins)
    np.add.at(
        binned,
        (trials[valid], bin_ids[valid].astype(int), neurons[valid]),
        1,
    )
    return binned
