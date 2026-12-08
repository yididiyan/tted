"""
Bin the affinewarp example data (https://github.com/ahwillia/affinewarp/tree/master/examples) into
datasets/preprocessed/: ofc2_100.pkl, primate_motor_cortex_{1,10}.pkl, rat_motor_cortex_{1,10}.pkl.

Run in tensortools_env (numpy 1.21) so that both environments can read the pickles.

usage: python affinewarp.py
"""
import os
import pickle

import numpy as np

from affinewarp_binning import bin_spikes

DATASETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'datasets')


def load(*path):
    return dict(np.load(os.path.join(DATASETS, *path)))


def save(name, **data):
    with open(os.path.join(DATASETS, 'preprocessed', name + '.pkl'), 'wb') as f:
        pickle.dump(data, f)
    print('saved', name, data['data'].shape)


# orbitofrontal cortex: 6 s window (0.1 ms ticks), trials sorted by water onset
ofc = load('orbitofrontal_cortex', 'ofc2_data.npz')
order = np.argsort(load('orbitofrontal_cortex', 'ofc2_metadata.npz')['water_on'])
save('ofc2_100', data=bin_spikes(ofc['trials'], ofc['times'], ofc['neurons'], 0, 6e4, 600)[order])

primate = load('primate_motor_cortex', 'umi_spike_data.npz')
rat = load('rat_motor_cortex', 'motor_ctx_data.npz')
for name, raw, trials, units, tmin, tmax in (
        ('primate_motor_cortex', primate, 'trials', 'unit_ids', -400, 100),
        ('rat_motor_cortex', rat, 'trial_ids', 'neuron_ids', rat['tmin'][0], rat['tmax'][0])):
    for bin_ms in (1, 10):
        n_bins = int((tmax - tmin) / bin_ms)
        save(f'{name}_{bin_ms}', data=bin_spikes(raw[trials], raw['spiketimes'], raw[units], tmin, tmax, n_bins),
             description='trials x times x neurons', tmin=tmin, tmax=tmax, n_bins=n_bins)
