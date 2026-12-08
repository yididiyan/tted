"""
Olfaction (pinene) data: bin the raw spike times of datasets/olfaction/pinene_data.npz into n_bins equal bins over
[tmin, tmax) and save datasets/preprocessed/olfaction_pinene_nbins<n_bins>.pkl with the count tensor
(trials x times x neurons) and the sniff onsets (one per trial).

Run in tensortools_env (numpy 1.21): a pickle written there can be read by both tted_env and tensortools_env
(TimeShifted-TD); one written with numpy 2 can't be read by numpy 1.21.

usage: python olfaction.py [--n_bins 130]
"""
import os
import pickle
import argparse

import numpy as np

from affinewarp_binning import bin_spikes

DATASETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'datasets')

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--n_bins', type=int, default=130, help='number of time bins over [tmin, tmax) (130: 3.85 ms)')
args = parser.parse_args()

raw = dict(np.load(os.path.join(DATASETS, 'olfaction', 'pinene_data.npz')))
tmin, tmax = np.asarray(raw['tmin']).item(), np.asarray(raw['tmax']).item()
counts = bin_spikes(raw['trials'], raw['spiketimes'], raw['neuron_ids'], tmin, tmax, args.n_bins)
in_range = (raw['spiketimes'] >= tmin) & (raw['spiketimes'] < tmax)
assert counts.sum() == in_range.sum(), 'every spike in [tmin, tmax) must land in exactly one bin'

out = os.path.join(DATASETS, 'preprocessed', f'olfaction_pinene_nbins{args.n_bins}.pkl')
pickle.dump(dict(data=counts, description='trials x times x neurons', tmin=tmin, tmax=tmax, n_bins=args.n_bins,
                 sniff_onsets=raw['sniff_onsets']), open(out, 'wb'))
print(f'saved {out}: {counts.shape}, bin width {(tmax - tmin) / args.n_bins:.2f} ms, '
      f'{np.mean(counts == 0):.3f} zeros, {int(counts.sum())} spikes')
