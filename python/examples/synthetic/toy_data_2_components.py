"""synthetic_2_component: rank-2 (two Gaussian bumps) negative binomial data, Kumaraswamy + shift warps.

Writes datasets/preprocessed/synthetic_2_component.{pkl,npy}. The no-warp control is
toy_data_2_components_identity.py.
"""
import os
import pickle
import numpy as np
from vbgcp.toydata import build_warped_toydataset_2_components

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'datasets', 'preprocessed')

np.random.seed(0)

a = np.array([1.0, 0.5, 0.6, 0.7, 0.75, 1.0, 1.0, 1.0, 1.0, 1.25])
b = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.6, 0.7, 0.75, 1.25])

# shift ~ Uniform(-0.2, 0.2) per trial, as c via shift = 2 * max_shift * (c - 0.5) with max_shift = 0.2
# (generate_warping_functions default); trial 0 is the reference, unshifted
max_shift = 0.2
shift = np.random.uniform(-max_shift, max_shift, size=len(a))
c = 0.5 + shift / (2 * max_shift)
c[0] = 0.5

params = build_warped_toydataset_2_components(
    add_offset=1, warping_func_a=a, warping_func_b=b, warping_func_c=c)

pickle.dump(
    dict(data=params['observed_tensor'], warping_a=a, warping_b=b, warping_c=c, factors=params['factors'],
         max_shift=max_shift),
    open(os.path.join(OUT_DIR, 'synthetic_2_component.pkl'), 'wb'),
)
np.save(os.path.join(OUT_DIR, 'synthetic_2_component'), params['observed_tensor'])
print('saved synthetic_2_component.pkl, data shape:', params['observed_tensor'].shape)
