"""synthetic_2_component_identity: no-warp control of synthetic_2_component (toy_data_2_components.py).

Same seed, factors and offsets; identity warps (Kumaraswamy(1, 1) is the identity and c = 0.5 is no shift).
"""
import os
import pickle
import numpy as np
from vbgcp.toydata import build_warped_toydataset_2_components

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'datasets', 'preprocessed')

np.random.seed(0)

# draw (and discard) the shifts exactly as toy_data_2_components.py does, so the global random stream, and with
# it the neuron factors, offsets and noise draws, stays the same as in the warped dataset
np.random.uniform(-0.2, 0.2, size=10)

a = np.ones(10)
b = np.ones(10)
c = np.full(len(a), 0.5)

params = build_warped_toydataset_2_components(
    add_offset=1, warping_func_a=a, warping_func_b=b, warping_func_c=c)

pickle.dump(
    dict(data=params['observed_tensor'], warping_a=a, warping_b=b, warping_c=c, factors=params['factors'],
         max_shift=0.2),   # shift = 2 * max_shift * (c - 0.5); generate_warping_functions' default
    open(os.path.join(OUT_DIR, 'synthetic_2_component_identity.pkl'), 'wb'),
)
# .npy copy for TimeShifted-TD (tensortools_env has numpy 1.21 and can't read this numpy-2 pickle)
np.save(os.path.join(OUT_DIR, 'synthetic_2_component_identity'), params['observed_tensor'])
print('saved synthetic_2_component_identity.pkl/.npy, data shape:', params['observed_tensor'].shape)
