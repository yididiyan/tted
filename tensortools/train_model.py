import time
import os 
import pickle
import numpy as np

import numpy as np 
import matplotlib.pyplot as plt 

from collections import namedtuple
from tensortools.cpwarp import fit_shifted_cp

MAX_SHIFT = 0.15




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
    X = np.maximum(X, 1e-10)
    X_est = np.maximum(X_est, 1e-10)
    X_mean = np.maximum(np.mean(X), 1e-10)

    # Poisson deviance explained
    if mask is not None:
        X = X[mask].ravel()
        X_est = X_est[mask].ravel()
    else:
        X = X.ravel()
        X_est = X_est.ravel()

    deviance_model = 2 * np.sum(X * np.log(X / X_est) - (X - X_est))
    deviance_null = 2 * np.sum(X * np.log(X / X_mean) - (X - X_mean))
    

    return 1 - (deviance_model / deviance_null)





def load_data(args):

    observed_percentage = args.observed_pct

    
    if '.npy' in args.data_path:
        unmasked_observed_tensor = np.load(args.data_path).astype(float)
        
    else:
        data = pickle.load(open(args.data_path, 'rb'))

        # first all trial of the condition 1, then all trial of condition 2, etc.
        unmasked_observed_tensor = data['data'].astype(float)
        
        if unmasked_observed_tensor.ndim == 4:
            unmasked_observed_tensor = np.vstack([unmasked_observed_tensor[..., c] for c in range(unmasked_observed_tensor.shape[-1])])
        

    if observed_percentage:
        rng = np.random.default_rng(args.seed)

        observed_data = rng.uniform(size=unmasked_observed_tensor.shape) < observed_percentage
    else:
        observed_data = np.bool(np.ones_like(unmasked_observed_tensor))
    
    observed_tensor = observed_data * unmasked_observed_tensor

    ## Data is in the form of trials x times x neurons

    unmasked_observed_tensor = np.einsum('ktn->nkt', unmasked_observed_tensor)
    observed_data = np.einsum('ktn->nkt', observed_data)
    observed_tensor = np.einsum('ktn->nkt', observed_tensor)

    


    print(f'Data loaded (neurons x trials x times) {observed_tensor.shape} with {observed_data.mean() * 100.:.1f}% observed spikes')
    if observed_percentage:
        assert round(observed_data.mean() * 100) == int(args.observed_pct * 100), 'incorrect masking'

    return unmasked_observed_tensor, observed_tensor, observed_data


def evaluate_model(model, unmasked_observed_tensor, observed_data):
    model_prediction = model.predict()
    train_ve = variance_explained(unmasked_observed_tensor, model_prediction, mask=observed_data)
    train_de = deviance_explained(unmasked_observed_tensor, model_prediction, mask=observed_data)
    
    test_ve = variance_explained(unmasked_observed_tensor, model_prediction, mask=~observed_data)
    test_de = deviance_explained(unmasked_observed_tensor, model_prediction, mask=~observed_data)

    print(f'Test Variance explained: {test_ve:.4f}, Test Deviance explained: {test_de:.4f}')
    print(f'Train Variance explained: {train_ve:.4f}, Train Deviance explained: {train_de:.4f}')

    return dict(
        masked_train_r2=train_ve,
        masked_train_de=train_de,
        masked_test_r2=test_ve,
        masked_test_de=test_de
    )


def train_model(args):
    print(args)
    np.random.seed(args.seed)

    unmasked_observed_tensor, observed_tensor, observed_data = load_data(args)
    

    # Rank-"tensor_rank" decomposition with per-trial shifts.
    model = fit_shifted_cp(
        observed_tensor, args.rank, boundary="wrap",
        n_restarts=5,
        max_shift_axis0=1e-10, # essentially a zero shift for neurons
        max_shift_axis1=args.max_shift if args.warp else 1e-10, 
        max_iter=args.iter,
        u_nonneg=args.nonneg,
        v_nonneg=args.nonneg,
        mask=observed_data
    )

    results = evaluate_model(model, unmasked_observed_tensor, observed_data)
    results['factors'] = model.factors
    # u - neuron axis, v - trial axis, and w - time axis
    results['u_s'] = model.u_s
    results['v_s'] = model.v_s


    return results


import argparse

def get_args():
    parser = argparse.ArgumentParser(description="Tensor completion with optional warping and nonnegativity.")

    parser.add_argument("--data_path", type=str,
                        default=None,
                        help="Path to the input data tensor.")

    parser.add_argument("--observed_pct", type=float,
                        default=0.70,
                        help="Percentage of observed entries (0–1).")

    parser.add_argument("--seed", type=int,
                        default=0,
                        help="Random seed.")

    parser.add_argument("--rank", type=int,
                        default=10,
                        help="Tensor factorization rank.")

    parser.add_argument("--iter", type=int,
                        default=10,
                        help="Number of iterations.")

    
    parser.add_argument("--warp", action="store_true",
                        help="Enable warping of temporal factors.")

    parser.add_argument("--no-warp", action="store_false", dest="warp",
                        help="Disable warping of temporal factors.")

    parser.add_argument("--nonneg", action="store_true",
                        help="Enforce non-negativity constraints.")
    
    parser.add_argument("--no-nonneg", action="store_false", dest="nonneg",
                        help="Disable non-negativity constraints.")

    parser.add_argument("--output_dir", type=str,
                        default=None,
                        help="Directory to store outputs.")

    parser.add_argument('--prefix', type=str, default="", help='result prefix')

    parser.add_argument('--holdout', type=str, default='random', choices=['random'],
                        help='Held-out entries: random cells (fraction 1 - --observed_pct); the only option, kept so existing commands and run-folder names stay valid')

    parser.add_argument("--max_shift", type=float, default=MAX_SHIFT,
                        help="Largest per-trial shift, as a fraction of the trial length (default: MAX_SHIFT).")
    
    parser.add_argument('--dataset', default='mc_maze', help='Training model')
    parser.add_argument('--model', default='tensortools', help='Training model')

    return parser.parse_args()


if __name__ == "__main__":
    start_time = time.time()
    args = get_args()
    
    results = train_model(args)
    results['args'] = args # add all arguments used for the run 
    results['time_taken'] = time.time() - start_time
    print(f'Time taken: {results["time_taken"]} sec')

    output_dir = args.output_dir 
    save_dir = f'{output_dir}/{args.dataset}/{args.prefix}'

    print(f'Saving data at {save_dir}')

    os.makedirs(save_dir, exist_ok=True)
    result_pkl = f'{save_dir}/results.pkl'
    pickle.dump(results, open(result_pkl, 'wb'))


