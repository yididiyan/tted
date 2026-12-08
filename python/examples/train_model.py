import os
import time
import argparse
import pickle
import numpy as np
from functools import partial

import papermill as pm
import subprocess

from vbgcp.vb_gcp import VBGCPTensor, TimeWarpedVBGCPTensor
from vbgcp.components import FitParams, VBGCPPriors

from vbgcp.vb_gcp import variance_explained as compute_variance_explained
from vbgcp.vb_gcp import deviance_explained as compute_deviance_explained


def load_data(args):

    observed_percentage = args.observed_pct
    data = pickle.load(open(args.data_path, 'rb'))


    # 4-D data (trial, time, neuron, condition): stack the conditions along the trial axis
    unmasked_observed_tensor = data['data']
    if unmasked_observed_tensor.ndim == 4:
        unmasked_observed_tensor = np.vstack([unmasked_observed_tensor[..., c] for c in range(unmasked_observed_tensor.shape[-1])])

    unmasked_observed_tensor = unmasked_observed_tensor.astype('float64')

    if observed_percentage:
        rng = np.random.default_rng(args.seed)
        observed_data = rng.uniform(size=unmasked_observed_tensor.shape) < observed_percentage
    else:
        observed_data = np.ones_like(unmasked_observed_tensor, dtype=bool)

    heldout_mask, heldout_name, eval_tensor = ~observed_data, 'test', unmasked_observed_tensor
    if getattr(args, 'val_pct', 0.) > 0:
        # model selection without touching test data: fit on the training cells minus a validation set and score
        # only the validation set. Test cells are neither fitted nor scored; they are set to NaN in the tensor the
        # metrics see, so any metric that touched them would come out NaN.
        validation_mask = validation_random_mask(observed_data, args.val_pct, args.seed)
        heldout_mask, heldout_name = ~validation_mask, 'val'
        eval_tensor = np.where(observed_data, unmasked_observed_tensor, np.nan)
        observed_data = observed_data & validation_mask

    observed_tensor = observed_data * unmasked_observed_tensor
    observed_tensor = observed_tensor.astype('float64')

    print(f'Data loaded {observed_tensor.shape} with {observed_data.mean() * 100.:.1f}% observed spikes'
          f'{" (validation)" if heldout_name == "val" else ""}; scored on {heldout_mask.mean() * 100.:.1f}% as {heldout_name}')
    if observed_percentage:
        fit_pct = observed_percentage - (args.val_pct if heldout_name == 'val' else 0.)
        assert round(observed_data.mean() * 100) == round(fit_pct * 100), 'incorrect masking'

    return eval_tensor, observed_tensor, observed_data, heldout_mask, heldout_name


def validation_random_mask(test_mask, val_pct, seed):
    """
    Validation cells for model selection with the random split: `val_pct` of all cells, drawn uniformly from the
    training cells of `test_mask` (True = training), so they never overlap the test cells. Returns True where not
    in the validation set.
    """
    train = np.flatnonzero(test_mask)
    n_val = int(round(val_pct * test_mask.size))
    assert n_val < len(train), f'val_pct={val_pct} leaves no training cells'
    rng = np.random.default_rng([seed, 1])  # separate stream from the test cells
    observed = np.ones(test_mask.shape, dtype=bool)
    observed.flat[rng.choice(train, size=n_val, replace=False)] = False
    return observed


def record_metrics(model, eval_tensor, heldout_mask, heldout_name):
    """held-out (test, or val with --val_pct > 0) and train metrics at the current posterior"""
    train_mask = model.fit_params.observed_data
    X_est = model.shape_param * np.exp(model.posteriors.tensor_m1 + model.posteriors.offset_mean)
    for split, mask in ((heldout_name, heldout_mask), ('train', train_mask)):
        # plug-in log-likelihood (posterior-mean logit) and log predictive density (averaged over the logit posterior)
        model.results.setdefault(f'masked_{split}_loglikelihood', []).append(model.compute_loglikelihood(eval_tensor, mask=mask))
        model.results.setdefault(f'masked_{split}_lpd', []).append(model.compute_log_predictive_density(eval_tensor, mask=mask))
        model.results.setdefault(f'masked_{split}_r2', []).append(compute_variance_explained(eval_tensor, X_est, mask=mask))
        model.results.setdefault(f'masked_{split}_de', []).append(compute_deviance_explained(eval_tensor, X_est, mask=mask))
    print(f'Mean masked {heldout_name} log predictive density:', model.results[f'masked_{heldout_name}_lpd'][-1])
    print(f'{heldout_name.capitalize()} DE: ', model.results[f'masked_{heldout_name}_de'][-1])


def construct_fit_params(args, observed_tensor, observed_data=1):
    """
    observed_tensor - spike data
    observed_data - mask (True for observed)
    """

    # use the last dimension for offset
    offset_dimension = np.array([0, 0, 1]) if args.offset else None

    if args.ard:
        shared_precision_dim=[1, 0, 1]
    else:
        shared_precision_dim= None


    fit_params = FitParams(
        observed_tensor.shape,
        args.rank,
        observed_data=observed_data,
        fit_offset_dim=offset_dimension,
        ite_max=args.iter,
        disppct=args.print_every,
        shared_precision_dim=shared_precision_dim,
        shared_precision_mode=None)

    if args.model  == 'tted':
        # include indices for time and trial dimensions
        fit_params.time_index = 1
        fit_params.trial_index = 0


    return fit_params


def time_warped_training_callback(
        model,
        ite,
        optimize_kernels=True,
        optimize_warps=True,
        optimize_warp_scale=False,
        warp_scale_every=None,
        newton=False,
        newton_after=0,
        mstep_after=0,
        adam_backtracks=10,
        n_iter=1,
        lr=None,
        eval_tensor=None,
        heldout_mask=None,
        heldout_name='test',
        print_every=10,
        staged_start=None):
    if staged_start is not None:  # (iteration the warps are released, iteration the trial factors are released)
        if ite == staged_start[1] - 1:
            model.fit_params.fit_factors_dim[model.fit_params.trial_index] = True
    optimize_warps = optimize_warps and (staged_start is None or ite >= staged_start[0])

    if getattr(model, 'results', None) is None:
        model.results = dict(
            a=[],
            b=[],
            c=[],
            scale_a=[],
            scale_b=[],
            lengthscale=[],
        )


    # no hyperparameter (M-step) updates before iteration `mstep_after`: warps and lengthscales stay at their initial values
    if model.trial_temporal_pseudo_observation is not None and model.trial_temporal_pseudo_cov is not None and ite >= mstep_after:
        # Newton-CG from iteration `newton_after` on (Adam before that, e.g. as a warm-up)
        if newton and ite >= newton_after:
            model.gp_priors.optimize_hyperparameters_using_newton_method(model.trial_temporal_pseudo_observation, model.trial_temporal_pseudo_cov, n_iter=n_iter)
        else:
            # warps and kernel lengthscales are updated jointly (one gradient step on both) when both
            # are optimized, since they trade off against each other; otherwise just the enabled group
            if optimize_warps and optimize_kernels:
                model.gp_priors.optimize_hyperparameters(model.trial_temporal_pseudo_observation, model.trial_temporal_pseudo_cov, n_iter=n_iter, lr=lr, variables=None, backtracks=adam_backtracks)
            elif optimize_warps:
                model.gp_priors.optimize_hyperparameters(model.trial_temporal_pseudo_observation, model.trial_temporal_pseudo_cov, n_iter=n_iter, lr=lr, variables='warp', backtracks=adam_backtracks)
            elif optimize_kernels:
                model.gp_priors.optimize_hyperparameters(model.trial_temporal_pseudo_observation, model.trial_temporal_pseudo_cov, n_iter=n_iter, lr=lr, variables='kernel', backtracks=adam_backtracks)

            if optimize_warp_scale and warp_scale_every is not None and ite % warp_scale_every == 0:
                model.gp_priors.optimize_hyperparameters(model.trial_temporal_pseudo_observation, model.trial_temporal_pseudo_cov, n_iter=n_iter, lr=lr, variables='warp_scale')


    if ite == model.fit_params.ite_max - 1:  # metrics (LPD dominates the run time) only at the last iteration
        record_metrics(model, eval_tensor, heldout_mask, heldout_name)
    if ite % print_every == 0:
        model.results.setdefault('ard_a', []).append(float(model.priors.a_shared))
        model.results.setdefault('ard_b', []).append(float(model.priors.b_shared))


        # warping params
        model.results['a'].append(model.gp_priors.warping_funcs.a)
        model.results['b'].append(model.gp_priors.warping_funcs.b)
        model.results['c'].append(model.gp_priors.warping_funcs.c)
        model.results['scale_a'].append(model.gp_priors.warping_funcs.scale_a)
        model.results['scale_b'].append(model.gp_priors.warping_funcs.scale_b)

        model.results['lengthscale'].append(
            [ model.gp_priors.kernel.vars()[f'(Independent).kernel{r}(Matern32).transformed_lengthscale'].item() for r in range(model.rank) ]
        )


def vbgcp_callback(model, ite, eval_tensor=None, heldout_mask=None, heldout_name='test', print_every=10):
    if getattr(model, 'results', None) is None:
        model.results = dict(
            a=[],
            b=[],
            lengthscale=[],
        )

    if ite == model.fit_params.ite_max - 1:  # metrics (LPD dominates the run time) only at the last iteration
        record_metrics(model, eval_tensor, heldout_mask, heldout_name)
    if ite % print_every == 0:
        model.results.setdefault('ard_a', []).append(float(model.priors.a_shared))
        model.results.setdefault('ard_b', []).append(float(model.priors.b_shared))


def train_model(args):
    np.random.seed(args.seed)

    eval_tensor, observed_tensor, observed_data, heldout_mask, heldout_name = load_data(args)
    fit_params = construct_fit_params(args, observed_tensor, observed_data=observed_data)


    if args.model == 'vbgcp':
        model = VBGCPTensor(observed_tensor.shape, args.rank, shape_param=None, fit_params=fit_params,
                            priors=VBGCPPriors(fit_params, a_shared=args.ard_a, b_shared=args.ard_b, ard_hyperopt=args.ard_hyperopt, ard_hyperopt_lr=args.ard_hyperopt_lr))
        model.variational_inference(observed_tensor, callback=partial(
            vbgcp_callback,
            eval_tensor=eval_tensor, heldout_mask=heldout_mask, heldout_name=heldout_name,
            print_every=args.print_every)
        )
        model.results['name'] = 'VBGCP'
    elif args.model == 'tted':
        staged_start = args.staged_start if args.warp and any(args.staged_start) else None
        if staged_start:  # phase 1: trial factor fixed at 1, identity warps; the callback releases them
            fit_params.fit_factors_dim = np.array([False, True, True])
        callback = partial(time_warped_training_callback,
                    staged_start=staged_start,
                    optimize_kernels=args.kernel,
                    optimize_warps=args.warp,
                    optimize_warp_scale=args.penalty,
                    warp_scale_every=args.warp_scale_every,
                    newton=args.newton,
                    newton_after=args.newton_after,
                    mstep_after=args.mstep_after,
                    adam_backtracks=args.adam_backtracks,
                    n_iter=args.m_iter,
                    lr=args.lr,
                    eval_tensor=eval_tensor, heldout_mask=heldout_mask, heldout_name=heldout_name,
                    print_every=args.print_every
                    )

        model = TimeWarpedVBGCPTensor(
            observed_tensor.shape,
            args.rank,
            fit_params=fit_params,
            priors=VBGCPPriors(fit_params, a_shared=args.ard_a, b_shared=args.ard_b, ard_hyperopt=args.ard_hyperopt, ard_hyperopt_lr=args.ard_hyperopt_lr),
            warping_scale_a=args.warping_scale_a,
            warping_scale_b=args.warping_scale_b,
            warping_func_type=args.warping_func_type,
            trainable_warping_functions=args.warp,
            include_warping_penalty=args.penalty,
            reference_index=args.reference_index,
            fix_reference_index=args.fix_reference_index,
            gp_inference=args.gp_inference,
            max_shift=args.max_shift)


        model.variational_inference(observed_tensor, callback=callback)

        model.results['name'] = 'TTeD' if args.warp else 'TTeD[no-warp]'

    model.results['factors_mean'] = model.posteriors.factors_mean
    model.results['factors_variance'] = model.posteriors.factors_variance

    model.results['offset_fit'] = model.posteriors.offset_mean
    model.results['offset_variance'] = model.posteriors.offset_variance
    model.results['shape_param'] = model.shape_param_tot
    model.results['loss'] = model.loss_tot

    return model.results


def get_argparser():
    parser = argparse.ArgumentParser(description="Tensor Decomposition")

    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--iter', type=int, default=100, help='max #iterations')
    parser.add_argument('--m_iter', type=int, default=10, help='M-step #iterations')
    parser.add_argument('--rank', type=int, default=10, help='tensor rank')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--print_every', type=int, default=20, help='Print status every X iterations')

    parser.add_argument('--data_path', type=str, default=None, help='Data source')
    parser.add_argument('--prefix', type=str, default="", help='result prefix')
    parser.add_argument('--output_dir', type=str, default=None, help='output dir')


    parser.add_argument('--offset', default=True, action=argparse.BooleanOptionalAction, help='Include offset')
    parser.add_argument('--ard', default=True, action=argparse.BooleanOptionalAction, help='ARD')
    parser.add_argument('--ard_a', type=float, default=1., help='With --ard: shape a of the Gamma prior on each component\'s shared precision (prior mean a/b)')
    parser.add_argument('--ard_b', type=float, default=100., help='With --ard: rate b of the Gamma prior on each component\'s shared precision')
    parser.add_argument('--ard_hyperopt', type=str, default='none', choices=['none', 'b', 'ab'], help='With --ard: learn the Gamma prior by empirical Bayes -- b (closed form), or a and b (Minka\'s Newton method for a); --ard_a/--ard_b are the initial values')
    parser.add_argument('--ard_hyperopt_lr', type=float, default=0.01, help='With --ard_hyperopt: a and b move this fraction of the way (in log space) towards each new estimate; 1 = no damping')
    parser.add_argument('--warp', default=True, action=argparse.BooleanOptionalAction, help='Enable warping funcs')
    parser.add_argument('--kernel', default=True, action=argparse.BooleanOptionalAction, help='Enable GP kernel optimization')
    parser.add_argument('--penalty', default=False, action=argparse.BooleanOptionalAction, help='Include warping penalty')
    parser.add_argument('--newton', default=False, action=argparse.BooleanOptionalAction, help='[EXPERIMENTAL] Newton-CG updates for the kernel lengthscales and warps instead of Adam')
    parser.add_argument('--newton_after', type=int, default=0, help='With --newton: use Adam until this iteration, then Newton-CG')
    parser.add_argument('--max_shift', type=float, default=0.2, help='kumaraswamy+shift: largest shift of a trial, as a fraction of the trial length (c in (0, 1) maps to +/- max_shift)')
    parser.add_argument('--holdout', type=str, default='random', choices=['random'], help='Held-out entries: random cells (fraction 1 - --observed_pct); the only option, kept so existing commands and run-folder names stay valid')
    parser.add_argument('--val_pct', type=float, default=0., help='Model selection: fraction of all cells held out for validation, drawn from the training cells; the fit uses the rest and only these cells are scored (masked_val_*), test cells are neither fitted nor scored. 0 (default): no validation, score the test cells')
    parser.add_argument('--mstep_after', type=int, default=0, help='Skip all hyperparameter (warp/lengthscale) updates before this iteration')
    parser.add_argument('--staged_start', type=int, nargs=2, default=[100, 100], metavar=('WARP_ITER', 'TRIAL_ITER'), help='TTeD: trial factor fixed at 1 and identity warps until WARP_ITER; then warps on; trial factors fitted from TRIAL_ITER. 0 0: off (random start); ignored with --no-warp')
    parser.add_argument('--adam_backtracks', type=int, default=10, help='Adam M-step: before reverting a step that raised the energy, try up to this many halvings of it (0: revert straight away, the old behaviour)')


    parser.add_argument('--warping_scale_a', type=float, default=1.0, help='Warping scale a -- log transformed')
    parser.add_argument('--warping_scale_b', type=float, default=1.0, help='Warping scale b -- log transformed')
    parser.add_argument('--warp_scale_every', type=int, default=None, help='Update scale_a/scale_b every N iterations (requires --penalty); default of None keeps them fixed at --warping_scale_a/b')
    parser.add_argument('--warping_func_type', default="kumaraswamy", choices=['kumaraswamy', 'shift', 'kumaraswamy+shift'])
    parser.add_argument('--reference_index', type=int, default=0, help='Trial index used as the warp identifiability anchor')
    parser.add_argument('--fix_reference_index', default=True, action=argparse.BooleanOptionalAction, help='Keep --reference_index fixed (default); --no-fix_reference_index randomizes it during training')
    parser.add_argument('--gp_inference', default='kalman', choices=['kalman', 'batch'], help="Temporal GP inference for --model tted: 'kalman' (state-space filter/smoother) or 'batch' (exact dense GP, small-data reference)")

    parser.add_argument('--observed_pct', default=0.70, type=float, help='Fraction of cells used for training (random split); the rest, 1 - observed_pct, is the test set')
    parser.add_argument('--model', default='vbgcp', help='Training model')
    parser.add_argument('--dataset', default='mc_maze', help='Dataset')
    parser.add_argument('--test_run', default=False, help='Test run')

    return parser


if __name__ == '__main__':
    start_time = time.time()
    parser = get_argparser()

    args = parser.parse_args()

    results = train_model(args)
    results['args'] = args # add all arguments used for the run
    results['time_taken'] = time.time() - start_time

    print(f'Time taken {results["time_taken"]}')

    output_dir = args.output_dir
    save_dir = f'{output_dir}/{args.dataset}/{args.prefix}'


    os.makedirs(save_dir, exist_ok=True)

    result_pkl = f'{save_dir}/results.pkl'
    pickle.dump(results, open(result_pkl, 'wb'))


    # report notebook (results.ipynb) and its HTML
    input_notebook = './results_template.ipynb'

    if not args.test_run:
        output_notebook = f'{save_dir}/results.ipynb'
    else:
        output_notebook = './results.ipynb'

    html_output = f'{save_dir}/results.html'

    print(f'Input notebook: {input_notebook}\nOutput notebook: {output_notebook}\nHTML ouput: {html_output}')

    pm.execute_notebook(
        input_notebook,
        output_notebook,
        parameters={
            'result_pkl': os.path.abspath(result_pkl),
            'data_path': os.path.abspath(args.data_path)
        }
    )
    subprocess.call(['jupyter', 'nbconvert', '--to', 'html', '--output',
        os.path.abspath(html_output),
        os.path.abspath(output_notebook)
    ])
