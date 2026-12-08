import matplotlib.pyplot as plt
import numpy as np
from vbgcp.components import vectorized_kumaraswamy_cdf




LABELS = {
    'vbgcp': 'VBGCP',
    'tted_nowarp': 'TTeD[no-warp]',
    'tted_shift': 'TTeD[shift]',
    'tted_kumaraswamy': 'TTeD[kumaraswamy]',
    'tted_kumaraswamy+shift': 'TTeD',
    'tensortools': 'TimeShifted-TD'
}


COLORS = ['tab:blue','tab:orange','tab:green','tab:red','tab:purple','tab:brown','tab:pink','tab:gray','tab:olive','tab:cyan']

MODEL_COLORS = {
    'vbgcp': 'tab:red',
    'tted': 'tab:blue',
    'tted_nowarp': 'tab:blue',
    'tensortools': 'tab:orange',
}



def run_max_shift(results):
    """max_shift a run was fit with; runs before --max_shift was recorded used 0.2"""
    return getattr(results['args'], 'max_shift', 0.2)


def plot_warping_function(a, b, max_shift, c=None, title='Learned Warping Function'):
    pts = np.linspace(0, 1, 100)[:, None]
    
    n_funcs = len(a)
    cmap = plt.get_cmap('Reds')
    colors = [cmap(i) for i in np.linspace(0, 1, n_funcs)] if n_funcs > 10 else COLORS
    
    translated_pts = np.array(vectorized_kumaraswamy_cdf(pts, a, b, c, max_shift=max_shift))
    
    plt.figure()
    for i in range(n_funcs):
        plt.plot(pts[:, 0], translated_pts[:, i], color=colors[i])
        
    plt.xlabel('Per-trial time ')
    plt.ylabel('Aligned Time')
    plt.title(title)
    plt.grid()
    plt.plot([0, 1], [0, 1], 'k--', label='Reference')
    plt.legend()



def plot_results_summary(results):
    fig2 = plt.figure(figsize=(25, 4))
    plt.subplot(1, 5, 1)
    plt.plot(results['shape_param'], label='model')
    
    plt.legend()
    plt.title('Shape Param')
    plt.xlabel('Iterations')

    plt.subplot(1, 5, 2)
    plt.plot(results['loss'], label='model')
    plt.legend()
    plt.xlabel('Iterations')
    plt.title('Loss')

    plt.subplot(1, 5, 3)
    if 'masked_test_lpd' in results:
        plt.plot(results['masked_test_lpd'], label='test')
        if 'masked_train_lpd' in results: plt.plot(results['masked_train_lpd'], label='train')
        
        plt.xlabel('Iterations')
        plt.title('Log predictive density')
        plt.legend()
    

    plt.subplot(1, 5, 4)
    if 'masked_test_r2' in results: 
        plt.plot(results['masked_test_r2'], label='test')
        if 'masked_train_r2' in results: plt.plot(results['masked_train_r2'], label='train')

        plt.xlabel('Iterations')
        plt.title('R2')
        plt.legend()
    

    plt.subplot(1, 5, 5)
    if 'masked_test_de' in results: 
        plt.plot(results['masked_test_de'], label='test')
        if 'masked_train_de' in results: plt.plot(results['masked_train_de'], label='train')

        plt.xlabel('Iterations')
        plt.title('Deviance')
        plt.legend()
    

    fig2.suptitle('Fit Summary', fontsize=16)



def plot_line_comparsion(results, variable_name, ylabel, exclude_from_ylim=None, models=None, filename_suffix=None, **kwargs):
    """
    exclude_from_ylim: optional iterable of model_type keys that are still
    plotted (with their real, unmodified values -- never frozen/flattened)
    but excluded when auto-scaling the y-axis -- use this when one method
    (e.g. tensortools, whose fit degrades at higher ranks) would otherwise
    compress the interesting differences among the other methods into a
    small band. Its rank=1 (first) point is always still counted toward the
    axis range regardless, so its actual starting value is never itself
    cropped -- only its later, typically worse, values can end up outside
    the range. Points that fall outside the resulting range are simply
    clipped by the axis limits (no arrow/value annotation).

    models: optional iterable of model_type keys to restrict the plot to
    (e.g. a focused subset instead of every variant present in `results`).
    Defaults to every model_type found in `results`.

    filename_suffix: optional string appended to the saved filename instead
    of the default ('_zoomed' when exclude_from_ylim is set, else none) --
    use this to avoid overwriting a previous plot of the same variable_name
    (e.g. a focused-subset version alongside the full comparison).
    """
    exclude_from_ylim = set(exclude_from_ylim or [])

    seeds = list(results.keys())
    ranks = list(results[seeds[0]].keys())

    model_types = list(dict.fromkeys(m for s in seeds for r_ in ranks for m in results[s][r_]))
    if models is not None:
        models = set(models)
        model_types = [m for m in model_types if m in models]
    model_types = sorted(model_types, key=lambda m: LABELS.get(m, m).lower())   # alphabetical legend
    extra_colors = iter(c for c in COLORS if c not in MODEL_COLORS.values())

    def seed_values(r_, model_type):
        # seeds that have this model/metric at this rank (a failed job leaves a gap)
        vals = [results[s][r_].get(model_type, {}).get(variable_name) for s in seeds]
        return [v[-1] if isinstance(v, (list, np.ndarray)) else v for v in vals if v is not None]

    ylim_bounds = []
    for model_type in model_types:
        vals = [seed_values(r_, model_type) for r_ in ranks]
        if not any(vals):  # e.g. TimeShifted-TD has no LPD
            continue
        means = [np.mean(v) if v else np.nan for v in vals]
        errs = [np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0. for v in vals]  # SEM across seeds

        color = MODEL_COLORS.get(model_type) or next(extra_colors)
        linestyle = ':' if 'nowarp' in model_type else '-'
        label = LABELS.get(model_type, model_type)

        plt.errorbar(ranks, means, yerr=errs, color=color, linestyle=linestyle,
                    label=label, capsize=3)

        if model_type not in exclude_from_ylim:
            ylim_bounds.extend(m - e for m, e in zip(means, errs))
            ylim_bounds.extend(m + e for m, e in zip(means, errs))
        else:
            # still counted at rank=1 (ranks[0]) even though excluded --
            # a model's actual starting value shouldn't itself get cropped
            # by the zoom just because its later (e.g. declining) values are
            # excluded from setting the range
            ylim_bounds.append(means[0] - errs[0])
            ylim_bounds.append(means[0] + errs[0])

    plt.legend(loc='lower right')
    plt.ylabel(ylabel)
    plt.xlabel('Rank')
    plt.xticks(ranks, ranks)   # ranks at their values, so the spacing is proportional

    if exclude_from_ylim and ylim_bounds:
        lo, hi = np.nanmin(ylim_bounds), np.nanmax(ylim_bounds)
        pad = 0.05 * (hi - lo) if hi > lo else (0.05 * abs(hi) or 0.05)
        plt.ylim(lo - pad, hi + pad)

    plt.tight_layout()
    if filename_suffix is None:
        filename_suffix = '_zoomed' if exclude_from_ylim else ''
    plt.savefig(f'{variable_name}{filename_suffix}.pdf', dpi=300)
    plt.show()
    plt.close()