"""
ARD prior selection from validation runs (`--val_pct` > 0; older runs: `--validation`): for each model, the (ard_a, ard_b) with the best mean
validation LPD over seeds. Test data is never read: validation runs store only masked_val_* and masked_train_*.

usage (from python/examples):
    python select_ard_prior.py <results/<dataset>/<commit>> [--iter N] [--rank R]
writes <run_dir>/ard_selection_iter_<N>_rank_<R>.md
"""
import os
import re
import glob
import pickle
import argparse
from collections import defaultdict

import numpy as np

from results_tables import parse_model_key, final_value
from vbgcp.plot_utils import LABELS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', help='results/<dataset>/<commit> directory with validation runs')
    parser.add_argument('--iter', type=int, default=501)
    parser.add_argument('--rank', type=int, default=10)
    args = parser.parse_args()

    runs = defaultdict(lambda: defaultdict(list))  # model -> (a, b) -> [(seed, val_lpd)]
    for path in sorted(glob.glob(os.path.join(args.run_dir, '*', 'results.pkl'))):
        name = f'_{os.path.basename(os.path.dirname(path))}_'
        if ('_validation_' not in name and '_val_pct_' not in name) or f'_iter_{args.iter}_' not in name or f'_rank_{args.rank}_' not in name:
            continue
        model = parse_model_key(name.strip('_'))
        if model is None or model == 'tensortools':
            continue
        results = pickle.load(open(path, 'rb'))
        lpd = final_value(results, 'masked_val_lpd')
        assert 'masked_test_lpd' not in results, f'{path}: a validation run with test metrics'
        prior = (results['args'].ard_a, results['args'].ard_b)
        seed = int(re.search(r'_seed_(\d+)_', name).group(1))
        runs[model][prior].append((seed, lpd))
    assert runs, f'no validation runs with --iter {args.iter} --rank {args.rank} under {args.run_dir}'

    lines = [f'# ARD prior selection: {args.run_dir}, rank {args.rank}, {args.iter} iterations', '',
             'Validation LPD (mean ± SEM over seeds).', '']
    for model, priors in sorted(runs.items()):
        lines += [f'## {LABELS.get(model, model)}', '', '| a | b | a/b | val LPD | seeds |',
                  '|---|---|---|---|---|']
        scores = {}
        for (a, b), rows in sorted(priors.items(), key=lambda kv: kv[0][0] / kv[0][1]):
            lpd = np.array([r[1] for r in rows], float)
            sem = lpd.std(ddof=1) / np.sqrt(len(lpd)) if len(lpd) > 1 else float('nan')
            scores[(a, b)] = lpd.mean() if np.isfinite(lpd).all() else -np.inf
            lines.append(f'| {a:g} | {b:g} | {a / b:g} | {lpd.mean():.5f} ± {sem:.5f} | {sorted(r[0] for r in rows)} |')
        best = max(scores, key=scores.get)
        lines += ['', f'**Selected:** `--ard_a {best[0]:g} --ard_b {best[1]:g}`', '']
        print(f'{LABELS.get(model, model):20s} selected a={best[0]:g}, b={best[1]:g}')

    out = os.path.join(args.run_dir, f'ard_selection_iter_{args.iter}_rank_{args.rank}.md')
    open(out, 'w').write('\n'.join(lines))
    print('wrote', out)


if __name__ == '__main__':
    main()
