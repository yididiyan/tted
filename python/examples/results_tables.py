"""
Markdown and LaTeX tables of final masked test/train metrics (LPD, DE, VE) for one results/<dataset>/<commit>/
folder: rows are models, columns are ranks, cells are mean ± SEM over seeds, best per column in bold, "--" if a
model lacks the metric (TimeShifted-TD has no LPD).

usage (from python/examples):
    python results_tables.py <results/<dataset>/<commit>> [--iter N] [--models ...] [--match <substring>]
                             [--heldout test|val]
writes <run_dir>/tables_iter_<N>[_val][_<match>].md and .tex
"""
import os
import re
import glob
import pickle
import argparse

import numpy as np

from vbgcp.plot_utils import LABELS

METRICS = [
    ('log predictive density', 'lpd', 5),
    ('deviance explained', 'de', 4),
    ('variance explained', 'r2', 4),
]

def parse_model_key(dirname):
    """model key (as in vbgcp.plot_utils.LABELS) from a run directory name, in any flag order; None if unknown"""
    name = f'_{dirname}_'
    found = re.search(r'_model_(vbgcp|tensortools|tted)_', name)
    if found is None:
        return None
    model = found.group(1)
    if model != 'tted':
        return model
    if '_nowarp_' in name:
        return 'tted_nowarp'
    m = re.search(r'_warping_func_type_(kumaraswamy\+shift|kumaraswamy|shift)_', name)
    return f'tted_{m.group(1)}' if m else 'tted'


def final_value(results, key):
    """last value of a metric (a list per iteration, or a float for TimeShifted-TD), or None"""
    value = results.get(key)
    if value is None:
        return None
    return value[-1] if isinstance(value, (list, tuple)) else value


def load_runs(run_dir, n_iter, match=None, heldout='test'):
    """{(model_key, rank): {metric: [final value per seed]}}"""
    runs = {}
    for path in sorted(glob.glob(os.path.join(run_dir, '*', 'results.pkl'))):
        dirname = os.path.basename(os.path.dirname(path))
        if '_model_' not in dirname or f'_iter_{n_iter}_' not in f'_{dirname}_':
            continue
        if match is not None and match not in f'_{dirname}_':
            continue
        model = parse_model_key(dirname)
        if model is None:
            print(f'skipping {dirname}: unknown model')
            continue
        rank = int(re.search(r'_rank_(\d+)', dirname).group(1))
        results = pickle.load(open(path, 'rb'))
        if not any(k.startswith(f'masked_{heldout}_') for k in results):
            print(f'skipping {dirname}: no {heldout} metrics')  # e.g. validation runs next to the test runs
            continue
        entry = runs.setdefault((model, rank), {})
        for split in (heldout, 'train'):
            for _, key, _ in METRICS:
                value = final_value(results, f'masked_{split}_{key}')
                if value is not None:
                    entry.setdefault(f'{split}_{key}', []).append(value)
    return runs


def cell(values, decimals):
    mean = np.mean(values)
    if len(values) > 1:
        sem = np.std(values, ddof=1) / np.sqrt(len(values))
        return mean, f'{mean:.{decimals}f} ± {sem:.{decimals}f}'
    return mean, f'{mean:.{decimals}f}'


def build_table(runs, models, ranks, column, decimals):
    """rows of formatted cells, with the best model per rank marked"""
    cells = {m: {r: cell(runs[(m, r)][column], decimals) if column in runs.get((m, r), {}) else (None, '--')
                 for r in ranks} for m in models}
    best = {r: max((m for m in models if cells[m][r][0] is not None), key=lambda m: cells[m][r][0], default=None) for r in ranks}
    return {m: [(text, best[r] == m) for r in ranks for _, text in [cells[m][r]]] for m in models}


def markdown(table, models, ranks, title):
    lines = [f'**{title}**', '', '| Model | ' + ' | '.join(f'R = {r}' for r in ranks) + ' |',
             '|---|' + '---|' * len(ranks)]
    for m in models:
        row = [f'**{text}**' if is_best else text for text, is_best in table[m]]
        lines.append(f'| {LABELS.get(m, m)} | ' + ' | '.join(row) + ' |')
    return '\n'.join(lines)


def latex(table, models, ranks, title, label):
    lines = [r'\begin{table}[ht]', r'\centering', r'\caption{' + title.replace('_', r'\_') + '}', r'\label{' + label + '}',
             r'\begin{tabular}{l' + 'c' * len(ranks) + '}', r'\toprule',
             'Model & ' + ' & '.join(f'$R = {r}$' for r in ranks) + r' \\', r'\midrule']
    for m in models:
        row = [(r'\textbf{' + text + '}' if is_best else text).replace('±', r'$\pm$') for text, is_best in table[m]]
        lines.append(LABELS.get(m, m).replace('_', r'\_') + ' & ' + ' & '.join(row) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', help='results/<dataset>/<commit> directory')
    parser.add_argument('--iter', type=int, default=501, help='only runs with this --iter')
    parser.add_argument('--models', nargs='+', default=['tted_kumaraswamy+shift', 'tted_nowarp'], help='model keys, in row order')
    parser.add_argument('--match', default=None,
                        help='keep only run directories containing this substring (e.g. _ard_)')
    parser.add_argument('--heldout', default='test', choices=['test', 'val'],
                        help='held-out split to report: test, or val for validation (model-selection, --val_pct > 0) runs')
    args = parser.parse_args()

    runs = load_runs(args.run_dir, args.iter, args.match, args.heldout)
    assert runs, f'no runs with --iter {args.iter}' + (f' matching {args.match!r}' if args.match else '') + f' under {args.run_dir}'
    models = [m for m in args.models if any(k == m for k, _ in runs)]
    ranks = sorted({r for k, r in runs if k in models})
    n_seeds = {f'{m} R={r}': len(v.get(f'{args.heldout}_de', [])) for (m, r), v in sorted(runs.items()) if m in models}
    dataset, commit = os.path.normpath(args.run_dir).split(os.sep)[-2:]
    selection = f', runs matching {args.match!r}' if args.match else ''
    label_suffix = '_' + re.sub(r'[^A-Za-z0-9]+', '', args.match) if args.match else ''
    print(f'{dataset} @ {commit}, {args.iter} iterations{selection}: models {models}, ranks {ranks}')
    print(f'seeds per cell: {n_seeds}')

    md, tex = [f'# {dataset} @ {commit}, {args.iter} iterations{selection}', ''], []
    for split in (args.heldout, 'train'):
        for name, key, decimals in METRICS:
            title = f'Masked {split} {name} ({dataset}, {args.iter} iterations)'
            table = build_table(runs, models, ranks, f'{split}_{key}', decimals)
            md += [markdown(table, models, ranks, title), '']
            tex += [latex(table, models, ranks, title, f'tab:{dataset}_{split}_{key}{label_suffix}'), '']

    base = os.path.join(args.run_dir, f'tables_iter_{args.iter}' + ('_val' if args.heldout == 'val' else '')
                        + (f'_{args.match}' if args.match else ''))
    open(base + '.md', 'w').write('\n'.join(md))
    open(base + '.tex', 'w').write('% requires \\usepackage{booktabs}\n' + '\n'.join(tex))
    print(f'wrote {base}.md and {base}.tex')


if __name__ == '__main__':
    main()
