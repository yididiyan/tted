"""Test (left column) and train (right column) LPD, DE and VE against rank (mean ± SEM over seeds, one line per model), with one shared legend,
at paper size: <out_dir>/rank_metrics.{png,pdf}, plus one file per panel
(<out_dir>/{test,train}_{lpd,de,r2}.{png,pdf}) and <out_dir>/test_legend.{png,pdf}. Same plotting as the comparison notebook (vbgcp.plot_utils.plot_line_comparsion). Runs without
test metrics (e.g. --val_pct validation runs) are skipped. DE and VE leave TimeShifted-TD out of the y-axis range
(it is still drawn) so the other models' differences stay visible.
usage: python plot_rank_metrics.py <results/<dataset>/<commit>> <out_dir> [--match <substring>]"""
import os, sys, re, glob, pickle, argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'python'))
sys.path.insert(0, os.path.join(here, '..', 'python', 'examples'))
from vbgcp.plot_utils import plot_line_comparsion
from results_tables import parse_model_key

parser = argparse.ArgumentParser()
parser.add_argument('run_dir'); parser.add_argument('out_dir'); parser.add_argument('--match', default=None)
args = parser.parse_args()
KEEP = tuple(f'masked_{split}_{m}' for split in ('test', 'train') for m in ('lpd', 'de', 'r2'))

results = {}
for path in sorted(glob.glob(os.path.join(args.run_dir, 'seed_*', 'results.pkl'))):
    name = os.path.basename(os.path.dirname(path))
    if args.match and args.match not in name:
        continue
    key = parse_model_key(name)
    r = pickle.load(open(path, 'rb'))
    if key is None or not any(k.startswith('masked_test_') for k in r):
        continue
    seed, rank = int(re.search(r'seed_(\d+)', name).group(1)), int(re.search(r'_rank_(\d+)', name).group(1))
    results.setdefault(seed, {}).setdefault(rank, {})[key] = {k: r[k] for k in KEEP if k in r}
ranks = sorted({r for s in results for r in results[s]})
results = {s: {r: results[s][r] for r in ranks} for s in sorted(results)}   # same rank order for every seed

plt.rcParams.update({'font.size': 14, 'axes.titlesize': 14, 'axes.labelsize': 14, 'xtick.labelsize': 12.5, 'ytick.labelsize': 12.5,   # drawn at 6.5 in wide
                     'legend.fontsize': 13, 'lines.linewidth': 1.0, 'axes.linewidth': 0.6, 'pdf.fonttype': 42,
                     'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm',   # LaTeX Computer Modern
                     'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False})        # cmr10 has no unicode minus
os.makedirs(args.out_dir, exist_ok=True)
fig, axes = plt.subplots(3, 2, figsize=(6.5, 7.8))
# plot_line_comparsion draws one whole figure: make its legend / layout / save / close no-ops to use it per panel
savefig = plt.savefig
plt.legend = plt.tight_layout = plt.savefig = plt.show = plt.close = lambda *a, **kw: None
panels = [(f'masked_{split}_{m}', f'{split.title()} {name}', zoom) for split in ('test', 'train')
          for m, name, zoom in (('lpd', 'LPD', None), ('de', 'DE', ['tensortools']), ('r2', 'VE', ['tensortools']))]
for ax, (metric, label, zoom) in zip(axes.T.flat, panels):   # test left, train right
    plt.sca(ax)
    plot_line_comparsion(results, metric, label, exclude_from_ylim=zoom,   # warp ablations are left to the table
                         models=['vbgcp', 'tted_nowarp', 'tted_kumaraswamy+shift', 'tensortools'])
entries = {l: h for ax in axes.flat for h, l in zip(*ax.get_legend_handles_labels())}   # union: TimeShifted-TD has no LPD
labels = sorted(entries, key=str.lower)
for ax in axes[:-1].flat:
    ax.set_xlabel('')
fig.legend([entries[l] for l in labels], labels, loc='lower center', ncol=2, frameon=False)
matplotlib.pyplot.Figure.tight_layout(fig, rect=[0, 0.085, 1, 1], pad=0.3, w_pad=1.0, h_pad=0.8)
for ext in ('png', 'pdf'):
    out = os.path.join(args.out_dir, 'rank_metrics.' + ext)
    fig.savefig(out, dpi=300)
    print('wrote', out)

def save(fig, name):
    for ext in ('png', 'pdf'):
        out = os.path.join(args.out_dir, f'{name}.{ext}')
        fig.savefig(out, dpi=300)
        print('wrote', out)

plt.rcParams.update({'font.size': 11, 'axes.labelsize': 11, 'xtick.labelsize': 10, 'ytick.labelsize': 10})
for metric, label, zoom in panels:
    fig = plt.figure(figsize=(2.1, 1.9))
    plot_line_comparsion(results, metric, label, exclude_from_ylim=zoom,
                         models=['vbgcp', 'tted_nowarp', 'tted_kumaraswamy+shift', 'tensortools'])
    matplotlib.pyplot.Figure.tight_layout(fig, pad=0.3)
    save(fig, metric.replace('masked_', ''))
fig = plt.figure(figsize=(6.5, 0.3))
fig.legend([entries[l] for l in labels], labels, loc='center', ncol=4, frameon=False, fontsize=10)
save(fig, 'test_legend')
