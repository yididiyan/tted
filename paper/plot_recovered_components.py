"""Recovered vs true components on a synthetic dataset with stored true factors: rows = all fitted components, columns =
neuron, time and trial factors. The truth is padded with zero components up to the fitted rank and matched one-to-one
(Hungarian matching on the product of the |cosine| of the neuron, trial and trial-by-time factors; pruned components score 0). Rows: true components, then kept
extras by size; pruned extras are not drawn (their count is printed, for the caption). Factors are standardised (mean 0, sd 1) and sign-aligned to the truth; extras are then
scaled by their size relative to the largest component; pruned fits and padded true components are drawn as zeros.
Time column: one colour per trial, true (solid) vs inferred (dashed); models with one shared time factor (no-warp,
VBGCP) draw a single dashed curve. TimeShifted-TD has no ARD, so nothing is pruned.
Drawn to sit two side by side on a page (drawn 3.6 in wide at 8-9 pt: included at 0.49\\textwidth it prints at about 7-8 pt); no figure title (the caption's job), <title> is only printed. .pdf <out> gives vector output.
usage: python plot_recovered_components.py <results.pkl> <data.pkl> <out.png> <title>"""
import sys, pickle
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,   # half of \\textwidth = 6.5 in
                     'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.pad': 1.5, 'ytick.major.pad': 1,
                     'legend.fontsize': 9, 'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm',
                     'axes.linewidth': 0.39, 'xtick.major.width': 0.52, 'ytick.major.width': 0.52,   # shown enlarged 1.55x in the report: widths scaled down to match
                     'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False, 'pdf.fonttype': 42})

res_path, data_path, out, title = sys.argv[1:5]
r = pickle.load(open(res_path, 'rb'))
Tk, Tt, Tn = (np.asarray(f, float) for f in pickle.load(open(data_path, 'rb'))['factors'])   # (K,R*), (K,T,R*), (N,R*)
if 'v_s' in r:                  # TimeShifted-TD: factors (R,N), (R,K), (R,T); time factor shifted per trial, periodic; neuron shifts (< 1 bin) ignored
    u, v, w = (np.asarray(f, float) for f in r['factors'])
    bins = np.arange(w.shape[1])
    Fk, Fn = v.T, u.T
    Ft = np.array([[np.interp(bins - d, bins, w[c], period=len(bins)) for d in r['v_s'][c]] for c in range(len(w))]).transpose(2, 1, 0)
else:
    Fk, Ft, Fn = (np.asarray(f, float) for f in r['factors_mean'])                           # (K,R), (T,K,R) or (T,R), (N,R)
R = Fk.shape[1]
per_trial = Ft.ndim == 3
size = np.linalg.norm(Fk, axis=0) * np.linalg.norm(Ft.reshape(-1, R), axis=0) * np.linalg.norm(Fn, axis=0)
kept = np.flatnonzero(size > 1e-3 * size.max())
unit = lambda M: M / np.linalg.norm(M, axis=0, keepdims=True)
n_true = Tn.shape[1]
assert R >= n_true, 'fitted rank below the true rank: nothing to pad'
cos = np.zeros((R, R))                                                        # (true padded with zeros) x fitted
Fkt = Ft.transpose(1, 0, 2) if per_trial else np.broadcast_to(Ft, (len(Tk), *Ft.shape))        # (K,T,R)
modes = ((Tn, Fn), (Tk, Fk), (Tt.reshape(-1, n_true), Fkt.reshape(-1, R)))
cos[np.ix_(range(n_true), kept)] = np.prod([np.abs(unit(a).T @ unit(b[:, kept])) for a, b in modes], axis=0)
match = linear_sum_assignment(-cos)[1]
extra = sorted(match[n_true:], key=lambda m: (m not in kept, -size[m]))       # kept extras by size, then pruned
cols = list(match[:n_true]) + [m for m in extra if m in kept]            # pruned extras are left to the caption
z = lambda x: (x - x.mean()) / (x.std() + 1e-12)
K, T = Tt.shape[0], Tt.shape[1]
colors = plt.get_cmap('tab10')
h = min(1.1 * len(cols) + 0.5, 7.6)
fig, axes = plt.subplots(len(cols), 3, figsize=(3.6, h), squeeze=False, sharex='col', sharey='col')
zero = lambda M: np.zeros((M.shape[0], R - n_true))
Tn, Tk = np.hstack([Tn, zero(Tn)]), np.hstack([Tk, zero(Tk)])
Tt = np.concatenate([Tt, np.zeros((K, T, R - n_true))], axis=2)
for i, m in enumerate(cols):
    true_r, on = i, m in kept
    amp = on * (1. if i < n_true else size[m] / size.max())     # extras at their relative size, pruned at zero
    sign = np.sign(np.dot(Tn[:, true_r], Fn[:, m])) or 1.
    # neuron factor
    ax = axes[i, 0]
    ax.plot(z(Tn[:, true_r]), color='k', lw=0.5, label='true')
    ax.plot(z(sign * Fn[:, m]) * amp, color='tab:blue', lw=0.45, ls='--', label='inferred')
    if not i:
        ax.set_title('Neurons')
    ax.set_ylabel(f'$r = {i + 1}$')
    note = '' if i < n_true and on else ('pruned' if not on else f'{100 * size[m] / size.max():.0f}% of largest')
    if note: ax.text(0.02, 0.96, note, transform=ax.transAxes, va='top', fontsize=8, bbox=dict(fc='white', ec='none', alpha=0.8, pad=1))
    # time factor: standardise each over all trials and bins (the trial factor carries the trial-to-trial scale)
    ax = axes[i, 1]
    true_t = z(Tt[:, :, true_r])                                                              # (K, T)
    fit_t = Ft[:, :, m].T if per_trial else np.broadcast_to(Ft[:, m][None, :], (K, T))       # (K, T)
    tsign = np.sign(np.sum(true_t * fit_t)) or 1.
    fit_t = z(tsign * fit_t) * amp
    for k in range(K):
        ax.plot(true_t[k], color=colors(k % 10), lw=0.58)
        if per_trial:
            ax.plot(fit_t[k], color=colors(k % 10), lw=0.5, ls='--')
    if not per_trial:
        ax.plot(fit_t[0], color='k', lw=0.77, ls='--')
    if not i:
        ax.set_title('Time')
    # trial factor
    ax = axes[i, 2]
    ksign = np.sign(np.dot(Tk[:, true_r], Fk[:, m])) or 1.
    ax.plot(z(Tk[:, true_r]), 'o-', color='k', lw=0.5, ms=1.2, mew=0.64)
    ax.plot(z(ksign * Fk[:, m]) * amp, 's--', color='tab:blue', lw=0.45, ms=1.2, mew=0.64)
    if not i:
        ax.set_title('Trials')
for ax in axes.ravel():
    ax.grid(alpha=0.3, lw=0.32)
for ax in axes[:, 0]:                                                          # room for the note above the traces
    ax.set_ylim(-3.5, 5)
for ax, lab in zip(axes[-1], ['neuron', 'time bin', 'trial']):
    ax.set_xlabel(lab)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False)
loc = matplotlib.ticker.MaxNLocator
for ax in axes.ravel():
    ax.yaxis.set_major_locator(loc(3, integer=True))
for ax, step in zip(axes[-1], (50, 100, max(1, (K - 1) // 2))):
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(step))
fig.supylabel('Components', x=0.01, fontsize=10)
fig.tight_layout(rect=[0, 0.2 / h, 1, 1], pad=0.2, w_pad=0.2, h_pad=0.2); fig.savefig(out, dpi=300)
print('wrote', out, '|', title, '| kept', len(kept), '| pruned', R - len(kept), 'of', R, '| rows', len(cols), '| matched', [(i + 1, int(m) + 1, bool(m in kept)) for i, m in enumerate(cols[:n_true])])
corr = lambda a, b: abs(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])
for i, m in enumerate(cols[:n_true]):
    if m in kept:
        fit_t = Ft[:, :, m] if per_trial else np.broadcast_to(Ft[:, m][:, None], Tt.shape[:2][::-1]).copy()
        print(f'  true {i + 1}: |corr| neuron {corr(Tn[:, i], Fn[:, m]):.2f}, trial {corr(Tk[:, i], Fk[:, m]):.2f}, time {corr(Tt[:, :, i].T, fit_t):.2f}'
              + (f" | trial shifts {r['v_s'][m].min():.1f} to {r['v_s'][m].max():.1f} bins" if 'v_s' in r else ''))
