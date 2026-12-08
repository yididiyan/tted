"""Alignment figures for all datasets, one layout: a column for the raw data and one per run, trials sorted in every column by the first run's
fitted mean delay; trial-resolved panels (spike rasters of the 5 most active neurons, or the LFP) above a summary row.
  olfaction, ofc, rat : behavioural events as dots; summary = histograms of the mapped events with their IQR;
                    olfaction also has the trial-averaged rate (3.85 ms bins, as fitted) under each raster.
  primate        : trial-averaged rate under each raster (10 ms bins, as fitted); summary = rate over all neurons; also writes <out>_population.
  primate_lfp    : 10-30 Hz LFP warped with the spike-fitted warps; summary = trial average and the 95% range with warps shuffled across trials.
TTeD variants: t -> warp_k(t) (vectorized_kumaraswamy_cdf with the run's max_shift); TimeShifted-TD (rank 1): t -> t - v_s[k] bins, wrapped around the window as in the model.
Prints the numbers quoted in the paper, including shuffled-warp controls. OFC times assume 0.1 ms ticks.
usage: python plot_alignment.py <olfaction|ofc|rat|primate|primate_lfp> <out.png> <label>=<results.pkl> [...]"""
import os, sys, pickle
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.signal import butter, sosfiltfilt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'python'))
from vbgcp.components import vectorized_kumaraswamy_cdf
DATA = os.path.join(HERE, '..', '..', 'datasets')
plt.rcParams.update({'font.size': 14, 'axes.titlesize': 14, 'axes.labelsize': 14, 'xtick.labelsize': 12.5, 'ytick.labelsize': 12.5,   # drawn at 6.5 in wide
                     'legend.fontsize': 13, 'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'axes.linewidth': 0.6,
                     'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False, 'pdf.fonttype': 42})
N_NEURONS = 5
kind, out = sys.argv[1:3]
args = [a.rsplit('=', 1) for a in sys.argv[3:]]                  # labels may contain '=' (e.g. "R = 1"); paths don't
GRID = np.linspace(0, 1, 2001)


def time_map(path, grid=GRID):                                   # (W (grid, K): trial time -> aligned time, as window fractions; periodic?)
    r = pickle.load(open(path, 'rb'))
    if 'v_s' in r:
        v = np.asarray(r['v_s'])
        assert len(v) == 1, 'TimeShifted-TD has one shift per trial only at rank 1'
        return grid[:, None] - v[0] / np.shape(r['factors'][2])[-1], True
    ms = getattr(r['args'], 'max_shift', 0.2)
    return np.asarray(vectorized_kumaraswamy_cdf(grid[:, None], *(np.ravel(r[p][-1]).astype(float) for p in 'abc'), max_shift=ms)), False


def mapped(warp, x, trial, perm):                                # times x of trials `trial`, through the warp of trial perm[trial]
    W, periodic = warp
    u = np.empty_like(x, dtype=float)
    for j in range(W.shape[1]):
        m = trial == j; u[m] = np.interp(x[m], GRID, W[:, perm[j]])
    return u % 1 if periodic else u


assert np.allclose(mapped((GRID[:, None] - 0.25, True), np.array([0.1, 0.6]), np.zeros(2), [0]), [0.85, 0.35])


def delay_rank(W, grid=GRID):                                    # row of each trial
    return np.argsort(np.argsort((W - grid[:, None]).mean(0), kind='stable'))


def frame(titles, heights):
    fig, axes = plt.subplots(len(heights), len(titles), figsize=(6.5, sum(heights) + 0.8), sharex=True, squeeze=False,
                             gridspec_kw=dict(height_ratios=heights))
    for ax, title in zip(axes[0], titles):
        ax.set_title(title.replace('TimeShifted-TD (', 'TimeShifted-\nTD ('))
    return fig, axes


def finish(fig, axes, trial_rows, K, xlim, xticks, xlabel, handles, out):
    for i, row in enumerate(axes):
        lims = [a.get_ylim() for a in row]
        for j, a in enumerate(row):
            if i in trial_rows:                                  # boxed, trials from the top
                a.set_ylim(K, -1); a.set_yticks([0, K])
            else:                                                # left and bottom axes, same range in every column
                a.set_ylim(min(l[0] for l in lims), max(l[1] for l in lims)); a.spines[['top', 'right']].set_visible(False)
            a.tick_params(labelleft=j == 0)
    for a in axes[-1]:
        a.set_xlim(*xlim); a.set_xticks(xticks); a.set_xlabel(xlabel)
    fig.align_ylabels(axes[:, 0])
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False)
    fig.tight_layout(pad=0.3, w_pad=1.0, h_pad=0.3, rect=[0, 0.45 / fig.get_figheight(), 1, 1])
    save(fig, out)


def save(fig, out):
    for p in (out, out.rsplit('.', 1)[0] + '.pdf'):
        fig.savefig(p, dpi=300); print('wrote', p)


dot = lambda label, color: Line2D([], [], ls='', marker='o', ms=6, color=color, label=label)


def event_data():
    """spikes and events as fractions of the window; `scale`/`offset` map a fraction to the displayed time"""
    if kind == 'olfaction':
        Z = np.load(os.path.join(DATA, 'olfaction', 'pinene_data.npz'))
        tmin, tmax = float(Z['tmin']), float(Z['tmax']); span = tmax - tmin
        return dict(K=len(Z['sniff_onsets']), t=(Z['spiketimes'] - tmin) / span, k=Z['trials'], n=Z['neuron_ids'],
                    events=[('sniff onset', (Z['sniff_onsets'] - tmin) / span, 'tab:blue')], offset=tmin, scale=span, ms=span,
                    xlim=(tmin - 100, tmax + 100), xticks=[tmin, (tmin + tmax) / 2, tmax], xlabel='time (ms)',
                    bins=np.linspace(tmin - 100, tmax + 100, 51), sizes=(0.5, 2.0),
                    bw=span / pickle.load(open(os.path.join(DATA, 'preprocessed', 'olfaction_pinene_nbins130.pkl'), 'rb'))['data'].shape[1])
    if kind == 'rat':
        Z = np.load(os.path.join(DATA, 'rat_motor_cortex', 'motor_ctx_data.npz'))
        X = pickle.load(open(os.path.join(DATA, 'preprocessed', 'rat_motor_cortex_10.pkl'), 'rb'))['data']
        K = len(X)
        assert np.array_equal(X.sum((1, 2)), np.bincount(Z['trial_ids'], minlength=K)), 'trial order does not match the tensor'
        return dict(K=K, t=Z['spiketimes'] / 2000, k=Z['trial_ids'], n=Z['neuron_ids'],
                    events=[('tap 1', Z['tap1'] / 2000, 'tab:blue'), ('tap 2', Z['tap2'] / 2000, 'tab:red')],
                    offset=0, scale=2000, ms=2000, xlim=(0, 2000), xticks=[0, 1000, 2000], xlabel='time (ms)',
                    bins=np.linspace(0, 2000, 101), sizes=(0.05, 0.3), ymax=450)   # clips the raw tap 1 bar
    Z = np.load(os.path.join(DATA, 'orbitofrontal_cortex', 'ofc2_data.npz'))
    M = np.load(os.path.join(DATA, 'orbitofrontal_cortex', 'ofc2_metadata.npz'))
    X = pickle.load(open(os.path.join(DATA, 'preprocessed', 'ofc2_100.pkl'), 'rb'))['data']
    K, order = len(X), np.argsort(M['water_on'])                 # tensor row k = raw trial order[k] (preprocessing/affinewarp.ipynb)
    assert np.array_equal(X.sum((1, 2)), np.bincount(Z['trials'], minlength=K)[order]), 'trial order does not match the tensor'
    return dict(K=K, t=Z['times'] / 6e4, k=np.argsort(order)[Z['trials']], n=Z['neurons'],
                events=[(e.replace('_', ' '), M[e][order] / 6e4, c)      # cmr10 has no underscore
                        for e, c in (('odor_out', 'tab:blue'), ('water_in', 'tab:red'), ('water_on', 'tab:green'))],
                offset=0, scale=6, ms=6000, xlim=(0, 6), xticks=[0, 2, 4, 6], xlabel='time (s)',
                bins=np.linspace(0, 6, 121), sizes=(0.15, 0.8))


def events_figure():
    d = event_data(); K = d['K']; trials = np.arange(K)
    runs = [(lab, time_map(path)) for lab, path in args]
    cols = [('Raw', (np.tile(GRID[:, None], K), False))] + runs
    row = delay_rank(runs[0][1][0])
    iqr = lambda u: np.subtract(*np.percentile(u, [75, 25])) * d['ms']
    for lab, W in cols:
        rng = np.random.default_rng(0)
        null = [] if lab == 'Raw' else [rng.permutation(K) for _ in range(200)]
        for e, v, _ in d['events']:
            s = [iqr(mapped(W, v, trials, p)) for p in null]
            print(f'  {lab:24s} {e:11s} IQR {iqr(mapped(W, v, trials, trials)):4.0f} ms'
                  + (f' | shuffled warps {np.mean(s):4.0f} (min {min(s):.0f})' if s else ''))
    neurons = np.unique(d['n'])[np.argsort(-np.unique(d['n'], return_counts=True)[1])][:N_NEURONS]
    rate = kind == 'olfaction'; st = 2 if rate else 1
    if rate:
        rbins = d['bw'] * np.arange(np.floor(d['xlim'][0] / d['bw']), np.ceil(d['xlim'][1] / d['bw']) + 1); rc = (rbins[:-1] + rbins[1:]) / 2
    fig, axes = frame([lab for lab, _ in cols], ([0.8, 0.6] if rate else [1.05]) * len(neurons) + [1.6])
    for j, (lab, W) in enumerate(cols):
        ev = [mapped(W, v, trials, trials) for _, v, _ in d['events']]
        x = d['offset'] + d['scale'] * mapped(W, d['t'], d['k'], trials)
        shown = np.isin(d['n'], neurons)
        print(f'  {lab}: {100 * np.mean((x[shown] < d["xlim"][0]) | (x[shown] > d["xlim"][1])):.1f}% of the shown spikes outside the x-limits')
        for i, nn in enumerate(neurons):
            ax = axes[st * i, j]; m = d['n'] == nn
            ax.scatter(x[m], row[d['k'][m]], s=d['sizes'][0], c='k', lw=0, rasterized=True)
            for u, (_, _, c) in zip(ev, d['events']):
                ax.scatter(d['offset'] + d['scale'] * u, row, s=d['sizes'][1], color=c, lw=0, rasterized=True)
            if rate:
                r = axes[2 * i + 1, j]; r.plot(rc, np.histogram(x[m], rbins)[0] / K / (d['bw'] / 1000), color='tab:blue', lw=0.8); r.set_ylim(bottom=0)
            if j == 0:
                ax.set_ylabel(f'neuron {nn}\ntrial')
                if rate: r.set_ylabel('Hz')
        ax = axes[-1, j]
        for i, (u, (_, _, c)) in enumerate(zip(ev, d['events'])):
            ax.hist(d['offset'] + d['scale'] * u, d['bins'], color=c, alpha=0.7)
            ax.text(1.02, 1.04 - 0.19 * i, f'IQR {iqr(u):.0f} ms', color=c, transform=ax.transAxes, ha='right', va='top', fontsize=12)
        ax.set_ylim(0, d.get('ymax') or ax.get_ylim()[1] * (1.35 + 0.45 * (len(d['events']) - 1)))
    axes[-1, 0].set_ylabel('events\n(trials)')
    handles = [dot('spike', 'k')] + [dot(e, c) for e, _, c in d['events']] + ([Line2D([], [], color='tab:blue', lw=0.8, label='trial-averaged rate')] if rate else [])
    finish(fig, axes, range(0, st * len(neurons), st), K, d['xlim'], d['xticks'], d['xlabel'], handles, out)


def primate_figure():
    D = pickle.load(open(os.path.join(DATA, 'preprocessed', 'primate_motor_cortex_10.pkl'), 'rb'))   # the tensor the models were fitted on: sets the rate bins
    B = D['data'].shape[1]; T = D['tmax'] - D['tmin']; bw = T / B                                    # bins; window and bin width in ms
    X = np.asarray(pickle.load(open(os.path.join(DATA, 'preprocessed', 'primate_motor_cortex_1.pkl'), 'rb'))['data'], float)   # same spikes at 1 ms: (K, T, N)
    K, T1, N = X.shape; assert T1 == T and N == D['data'].shape[2], '1 ms and fitted tensors differ'
    runs = [(lab, time_map(path)) for lab, path in args]
    delay = (runs[0][1][0] - GRID[:, None]).mean(0) * T
    row = delay_rank(runs[0][1][0])
    k, t, n = np.nonzero(X); c = X[k, t, n].astype(int); k, t, n = (np.repeat(v, c) for v in (k, t, n))
    raw = (t + 0.5) / T
    bins = np.linspace(0, 1, B + 1); centres = (bins[:-1] + bins[1:]) / 2 * T
    to = lambda W, perm: mapped(W, raw, k, perm)

    def beta_share(u):
        H = np.stack([np.histogram(u[n == i], bins)[0] for i in range(N)]).astype(float)
        x = np.arange(H.shape[1]); H = H - np.stack([np.polyval(np.polyfit(x, h, 1), x) for h in H])
        P = np.abs(np.fft.rfft(H * np.hanning(H.shape[1]), axis=1)) ** 2; f = np.fft.rfftfreq(H.shape[1], (bw / 1000))
        return np.median(P[:, (f >= 14) & (f <= 30)].sum(1) / P[:, f > 0].sum(1))
    cols = [('Raw', raw)]
    print(f'median 14-30 Hz share of the trial-averaged rate, {N} neurons: raw {beta_share(raw):.3f}')
    for lab, W in runs:
        u = to(W, np.arange(K)); cols.append((lab, u)); rng = np.random.default_rng(0)
        sh = [beta_share(to(W, rng.permutation(K))) for _ in range(5)]
        d = (W[0] - GRID[:, None]).mean(0) * T
        print(f'  {lab}: aligned {beta_share(u):.3f} | shuffled warps {np.mean(sh):.3f} (max {max(sh):.3f}) | delay 5th-95th pct '
              f'{np.percentile(d, 5):.0f} to {np.percentile(d, 95):.0f} ms | delay corr with {runs[0][0]} {np.corrcoef(d, delay)[0, 1]:.2f}')
    neurons = np.argsort(-X.sum((0, 1)))[:N_NEURONS]
    for i, v in enumerate(neurons):
        print(f'  neuron {v}: {X[:, :, v].sum() / K / (T / 1000):.1f} spikes/s, rate rank {i + 1} of {N}')

    fig, axes = frame([lab for lab, _ in cols], [0.8, 0.6] * len(neurons) + [0.9])
    for j, (lab, u) in enumerate(cols):
        for i, nn in enumerate(neurons):
            m = n == nn
            axes[2 * i, j].scatter(u[m] * T, row[k[m]], s=0.15, c='k', lw=0, rasterized=True)
            axes[2 * i + 1, j].plot(centres, np.histogram(u[m], bins)[0] / K / (bw / 1000), color='tab:blue', lw=0.8)
            axes[2 * i + 1, j].set_ylim(bottom=0)
        axes[-1, j].plot(centres, np.histogram(u, bins)[0] / K / N / (bw / 1000), color='tab:blue', lw=0.8)
    for i, nn in enumerate(neurons):
        axes[2 * i, 0].set_ylabel(f'neuron {nn}\ntrial'); axes[2 * i + 1, 0].set_ylabel('Hz')
    axes[-1, 0].set_ylabel('all (Hz)')
    handles = [dot('spike', 'k'), Line2D([], [], color='tab:blue', lw=0.8, label='trial-averaged rate')]
    finish(fig, axes, range(0, 2 * len(neurons), 2), K, (0, T), [0, 250, 500], 'time (ms)', handles, out)

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    edge = (centres >= 40) & (centres <= T - 40)                  # leave out the warping boundary dips
    for (lab, u), color, lw in zip(cols, ('0.55', 'tab:blue', 'tab:orange', 'tab:green'), (1.0, 1.2, 1.0, 1.0)):
        rate = np.histogram(u, bins)[0] / K / N / (bw / 1000)
        ax.plot(centres, rate, color=color, lw=lw, label=lab)
        x = rate[edge] - np.polyval(np.polyfit(centres[edge], rate[edge], 2), centres[edge])
        P = np.abs(np.fft.rfft(x * np.hanning(x.size), 1024)) ** 2; f = np.fft.rfftfreq(1024, (bw / 1000))
        print(f'population, {lab:20s} (40-460 ms, slow trend removed): sd {x.std():.2f} spikes/s | peak frequency {f[f > 5][np.argmax(P[f > 5])]:.1f} Hz')
    for lo, hi in ((40, 250), (250, T - 40)):
        e = (centres >= lo) & (centres <= hi)
        for lab, u in cols:
            rate = np.histogram(u, bins)[0] / K / N / (bw / 1000)
            print(f'population, {lab:24s} {lo}-{hi} ms: sd {(rate[e] - np.polyval(np.polyfit(centres[e], rate[e], 2), centres[e])).std():.2f} spikes/s')
    for lab, W in runs:
        rng = np.random.default_rng(0); sd = []
        for _ in range(20):
            rate = np.histogram(to(W, rng.permutation(K)), bins)[0] / K / N / (bw / 1000)
            sd.append((rate[edge] - np.polyval(np.polyfit(centres[edge], rate[edge], 2), centres[edge])).std())
        print(f'  {lab} warps shuffled across trials, 20 shuffles: sd {np.mean(sd):.2f} (max {max(sd):.2f}) spikes/s')
    ax.set_xlim(0, T); ax.set_xticks([0, 250, 500]); ax.set_xlabel('time (ms)'); ax.set_ylabel('population\nrate (Hz)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3)
    save(fig, out.rsplit('.', 1)[0] + '_population.png')


def lfp_figure():
    data = pickle.load(open(os.path.join(DATA, 'preprocessed', 'primate_motor_cortex_1.pkl'), 'rb'))
    L = np.load(os.path.join(DATA, 'primate_motor_cortex', 'umi_lfp_data.npz'))
    T = data['tmax'] - data['tmin']
    assert data['data'].shape[:2] == (len(L['lfp']), T)
    kept = np.flatnonzero(np.isfinite(L['lfp']).all(1)); K = len(kept)
    assert np.array_equal(np.setdiff1d(np.arange(len(L['lfp'])), kept), data['empty_trials']), 'LFP rows do not match spike trials'
    fs = int(L['sample_rate'])
    sos = butter(5, [10, 30], btype='band', fs=fs, output='sos')
    t = L['lfp_time']; window = (t >= data['tmin']) & (t < data['tmax'])
    lfp = sosfiltfilt(sos, L['lfp'][kept], axis=1)[:, window]        # filtered on the full 800 ms, then cropped
    lfp = (lfp - lfp.mean(1, keepdims=True)) / lfp.std(1, keepdims=True)
    u = (t[window] - data['tmin']) / T
    ms = u * T; inner = (ms >= 40) & (ms <= T - 40)                  # leave out the warping boundaries
    def align(warp, perm):
        W, periodic = warp
        if periodic:                                                 # aligned(u) = lfp((u + shift) mod 1)
            return np.stack([np.interp(u + u[0] - W[0, perm[j]], u, lfp[j], period=1) for j in range(K)])
        return np.stack([np.interp(u, W[:, perm[j]], lfp[j]) for j in range(K)])
    rms = lambda x: np.sqrt(np.mean(x.mean(0)[inner] ** 2))
    identity = np.arange(K)
    assert all(np.allclose(align((np.tile(u[:, None], K), p), identity), lfp) for p in (False, True))
    runs = [(lab, (W[:, kept], periodic)) for lab, (W, periodic) in ((lab, time_map(path, u)) for lab, path in args)]
    row = delay_rank(runs[0][1][0], u); order = np.argsort(row)
    cols = [('Raw', lfp, None)]
    print(f'{K} trials; RMS of the trial-averaged z-scored 10-30 Hz LFP, 40-{T - 40} ms: raw {rms(lfp):.4f}')
    for lab, W in runs:
        x = align(W, identity); rng = np.random.default_rng(0); means, null = [], []
        for _ in range(1000):
            s = align(W, rng.permutation(K)); means.append(s.mean(0)); null.append(rms(s))
        null = np.array(null)
        P = np.abs(np.fft.rfft(x.mean(0)[inner] * np.hanning(inner.sum()), 8192)) ** 2; f = np.fft.rfftfreq(8192, 1 / fs)
        print(f'  {lab}: aligned {rms(x):.4f} | shuffled mean {null.mean():.4f}, 95th pct {np.percentile(null, 95):.4f}, max {null.max():.4f} | '
              f'p = {(1 + (null >= rms(x)).sum()) / (1 + len(null)):.3f} | peak {f[np.argmax(P)]:.1f} Hz')
        cols.append((lab, x, np.percentile(means, [2.5, 97.5], axis=0)))
    fig, axes = frame([c[0] for c in cols], [2.3, 1.3])
    top = max(np.abs(x.mean(0)[inner]).max() for _, x, _ in cols) * 1.5
    for (_, x, band), (ax, ax2) in zip(cols, axes.T):
        ax.imshow(x[order], aspect='auto', cmap='RdBu_r', vmin=-2, vmax=2, interpolation='antialiased', extent=(0, T, K, 0))
        if band is not None:
            ax2.fill_between(ms, *band, color='0.8', lw=0)
        ax2.plot(ms, x.mean(0), color='tab:blue', lw=0.8); ax2.set_ylim(-top, top)
    axes[0, 0].set_ylabel('trial'); axes[1, 0].set_ylabel('mean LFP (z)')
    handles = [Line2D([], [], color='tab:blue', lw=0.8, label='trial average'), Patch(color='0.8', label='shuffled warps (95%)')]
    finish(fig, axes, [0], K, (0, T), [0, 250, 500], 'time (ms)', handles, out)


{'olfaction': events_figure, 'ofc': events_figure, 'rat': events_figure, 'primate': primate_figure, 'primate_lfp': lfp_figure}[kind]()
