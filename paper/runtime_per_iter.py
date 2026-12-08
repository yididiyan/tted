"""Seconds per iteration (median over consecutive iteration lines, first 2 dropped for compilation) from the timestamped logs of
submit_runtime_synthetic.sh, and the 501-iteration time: measured fit time if the run finished, else per-iteration x 501.
usage: python runtime_per_iter.py <out.md> <rt_*.out> [...]"""
import os, re, sys
import numpy as np

fmt = lambda s: f'{s:.0f} s' if s < 60 else f'{s / 60:.1f} min' if s < 3600 else f'{s / 3600:.1f} h'
rows = {}
for log in sys.argv[2:]:
    gp, rank = re.match(r'rt_(kalman|batch)_r(\d+)\.', os.path.basename(log)).groups()
    text = open(log).read()
    t, it = np.array(re.findall(r'^([\d.]+) Iterations: (\d+) /', text, flags=re.M), float).reshape(-1, 2).T
    if len(it) < 5:
        print(f'{gp} R={rank}: only {len(it)} iterations so far'); continue
    assert np.all(np.diff(it) == 1), log
    d = np.diff(t)[2:]
    done = re.search(r'Time taken ([\d.]+)', text)
    rows[gp, int(rank)] = (np.median(d), len(d), float(done[1]) if done else None)

ranks = sorted({r for _, r in rows})
md = ['| | ' + ' | '.join(f'R = {r}' for r in ranks) + ' |', '|---|' + '---|' * len(ranks)]
for name, cell in (('s/iteration', lambda s, n, total: f'{s:.3g} ({n})'),
                   ('501 iterations', lambda s, n, total: fmt(total) if total else f'~{fmt(501 * s)}*')):
    for gp, label in (('kalman', 'Kalman'), ('batch', 'batch GP')):
        md.append(f'| TTeD ({label}), {name} | ' + ' | '.join(cell(*rows[gp, r]) if (gp, r) in rows else '--' for r in ranks) + ' |')
if all((g, r) in rows for g in ('kalman', 'batch') for r in ranks):
    md.append('| speed-up per iteration | ' + ' | '.join(f'{rows["batch", r][0] / rows["kalman", r][0]:.0f}x' for r in ranks) + ' |')
md += ['', 'Median seconds per iteration (number of timed iterations in parentheses). * estimate: median x 501, run not finished.']
open(sys.argv[1], 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
