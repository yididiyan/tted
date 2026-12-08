"""Warp ablation tables: test LPD, DE and VE (mean ± SEM over seeds) per rank for TTeD kumaraswamy+shift / kumaraswamy /
shift / no-warp. Bold: every model tied with the best at the printed precision. Writes <out_dir>/ablation_<dataset>.tex
(booktabs) and prints the markdown. usage: python make_ablation_tables.py <out_dir> <results/<dataset>/<commit>> [...]"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
for p in ('python', 'python/examples'):
    sys.path.insert(0, os.path.join(here, '..', p))
from results_tables import load_runs, cell
from vbgcp.plot_utils import LABELS

MODELS = ['tted_kumaraswamy+shift', 'tted_kumaraswamy', 'tted_shift', 'tted_nowarp']
METRICS = [('test_lpd', 'Test log predictive density'), ('test_de', 'Test deviance explained'), ('test_r2', 'Test variance explained')]
NAMES = {'synthetic_2_component': 'synthetic data (warped)', 'synthetic_2_component_identity': 'synthetic data (identity control)',
         'olfaction_nbins130': 'the olfaction data', 'primate_motor_cortex': 'the primate motor cortex data',
         'ofc': 'the orbitofrontal cortex data', 'rat_motor_cortex': 'the rat motor cortex data'}
out_dir = os.path.abspath(sys.argv[1])
os.makedirs(out_dir, exist_ok=True)
run_dirs = [os.path.abspath(d) for d in sys.argv[2:]]
os.chdir(os.path.join(here, '..', 'python', 'examples'))  # runs store relative data paths
for run_dir in run_dirs:
    dataset = os.path.basename(os.path.dirname(run_dir))
    runs = load_runs(run_dir, 501, match='observed_pct_0_70')
    ranks = sorted({r for m, r in runs if m in MODELS})
    seeds = {len(runs[(m, r)]['test_de']) for m in MODELS for r in ranks}
    assert len(seeds) == 1, (dataset, seeds)
    tex = [r'\begin{table}[t]', r'\centering', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}',
           r'\caption{Warp ablation on ' + NAMES[dataset] + f': held-out performance by rank (mean $\\pm$ SEM over {seeds.pop()} seeds; '
           r'higher is better). Best per rank in bold.}', r'\label{tab:ablation_' + dataset + '}',
           r'\begin{tabular}{l' + 'c' * len(ranks) + '}', r'\toprule', 'Model & ' + ' & '.join(f'$R={r}$' for r in ranks) + r' \\']
    md = [f'**{NAMES[dataset]}**']
    for key, title in METRICS:
        c = {(m, r): cell(runs[(m, r)][key], 4) for m in MODELS for r in ranks}
        best = {r: max(round(float(c[m, r][0]), 4) for m in MODELS) for r in ranks}
        tex += [r'\midrule', r'\multicolumn{' + str(len(ranks) + 1) + r'}{l}{\emph{' + title + r'}} \\']
        md += ['', f'| {title} | ' + ' | '.join(f'R = {r}' for r in ranks) + ' |', '|---|' + '---|' * len(ranks)]
        for m in MODELS:
            row_tex, row_md = [], []
            for r in ranks:
                mean, text = c[m, r]; top = round(float(mean), 4) == best[r]
                mu, sem = text.split(' ± ')
                mu_tex = r'\mathbf{' + mu + '}' if top else mu
                row_tex.append(f'${mu_tex}' + r'{\scriptstyle\,\pm ' + sem.lstrip('0') + '}$')
                row_md.append(f'**{text}**' if top else text)
            tex.append(LABELS[m] + ' & ' + ' & '.join(row_tex) + r' \\')
            md.append(f'| {LABELS[m]} | ' + ' | '.join(row_md) + ' |')
    tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    path = os.path.join(out_dir, f'ablation_{dataset}.tex')
    open(path, 'w').write('% requires \\usepackage{booktabs}\n' + '\n'.join(tex) + '\n')
    open(os.path.join(out_dir, f'ablation_{dataset}.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md)); print('wrote', path, '\n')
