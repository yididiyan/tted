# TTeD: Probabilistic Time-aligned Tensor Decomposition for Spike Count Data

Code for the AAAI-27 paper: tensor decomposition of neural spike counts with a time warp per trial
(`--model tted`), compared with VBGCP (`--model vbgcp`) and TimeShifted-TD (`tensortools/`).

## Layout

| Folder | Contents |
|---|---|
| `python/vbgcp/` | models and inference |
| `python/examples/` | training, data generation and preprocessing, result tables |
| `tensortools/` | TimeShifted-TD baseline |
| `experiments/` | SLURM scripts for the paper's sweeps |
| `paper/` | figure and table scripts |
| `BayesNewton/` | modified copy of [BayesNewton](https://github.com/AaltoML/BayesNewton) (Apache-2.0) |

The scripts read data from `../datasets/` and write to `../results/`, next to this folder.

## Install

Two environments, because the baseline needs older packages. The commands below create them next to this
folder, where the SLURM scripts look for them (override with `TTED_ENV` / `TENSORTOOLS_ENV`).

TTeD and VBGCP (Python 3.9):

```bash
python3.9 -m venv ../tted_env && source ../tted_env/bin/activate
pip install -r python/requirements.tted.txt
pip install --no-deps -e BayesNewton
pip install --no-deps -e python
```

TimeShifted-TD (Python 3.7):

```bash
python3.7 -m venv ../tensortools_env && source ../tensortools_env/bin/activate
pip install -r python/requirements.tensortools.txt
```

## Data

```bash
mkdir -p ../datasets/preprocessed
```

Synthetic (`tted_env`):

```bash
python python/examples/synthetic/toy_data_2_components.py
python python/examples/synthetic/toy_data_2_components_identity.py
```

Rat orbitofrontal cortex, primate and rat motor cortex, mouse olfaction come from the
[affinewarp examples](https://github.com/ahwillia/affinewarp/tree/master/examples). Copy the `.npz` files to
`../datasets/{orbitofrontal_cortex,primate_motor_cortex,rat_motor_cortex,olfaction}/`, then, in
`tensortools_env` (so that both environments can read the output):

```bash
cd python/examples/data_preprocessing
python affinewarp.py
python olfaction.py
```

## Train one model

```bash
cd python/examples      # tted_env
python train_model.py --dataset synthetic_2_component \
    --data_path ../../../datasets/preprocessed/synthetic_2_component.pkl --output_dir ../../../results --prefix demo \
    --model tted --warping_func_type kumaraswamy+shift --penalty --max_shift 0.5 --rank 3 \
    --iter 501 --m_iter 1 --lr 0.01 --ard_a 1e-6 --ard_b 1e-6
```

```bash
cd tensortools          # tensortools_env
python train_model.py --dataset synthetic_2_component \
    --data_path ../../datasets/preprocessed/synthetic_2_component.npy --output_dir ../../results --prefix demo_tt \
    --rank 3 --iter 501 --warp --nonneg --max_shift 0.5
```

Each run writes `../results/<dataset>/<prefix>/results.pkl`.

## Reproduce the paper

Sweeps (SLURM, from `experiments/`; `<tag>` names the results folder):

```bash
bash submit_synthetic.sh <tag>
bash submit_synthetic_tt.sh <tag>
bash submit_olfaction.sh <tag>
bash submit_realdata.sh <tag> 0 1 2 3 4 5 6 7 8 9
bash submit_runtime.sh <node>
```

Figures and tables (`tted_env`):

| Output | Command |
|---|---|
| Test/train LPD, DE, VE against rank | `python paper/plot_rank_metrics.py ../results/<dataset>/<tag> <out_dir> --match observed_pct_0_70` |
| Ablation tables | `python paper/make_ablation_tables.py <out_dir> ../results/<dataset>/<tag> ...` |
| Alignment rasters | `python paper/plot_alignment.py <olfaction\|ofc\|rat\|primate> <out.pdf> "TTeD=<results.pkl>" ...` |
| Recovered synthetic components | `python paper/plot_recovered_components.py <results.pkl> <data.pkl> <out.pdf> <title>` |
| Running time | `python paper/runtime_per_iter.py <out.md> experiments/logs/rt_*.out` |

ARD priors were chosen on validation cells (`--val_pct`) with `python/examples/select_ard_prior.py`; the chosen
values are in the sweep scripts.

## License and acknowledgment

MIT (`LICENSE.md`). This project builds on VBGCP, whose license is retained:

```
@inproceedings{soulat2021probabilistic,
  title={Probabilistic Tensor Decomposition of Neural Population Spiking Activity},
  author={Hugo Soulat and Sepiedeh Keshavarzi and Troy William Margrie and Maneesh Sahani},
  booktitle={Thirty-Fifth Conference on Neural Information Processing Systems},
  year={2021},
}
```
