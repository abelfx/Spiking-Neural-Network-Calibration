# Derivative-Free Calibration of Spiking Neural Network Thresholds and Leak

Accuracy-floored differential calibration (AFDC) tunes the firing threshold and membrane leak of a frozen, directly trained spiking network. Weights stay fixed. A candidate is kept only when validation accuracy stays within 1 percentage point of the checkpoint, and feasible candidates are ranked by spike count.

The search, the leaky integrate-and-fire network, the baselines, and the Wilcoxon/Holm tests are written in NumPy. No metaheuristic library is used. Every number in Section 4 is read from the saved run logs.

## Results

540 runs: 9 methods, 30 seeds, 2 datasets. Every run used 620 validation forward passes and kept the accuracy floor.

N-MNIST, spikes per sample (mean ± SD over 30 seeds):

| Method | Validation spikes | Test spikes | Test accuracy |
| --- | ---: | ---: | ---: |
| Checkpoint | 118.67 | 120.28 | 94.82% |
| AFDC (joint threshold and leak) | 96.14 ± 0.85 | 97.55 ± 0.85 | 94.10% ± 0.11 |
| Constrained PSO | 96.70 ± 0.74 | 98.09 ± 0.74 | 94.12% ± 0.10 |
| Uniform random | 98.18 ± 0.82 | 99.58 ± 0.82 | 94.24% ± 0.11 |
| Local Gaussian (1+1) | 97.39 ± 1.23 | 98.79 ± 1.22 | 94.16% ± 0.15 |

On N-MNIST, AFDC cuts validation spikes by 18.99% versus the checkpoint. Paired Wilcoxon tests, Holm-adjusted within the baseline family: checkpoint p < 0.001, PSO p = 0.018, uniform random p < 0.001, local Gaussian p < 0.001. All 30 seeds stay within 1 percentage point of the checkpoint test accuracy. Spike-driven hidden-to-output synaptic operations fall 18.84%. Total synaptic operations fall only 0.56%, because the input-to-hidden fan-out is fixed by the frozen frames.

DVS128 Gesture:

| Method | Validation spikes | Test spikes | Test accuracy |
| --- | ---: | ---: | ---: |
| Checkpoint | 222.95 | 222.91 | 54.92% |
| AFDC | 209.99 ± 0.38 | 210.24 ± 0.35 | 52.55% ± 0.34 |
| Constrained PSO | 210.00 ± 0.34 | 210.23 ± 0.32 | 52.34% ± 0.58 |
| Uniform random | 211.21 ± 0.57 | 211.37 ± 0.53 | 52.77% ± 0.75 |
| Local Gaussian (1+1) | 209.92 ± 0.04 | 210.15 ± 0.03 | 52.74% ± 0.41 |

On DVS128, AFDC cuts validation spikes by 5.82% versus the checkpoint (p < 0.001) and beats uniform random (p < 0.001). It does not separate from constrained PSO or local Gaussian (Holm p = 0.259). The hidden layer is already saturated by the dense input, so the spike cut is mostly in the readout (19.52 to 7.87 spikes per sample). The validation split has 110 recordings, so the 1% floor is one sample, and test accuracy falls from 54.92% to 52.55%.

Joint threshold-and-leak search beats threshold-only and leak-only calibration on both datasets (Holm p < 0.001). Removing scale decay, anchor repair, or layer-paired crossover does not separate from full AFDC at D = 4.

The full write-up is `docs/Proposed_Solution_and_Experimentation_Sections_3_4.pdf`. `docs/Overleaf_Sections_3_4_Submission.zip` is the Overleaf upload.

## Layout

```
src/                 AFDC, PSO, random, local search, LIF, stats, report writer
tests/               20 unit tests, including the Section 3 numerical walkthrough
checkpoints/         frozen fully connected N-MNIST and DVS128 checkpoints
models/              epoch-60 convolutional DVS checkpoint and its training log
notebooks/           Kaggle notebook that calibrates that checkpoint
results/             540 seed logs and summary.json
figures/             convergence, boxplots, and ablations (pdf, svg, png)
data/processed/      split indices, labels, and encoding metadata
run_section4.py      prepare | train | search | all
write_section4.py    rebuild Section 4 from the logs
docs/                Sections 3 and 4 (PDF, TeX, and the Overleaf zip)
```

`notebooks/train_conv.ipynb` does not train. It loads `models/conv_dvs.pt` and runs the calibration search. The frame zip for that notebook is `data/dvs_processed_for_colab.zip`, which is not committed.

## Setup

Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Check the saved experiment

These commands do not need the raw datasets. The frame tensors are not in git; the logs, checkpoints, split indices, and figures are.

```bash
python3 -m unittest discover -s tests -v
python3 write_section4.py
```

`write_section4.py` rewrites `docs/section4_experiments.tex`, the figures, and the Overleaf zip. It refuses the TeX file if any numeral is not present in the logs.

## Rerun the search

Put the official archives in `data/` and leave the DVS128 archives compressed. The loader reads them from the tar.gz. Expected MD5 checksums are in `run_section4.py`:

```
nmnist_train.zip   20959b8e626244a1b502305a9e6e2031
nmnist_test.zip    69ca8762b2fe404d9b9bad1103e97832
dvs_train.tar.gz   3a8f0d4120a166bac7591f77409cb105
dvs_test.tar.gz    56070e45dadaa85fff82e0fbfbc06de5
```

N-MNIST is the saccade-converted dataset of Orchard et al. (Frontiers in Neuroscience, 2015). DVS128 Gesture is the IBM event-camera gesture set of Amir et al. (CVPR 2017).

```bash
python3 run_section4.py prepare nmnist
python3 run_section4.py train nmnist
python3 run_section4.py search nmnist
python3 run_section4.py all dvs
```

`search` skips a seed whose log already has 620 evaluations and a held floor. Training uses seed 2026 and does not read the validation split. The test split is read only after a search returns.

## Not in this repository

The raw archives are about 6 GB, and the binned frame tensors are about 500 MB. GitHub rejects files over 100 MB, so both stay local. Course handouts and third-party papers in the working folder are gitignored for the same reason.
