# Derivative-Free Calibration of Spiking Neural Network Thresholds and Leak

Accuracy-floored differential calibration (AFDC) tunes the firing threshold and membrane leak of a frozen, directly trained spiking network. Weights stay fixed. A candidate is kept only when validation accuracy stays within 1 percentage point of the checkpoint, and feasible candidates are ranked by spike count.

The search, the leaky integrate-and-fire network, the baselines, and the Wilcoxon/Holm tests are written in NumPy. No metaheuristic library is used. Every number in Section 4 is read from the saved run logs.

## Results

N-MNIST is a fully connected network with two hidden layers (64 and 32) and six calibrated parameters. DVS128 Gesture is a six-layer convolutional network, 348,427 neurons, with one shared threshold and one shared leak per layer (twelve parameters). Both searches use 30 seeds and 620 validation evaluations per seed. The accuracy floor held on every seed.

N-MNIST, spikes per sample (mean ± SD over 30 seeds):

| Method | Validation spikes | Test spikes | Test accuracy |
| --- | ---: | ---: | ---: |
| Checkpoint | 247.08 | 247.19 | 95.03% |
| AFDC (joint threshold and leak) | 167.01 ± 6.38 | 167.18 ± 6.38 | 94.44% ± 0.18 |
| Constrained PSO | 170.45 ± 5.85 | 170.62 ± 5.83 | 94.48% ± 0.15 |
| Constrained GA | 181.28 ± 5.06 | 181.55 ± 5.07 | 94.47% ± 0.15 |
| Uniform random | 182.31 ± 6.76 | 182.34 ± 6.82 | 94.69% ± 0.22 |
| Local Gaussian (1+1) | 167.97 ± 7.25 | 168.11 ± 7.15 | 94.41% ± 0.16 |

On N-MNIST, AFDC cuts validation spikes by 32.41% versus the checkpoint. Paired Wilcoxon tests, Holm-adjusted within the baseline family: checkpoint p < 0.001, PSO p = 0.062, GA p < 0.001, uniform random p < 0.001, local Gaussian p = 0.886. 29 of 30 seeds stay within 1 percentage point of the checkpoint test accuracy. Spike-driven hidden-to-output synaptic operations fall 26.53%. Total synaptic operations fall 2.31%, because the input-to-hidden fan-out is fixed by the frozen frames.

DVS128 Gesture, spikes per sample. The checkpoint test accuracy is 205/264 (77.65%). Firing rate on the test set is 14.22% at the checkpoint and 11.32% after AFDC.

| Method | Validation spikes | Test spikes | Test accuracy |
| --- | ---: | ---: | ---: |
| Checkpoint | 492855.58 | 495530.89 | 77.65% |
| AFDC | 389879.44 ± 18188.98 | 394477.54 ± 17305.38 | 76.43% ± 2.15 |
| Constrained PSO | 392852.68 ± 16181.57 | 397433.62 ± 15583.26 | 75.59% ± 1.63 |
| Constrained GA | 415734.90 ± 12555.42 | 419887.26 ± 12377.22 | 76.41% ± 1.66 |
| Uniform random | 465368.73 ± 33157.08 | 469116.99 ± 32293.31 | 76.16% ± 2.43 |
| Local Gaussian (1+1) | 403728.72 ± 15032.25 | 407980.23 ± 14393.17 | 76.60% ± 1.56 |

On DVS128, AFDC cuts validation spikes by 20.89% versus the checkpoint (p < 0.001). It separates from GA, uniform random, and local Gaussian (Holm p < 0.001, p < 0.001, and p = 0.004). It does not separate from constrained PSO (Holm p = 0.324). The floor is 97/110. 15 of 30 seeds stay within 1 percentage point of the checkpoint test accuracy, and 25 of 30 stay within 2 points. Uniform random keeps the checkpoint validation spike total on 11 of 30 seeds.

Joint threshold-and-leak search beats threshold-only and leak-only calibration on both datasets (Holm p < 0.001). On N-MNIST, removing scale decay, anchor repair, or layer-paired crossover does not separate from full AFDC.

The full write-up is `docs/Proposed_Solution_and_Experimentation_Sections_3_4.pdf`. `docs/Overleaf_Sections_3_4_Submission.zip` is the Overleaf upload.

## Layout

```
src/                 AFDC, PSO, GA, random, local search, LIF, stats, report writer
tests/               unit tests, including the Section 3 numerical walkthrough
checkpoints/         frozen fully connected N-MNIST and DVS128 checkpoints
models/              epoch-60 convolutional DVS checkpoint and its training log
notebooks/           Kaggle notebook that calibrates models/conv_dvs.pt
results/nmnist/      30-seed logs for the N-MNIST experiment in Section 4
results/conv_dvs/    210-run convolutional DVS log used by Section 4
results/dvs/         fully connected DVS logs; Section 4 does not read them
figures/             boxplots and ablations (pdf, svg, png)
data/processed/      split indices, labels, and encoding metadata
run_section4.py      prepare | train | search | all, for the fully connected nets
docs/                Sections 3 and 4 (PDF, TeX, and the Overleaf zip)
```

`notebooks/dvs_train.ipynb` is the notebook that produced `results/conv_dvs/conv_dvs_search.json`. It does not train. It loads `models/conv_dvs.pt` and runs the calibration search. The frame zip for that notebook is `data/dvs_processed_for_colab.zip`, which is not committed.

## Setup

Python 3.12. The N-MNIST search is NumPy. The convolutional checkpoint and `tests/test_torch_conv.py` need PyTorch.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Check the saved experiment

These commands do not need the raw datasets. The frame tensors are not in git. The N-MNIST logs, the convolutional DVS log, the checkpoints, the split indices, and the figures are.

```bash
python3 -m unittest discover -s tests -v
```

`write_section4.py` is stopped. It still reads the fully connected logs and would overwrite the convolutional DVS section, so it exits before writing. Section 4 in `docs/` is the current paper.

## Run the independent-confirmation pilot

The CPU pilot uses the existing AFDC optimizer and three-layer LIF evaluator with a synthetic checkpoint and grouped recordings. It needs only NumPy.

```bash
uv venv --python 3.12
uv pip install numpy
uv run --no-project python run_confirmation_pilot.py
```

Each search uses 32 groups and 60 evaluations. A frozen candidate and the checkpoint are paired on 2,048 independent synthetic groups, followed by an outer test of 256 groups. The confirmation rule uses a one-sided 95% empirical Bernstein bound on the mean paired accuracy drop, with equal weight per group. It requires an upper bound of at most one percentage point and lower confirmation spike counts. If either condition fails, it selects the checkpoint. Keep confirmation groups out of checkpoint training, checkpoint selection, and optimization. [Empirical Bernstein bound, Theorem 4](https://www.learningtheory.org/colt2009/papers/012.pdf#page=2)

The pilot evaluates each selected setting on a known two-type population as well as the sampled outer test. Under the simulated shift, 20% of target groups contain weak signals absent from source search. The eight-seed run gave the following exact-population results. Spike savings include checkpoint fallbacks.

| Shifted case | Runs exceeding a one-point drop | Mean spike savings |
| --- | ---: | ---: |
| Source search | 7/8 | 47.03% |
| Source search with confirmation | 0/8 | 3.34% |
| Target-grouped search with confirmation | 0/8 | 7.71% |

In the unshifted control, confirmation accepted 8/8 source candidates, with a 46.21% mean spike reduction and zero population accuracy drop. These experiments illustrate the decision rule on controlled inputs. DVS128 performance requires actual event frames and participant IDs. [Pilot results](results/confirmation_pilot.json)

## Rerun the fully connected search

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
```

`search` skips a seed whose log already has 620 evaluations and a held floor. Training uses seed 2026 and does not read the validation split. The test split is read only after a search returns.

The convolutional DVS calibration is the Kaggle notebook, not `run_section4.py`. On one Tesla T4 it takes about 7.1 hours (about 122 seconds per seed).

## Not in this repository

The raw archives are about 6 GB, and the binned frame tensors are about 500 MB. GitHub rejects files over 100 MB, so both stay local. Course handouts and third-party papers in the working folder are gitignored for the same reason.
