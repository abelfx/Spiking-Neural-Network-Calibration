# Contribution plan

Six people, one pipeline. Each person owns one stage a reviewer can ask them to explain. The two large writing jobs are split on purpose: person 4 owns the method, person 6 owns the experiment chapter. Persons 1, 2, 3, and 5 each own the code for one stage. Saved logs, checkpoints, and PDFs are evidence for that stage. They are not a second piece of work, and they are not recommitted just to add a commit.

`$R` is the root of the local repo. A folder ending in `/` includes its tracked files unless an exception is noted.

## 1. Event-data preparation

Turn raw digit and gesture recordings into frames, labels, and the fixed training/validation splits. Own the instructions someone needs to recreate those inputs.

Files:

- `$R/src/data.py`
- `$R/data/processed/`
- `$R/README.md`
- `$R/requirements.txt`
- `$R/.gitignore`

The README is part of this job. It is the recreation guide: checksums, what is committed, and what stays out because it is larger than GitHub allows. One commit covers the reader and that guide together.

## 2. N-MNIST model, scoring, and gradient calibration

Own the digit classifier from training through evaluation: how the neurons fire, how predictions are scored, how spikes and synaptic operations are counted, and how Direct Backprop tunes the frozen model. This includes the experiment code that builds the scorer, not just the model itself.

Files:

- `$R/src/lif.py`
- `$R/src/experiment.py`
- `$R/checkpoints/nmnist.npz`
- `$R/checkpoints/dvs.npz` (earlier fully connected model)
- `$R/results/nmnist/direct_bp/sweep.json`
- `$R/results/dvs/` (earlier fully connected DVS runs)

Section 4 does not use `$R/results/dvs/`. Those logs stay with this person because they belong to the fully connected model, and they are not a separate result to present. One commit covers the neuron, the scorer, and Direct Backprop. Do not recommit the checkpoints.

## 3. DVS gesture classifier and GPU evaluation

Own the convolutional gesture model, checkpoint selection, GPU scoring, and both DVS logs the paper uses. The seven-method search and the later probe-seeded comparison were both run on this checkpoint.

Files:

- `$R/src/torch_conv.py`
- `$R/train_conv_torch.py`
- `$R/notebooks/dvs_train.ipynb`
- `$R/notebooks/dvs_combined_afdc.ipynb`
- `$R/tests/test_torch_conv.py`
- `$R/models/`
- `$R/results/conv_dvs/`

`conv_dvs_search.json` is the seven-method log in the main tables. `combined_afdc.json` is the extra 30-seed comparison. Keep the model test with the model. One commit is enough for the conv evaluation. Do not recommit the checkpoint or the logs.

## 4. Calibration algorithms and Section 3

Own how AFDC, PSO, GA, random search, and local search choose candidate settings. Explain how AFDC reduces spikes without accepting a result below the validation accuracy floor.

Files:

- `$R/src/afdc.py`
- `$R/src/probe_afdc.py`
- `$R/docs/section3_proposed_methodology.tex`
- `$R/docs/section3_proposed_methodology.pdf`

Edit only the Section 3 source. Do not edit the combined manuscript. Person 6 copies this section into that file and does not rewrite the method. Two commits fit this job when they are actually separate: the solver, then the method section. Regenerate the PDF with the tex. Do not make the PDF its own commit.

## 5. Benchmark execution and experiment checks

Own how the fully connected comparison is run: launch the methods, manage seeds, check evaluation budgets, and verify the saved N-MNIST results. The boundary is: person 2 scores a candidate, person 4 chooses candidates, person 3 runs the convolutional DVS searches, and person 5 runs and checks the fully connected comparison. The signed-rank and Holm code lives here because the checks use it. Person 6 writes the sentences that quote those tests.

Files:

- `$R/run_benchmark.py`
- `$R/tests/test_benchmark.py`
- `$R/tests/test_probe.py`
- `$R/src/statsutil.py`
- `$R/results/nmnist/` except `direct_bp/` (owned by person 2)

Keep the runner and its test in one commit. Do not recommit the N-MNIST logs.

## 6. Experiment chapter and submission files

Use the saved runs to write which methods had lower spike counts, which differences were inconclusive, and whether the validation gains carried over to test data. Own the figures and the files that get submitted. The combined PDF, the root copy, and the Overleaf zip are one submission, not three papers.

Files:

- `$R/src/report.py`
- `$R/build_manuscript.py`
- `$R/results/summary.json`
- `$R/figures/`
- `$R/docs/section4_experiments.tex`
- `$R/docs/section4_experiments.pdf`
- `$R/docs/Proposed_Solution_and_Experimentation_Sections_3_4.tex`
- `$R/docs/Proposed_Solution_and_Experimentation_Sections_3_4.pdf`
- `$R/paper_section_3_4.pdf` (same bytes as the combined PDF)
- `$R/docs/Overleaf_Sections_3_4_Submission.zip`
- `$R/docs/CONTRIBUTION_PLAN.md`

`build_manuscript.py` is stopped. It still reads the fully connected DVS logs and would overwrite the convolutional section, so it must not be run to regenerate the paper. Two commits fit this job when they are actually separate: the report code, then Section 4 with the figures and the submission bundle. Do not recommit a PDF on its own.

When building the combined manuscript, copy Section 3 from person 4's source. Do not rewrite it.

## What nobody owns

These files are local leftovers. They are gitignored and they are not part of the submission:

- `$R/src/convlif.py`
- `$R/tests/test_convlif.py`
- `$R/train_conv_checkpoint.py`
- `$R/docs/threshold_leak_improvement_research.md`

Raw archives and the binned frame tensors stay out of git. Person 1's README says how to obtain them.

## How many commits

Aim for 2 meaningful commits per person only when there are two distinct changes. One solid commit is better than five tiny ones that split a single correction. Keep a fix and its test together. Do not recommit existing checkpoints, logs, or PDFs just to raise the count.

Persons 1, 2, 3, and 5 each have one commit. Persons 4 and 6 can have two, code then prose, and only when those are separate changes.
