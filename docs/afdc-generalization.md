# Generalizing accuracy-floored calibration

**Core principle.** Search for a cheaper setting of the frozen network. Adopt it only when independent, representative data support an acceptably small loss against the exact checkpoint on the same inputs. Retain the checkpoint when the evidence is insufficient.

## 1. Fundamental problem

AFDC solves an empirical optimization problem. It minimizes spike count on a fixed validation set subject to that set's accuracy floor. That formulation answers which setting works on the searched examples. For deployment, the corresponding constraint is on accuracy loss in a target population. The formulation also needs a cost that represents the intended hardware outcome if the claim extends beyond spike counts.

On DVS128 Gesture, the same 110 validation recordings were used to guide 620 evaluations per run, and the 1-point drop allowed one net additional validation error. The official test set holds out people. All 30 AFDC runs met the empirical constraint. On test, 16 stayed within a 1-point **drop** under the same one-sided definition. The draft's 15/30 uses absolute deviation and excludes one run that improved by more than a point. Both adaptive selection and the change from recording-level validation to unseen participants are plausible contributors to the DVS128 gap. A controlled comparison is needed to estimate each contribution. [Paper, §§4.1–4.4](Proposed_Solution_and_Experimentation_Sections_3_4.pdf) · [DVS128 run counts](../results/conv_dvs/conv_dvs_search.json) · [DVS Gesture dataset protocol, §5.1](https://openaccess.thecvf.com/content_cvpr_2017/papers/Amir_A_Low_Power_CVPR_2017_paper.pdf#page=6) · [Dwork et al. on adaptive reuse](https://arxiv.org/abs/1506.02629)

## 2. Common structure

Each instance has a reference network, a set of adjustable parameters, a cost per example, a protected prediction metric, a target population, and a limited evaluation budget. Candidate and checkpoint face the same examples. Finite-sample spike counts and accuracies can have plateaus and abrupt changes. A lower-cost feasible candidate can be difficult to find even when the accuracy requirement can be evaluated precisely.

The neuron dynamics explain when joint tuning can help. For a soft-reset leaky integrate-and-fire neuron, normalizing membrane voltage by threshold gives $v_t^{\mathrm{pre}}=\beta v_{t-1}+I_t/\theta$. The threshold scales the current, and retention sets how much earlier current carries forward. Before the first spike, with a constant input $I$ and zero initial membrane, the voltage approaches $I/[\theta(1-\beta)]$ if integration continues without a spike. With one time step and zero initial voltage, the retention term vanishes. These two cases give concrete tests of when changes in the two parameters can compensate for each other. Real event streams and resets change the trajectory. [Paper, §3.1.1](Proposed_Solution_and_Experimentation_Sections_3_4.pdf)

## 3. What varies between instances

| Component | Choices that can change |
|---|---|
| Allowed settings | Thresholds, membrane retention, global or layer-wise sharing, parameter bounds, hardware-supported precision |
| Target population | Subjects, sessions, devices, lighting, classes, and the weights assigned to each |
| Cost | Spikes per sample for sparsity, synaptic operations for operation count, measured energy or latency for a hardware objective |
| Acceptance | Overall or prespecified domain-specific accuracy drops, confidence level, worthwhile savings, and any absolute accuracy requirement |
| Resources | Number of independent subjects or examples, checkpoint quality, model dimension, simulator cost, and calibration compute |

The original study used continuous threshold and retention coordinates. A hardware deployment can instead specify a discrete legal set. On N-MNIST validation, 32.41% fewer spikes corresponded to 2.31% fewer total estimated synaptic operations. [Paper, §§3.1.2–3.1.3 and 4.2.1](Proposed_Solution_and_Experimentation_Sections_3_4.pdf)

## 4. Assumptions to challenge

- **Representative evidence.** Random clips can share a participant or trial. If the target is unseen people, split by participant and use the participant as the independent sampling unit. Checkpoint selection, parameter search, and hyperparameter choices also consume information from any data they see.
- **Reachable savings.** A checkpoint can already be near the attainable cost floor. Quantization can turn different coordinates into the same effective setting, and useful settings may lie beyond a local feasible region.
- **Relevant average.** Overall accuracy can hide losses in a rare class or a particular setting. Mean-participant accuracy and mean-recording accuracy also weight participants differently. Choose the estimand before evaluation. If the target is accuracy per recording, specify how sampling and analysis account for participants with different cluster sizes.
- **Defined reference.** The deployed checkpoint must be reproducible under the same encoder, precision, and readout as the candidate. If the platform cannot run the original checkpoint, establish a deployable reference first.

[Original DVS Gesture protocol](https://openaccess.thecvf.com/content_cvpr_2017/papers/Amir_A_Low_Power_CVPR_2017_paper.pdf#page=6) · [Current recording-level split](../src/data.py#L72) · [Cawley and Talbot on overfitting the selection criterion](https://www.jmlr.org/papers/v11/cawley10a.html)

## 5. Invariants

- Lower cost matters only among candidates that meet the accuracy requirement.
- The checkpoint has zero paired loss relative to itself. With a relative-only constraint, nonnegative tolerances, and an exactly representable checkpoint, it is always feasible.
- A joint search space that contains the threshold-only and retention-only spaces has a weakly better exact optimum. Whether a finite-budget solver finds a better point is an empirical question. If joint calibration has a distinct cost or tighter bounds, check the nesting before making this argument.
- The acceptance rule can evaluate a candidate proposed by differential evolution, local search, PSO, or gradient calibration.

## 6. Generalized formulation

Let $z_0$ be the checkpoint setting, $z\in\mathcal Z$ a legal setting, $P$ the intended operating distribution, and $c_z(X)$ the chosen cost. For each protected distribution $P_g$, define the paired increase in error

$$
D_z(X,Y)=\mathbf 1\{f_{z_0}(X)=Y\}-\mathbf 1\{f_z(X)=Y\},
\qquad \Delta_g(z)=\mathbb E_{P_g}[D_z].
$$

A positive value indicates worsening. Seek

$$
\min_{z\in\mathcal Z}\ \mathbb E_P[c_z(X)]
\quad\text{subject to}\quad \Delta_g(z)\leq\delta_g
\quad\text{for every prespecified }g.
$$

Start with one $P_g=P$ and $\delta_g=0.01$ to match the current research question. If shifts in the prevalence of known domains are important, use constraints for those domains. When every covered domain satisfies the same margin, their mixtures satisfy it as long as their within-domain distributions still apply. If the deployment requirement concerns worst-subject loss or absolute accuracy, specify that metric explicitly as an additional constraint. The compute budget limits how many settings the solver can examine.

## 7. Smallest useful change to AFDC

1. **Search.** Keep the existing joint AFDC search, checkpoint initialization, and feasibility ranking on a search set. Pick one candidate using only search data. Freeze its parameters, checkpoint, target definition, margin, and analysis before seeing the confirmation set.
2. **Confirm.** Evaluate the candidate and checkpoint on the same fresh units. Use a one-sided upper confidence bound for their mean paired accuracy loss. For DVS128 with a mean-participant target, first average paired differences within each participant. Hold the confirmation participants out of checkpoint training and selection, candidate search, and protocol tuning.
3. **Decide.** Adopt the candidate if the upper bound is within the margin and the candidate offers the required cost savings under the planned cost evaluation. Otherwise retain the checkpoint. If screening several candidates is worthwhile, freeze a small shortlist and adjust for every comparison before using the confirmation labels. An outer evaluation estimates savings and loss for the entire procedure, including fallbacks. In nested experiments, repeat every data-driven choice inside each outer split. [Angelopoulos et al., Learn Then Test](https://arxiv.org/html/2110.01052) · [Varma and Simon on nested evaluation](https://doi.org/10.1186/1471-2105-7-91)

For a simple finite-sample reference, let $n_g$ be the number of independent confirmation units in domain $g$ and let $K$ be the number of frozen candidates tested across $G$ prespecified domains. If $\bar D_g(z)$ is the mean of bounded independent-unit paired differences in $[-1,1]$, use

$$
U_g(z)=\bar D_g(z)+\sqrt{\frac{2\log(KG/\alpha)}{n_g}}.
$$

Under representative independent sampling within each domain, Hoeffding's inequality and a union bound give simultaneous upper coverage of at least $1-\alpha$. Thus the probability, over fresh confirmation samples, that this rule deploys a candidate that violates any stated population margin is at most $\alpha$. The bound permits dependence across candidates and domains. A population cost-savings claim requires a separate estimate and uncertainty interval. [Hoeffding, Theorem 2](https://doi.org/10.1080/01621459.1963.10500830)

If the matched benchmark reveals a search bottleneck, test one specific change before adding more operators. Search over $\log[\theta(1-\beta)]$ and a retention coordinate, with proposals constrained to the same decoded parameter bounds as AFDC. Holding the first coordinate constant while varying retention holds the constant-input, pre-spike steady-state gain fixed. Compare with ordinary threshold and retention coordinates at the same budget. The result can test whether the reparameterization helps with coupled moves on real inputs.

## 8. Limits

- **A tight margin can require far more data.** The reference bound is conservative. Even 110 independent units would give a confidence allowance of about 23.3 points at 95% confidence for one candidate and one domain. This calculation uses hypothetical independent units. Plan sample size around realistic paired disagreement and clustering. With independent binary pairs, use a one-sided interval designed for the paired difference. With participant averages, use an interval valid for bounded cluster summaries, such as a variance-sensitive bound where its assumptions fit. [Newcombe on paired binary intervals](https://pubmed.ncbi.nlm.nih.gov/9839354/) · [Maurer and Pontil on variance-sensitive bounds](https://arxiv.org/abs/0907.3740)
- **Scope follows the sampling frame.** A holdout drawn from representative participants supports statements about that population. An arbitrary change in sensor, user population, or task can change the cost and accuracy relationship.
- **Confirmation and discovery can both fail.** The search may miss a genuinely better setting. A near-boundary improvement may also provide too little evidence to confirm. Record both the search result and the deployment decision, including checkpoint returns.
- **Relative protection assumes an acceptable baseline.** If the baseline fails a separately specified absolute requirement, a fallback to it is still a baseline result. Treat deployment as unresolved unless a candidate proves that requirement too.

## 9. Experiments that would distinguish the explanations

| Question | Comparison | What to report |
|---|---|---|
| Does the protocol transfer to unseen people? | On matched outer participant splits compare recording-level search, participant-grouped search, and participant-grouped search with independent confirmation. Use the same checkpoint within each split and vary checkpoint seeds across repeats. | Outer losses by participant, the proportion exceeding the one-sided margin, savings over all runs including fallbacks, and how often candidates are confirmed. |
| Is the bottleneck search or evidence? | On small quantized SNN problems with an enumerable parameter space and known data distribution, vary confirmation size and search budget separately. Include flat or disconnected feasible regions, a case where only the checkpoint qualifies, and a zero-initial-state, one-step network where the retention term vanishes. | True feasible points found, false approvals, useful candidates rejected, and best feasible cost against evaluations. |
| Does full AFDC justify its operators? | Compare the existing AFDC with a plain constrained differential-evolution baseline using constant scaling, clipping, and scalar crossover, plus coordinate search and PSO. Give them identical legal settings, search data, objective, initialization policy where applicable, and evaluation budgets. | Paired cost differences with intervals across checkpoint and split instances, performance at several evaluation counts including 620, wall time, and the final feasible cost. Follow up with a factorial operator comparison if the package shows a meaningful advantage. |
| Do the gains survive a stronger gradient baseline? | Repeat Direct Backprop using the same frozen checkpoint and parameter box, a finer penalty grid near the feasibility boundary, and multiple training seeds. Give methods access to the same labeled development pool and select finalists with the same confirmation rule. | The feasible cost–accuracy trade-off, sweep and training compute, and performance under matched wall time as well as reporting each method's native compute units. |
| Does the procedure generalize across workloads? | After fixing the protocol, evaluate on a held-out checkpoint family or a new event-audio task. Stress-test sparse inputs, rare classes, lighting shifts, and hardware-quantized settings. Use a fresh cohort for an independent DVS128 confirmation claim after the reported test results have informed the redesign. | Cost in the unit relevant to each task, uncertainty at the proper sampling unit, and fallback rates. Keep optimizer-seed variation distinct from participant and checkpoint variation. |

Start by preserving DVS128 participant and trial IDs and logging paired correctness and cost for the checkpoint and candidates. Run the grouped validation and confirmation comparison with the current AFDC first. That experiment tells you whether the next investment belongs in collecting independent evidence, improving candidate search, or both. [Companion data loader](../src/data.py) · [Existing coordinate-search implementation](../src/afdc.py#L359) · [COCO benchmarking procedure](https://numbbo.github.io/coco-doc/experimental-setup/) · [Heidelberg spiking datasets](https://arxiv.org/abs/1910.07407)
