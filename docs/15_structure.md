# Experiment 10 · Which properties of EDL's direction matter?

29 December 2026 · [Plans 18 and 18a](../plan.md) · [Interventions](../experiments/structure_controls.py) · [Follow-up](../experiments/temporal_repair.py) · [Data and replay](04_code_and_results_guide.md#18-plan-18-layer-direction-and-temporal-structure)

## Finding

**Which parameters receive the correction matters. The largest loss came from scrambling the hidden layer.** On modular addition, perpendicular-only EDL reached and retained 99% on 16/16 fresh seeds. It won against each random remapping on all 16, including a follow-up that matched both the layer lengths and correlations between updates. That follow-up recovered the required share of EDL's gain on **0 of 13** eligible pairs.

EDL corrections were highly persistent. Their median adjacent-step cosine was 0.9732. The corrected within-layer control reached 0.9729, yet needed a median 2,550 updates among hits versus 1,275 for EDL. Preserving temporal consistency alone or together with layer allocation was insufficient. Temporal consistency could still help when the directions remain aligned with the actual model.

![Individual 99% crossings and misses for the matched controls and layer interventions](../results/structure/v1_add97f20_a25_m9_u201-400_t4000_valhalf_C-Q_GF-GT-LF-LT-LTfixOi10_E-H-O-EHO_s7001-7016.png)

## Results

The first three columns after the method use the 99% scoring target. Updates are medians among hits. Retention requires a second check on scoring and test data. Both accuracy columns use all 16 seeds. The final column counts interventions that recovered at least 80% of the reference saving and met the accuracy checks, among the 13 eligible pairs.

| Method | Hits | Retained | Updates | Scoring at 1,000 | Final test | Recovered |
|---|---:|---:|---:|---:|---:|---:|
| Conventional | 13 | 13 | 2,600 | 0.00% | 99.87% | — |
| Perpendicular EDL (Q) | 16 | 16 | **1,275** | **96.79%** | 99.93% | Reference |
| Global, fresh (GF) | 14 | 14 | 2,800 | 0.00% | 99.73% | 0/13 |
| Global, fixed (GT) | 12 | 11 | 2,325 | 0.00% | 99.80% | 0/13 |
| Within layers, fresh (LF) | 15 | 15 | 2,800 | 0.00% | 99.83% | 0/13 |
| Within layers, fixed and corrected (LTfix) | 13 | 13 | 2,550 | 0.00% | 99.84% | 0/13 |
| Scramble embedding (E) | 16 | 16 | 1,525 | 72.18% | 99.91% | 5/13 |
| Scramble hidden (H) | 14 | 12 | 3,075 | 0.21% | 99.60% | 0/13 |
| Scramble output (O) | 16 | 16 | 1,525 | 79.28% | 99.92% | **10/13** |
| Scramble all three (EHO) | 0 | 0 | — | 0.85% | 0.93% | 0/13 |

### How much did temporal consistency help?

The fixed maps sometimes helped relative to fresh remapping. The gains were smaller than EDL's and sensitive to misses. For example, at 90% the global fixed map was earlier on 12/16 seeds and saved a median 100 updates against the fresh map. Q still saved a median 1,025 updates against the fixed map. At both 90% and 95% every valid remapping recovered the gain on 0/15 eligible pairs. All differences below are within-seed comparisons at 99%. Positive savings favor the first method.

| First vs second | Earlier / tied / later among common hits | Median saved | Only first hit / only second hit / neither |
|---|---:|---:|---:|
| Global fixed vs fresh | 8 / 0 / 3 | 150 | 1 / 3 / 1 |
| Within layers corrected vs fresh | 7 / 0 / 5 | 200 | 1 / 3 / 0 |
| Within layers vs global, fresh | 7 / 0 / 6 | 50 | 2 / 1 / 0 |
| Within layers corrected vs global fixed | 4 / 0 / 5 | −100 | 4 / 3 / 0 |

### Where did scrambling hurt?

- **Hidden.** Q won on 16/16 seeds. Scrambling H cost a median 1,725 updates on 14 common hits. On all 14, H was also slower than scrambling E or O. H missed on 7004 and 7009 and lost retention on 7002 and 7005. Its median training accuracy at update 400 fell to 66.72%, versus 100% for Q, E and O. The intervention disrupted training itself, so the delay cannot be attributed solely to slower generalization.
- **Embedding and output.** Q won on 13/16 against E and 12/16 against O. The median paired delays were 300 and 150 updates. O still recovered most of Q's saving on 10/13 pairs, enough to pass the recovery rule. At 90% and 95% O recovered on 11/15 and 12/15, while E recovered on 8/15 and 9/15. The output result depends partly on the threshold.
- **All three.** EHO never reached even 90%. It preserved the signed layer projections and lengths of its own evolving proposal. Its median training accuracy was 71.69% at step 400 and median final test accuracy was 0.93%. All checkpoints were finite.

There is an important difference in perturbation size. On the Q path the hidden layer accounted for a median 66.14% of total squared correction length, versus 8.75% for the embedding and 25.05% for the output. Scrambling a larger vector can cause more damage. Each scrambled run also changes its later proposals. The comparison identifies the most consequential intervention here. It cannot rank the layers per unit of perturbation, prove hidden-only EDL sufficient, or separate the hidden residual's orientation from its own time structure.

### Numerical checks and exclusions

The original within-layer fixed map failed the output correlation check on all 16 seeds, with median error 0.01920. The corrected follow-up reduced the median to 0.00067. The worst error across all matched layers and seeds in that follow-up was below 0.00582. Global fixed error was below 0.00333. Fresh maps had mean absolute cosine below 0.00724 in every checked group. Maximum relative length and angle errors were below 0.000001.

The main panel ran 160 trajectories. The follow-up ran 48, including 32 repeated conventional and Q trajectories. The saved curves, hits, test outcomes and Q diagnostics for those repeats matched exactly. The merged analysis counts 176 distinct seed and method combinations, including the failed LT match for audit. Each CUDA graph matched eager weights and momentum exactly over the first 50 tail steps.

## What the controls preserve

[Experiment 9](14_directions.md) established a directional advantage on modular addition. It found no consistent advantage on MNIST. This experiment focuses on the task with a reproducible effect and uses **perpendicular-only EDL** as the reference, denoted by Q. The question is whether the effect survives changing which parameters receive the correction while preserving its distribution across layers, its consistency across updates, or both.

For a batch gradient $g$ and one-block proposal $e$, Q adds the component $q$ of $e-g$ perpendicular to $g$. As in [Experiment 8](13_components.md), all measurements are before momentum and weight decay. Each trajectory has its own weights and velocity after the shared prefix. E, H and O denote the tied embedding, hidden affine layer and output affine layer. Each affine layer includes its bias.

### Test A · Preserve the pattern over time but change the coordinates

Each arm receives the sequence of corrections from its seed's Q run. It permutes coordinates and multiplies them by random signs. The same signed permutation on every update preserves all pairwise dot products, while drawing a new one each time removes that consistency. Random generators are private to each seed and group. The fixed and fresh versions use the same first nonzero draw.

| Map | New permutation each update | Same permutation throughout |
|---|---|---|
| Across all parameters | GF preserves total length | GT also preserves global temporal correlations before projection |
| Separately within E, H and O | LF preserves the three lengths | LT also preserves each layer's temporal correlations before projection |

We remove the component along the receiving trajectory's own gradient and restore the source length. Global maps do this once, layer maps once per layer. The latter enforce the stronger condition of perpendicularity within each layer. Original Q need only be perpendicular globally, so the global versus layer comparison changes both allocation and that constraint. Test B explicitly preserves the signed gradient projections.

**Match check.** Projection can disturb the correlations. We measured every pair of nonzero updates from 202 through 400. For a matrix of unit correction rows $U$, the entries of $UU^\top$ give their cosines. We excluded the diagonal. A fixed map must have mean absolute difference from Q's corresponding entries below 0.01. For a fresh map the mean absolute cosine must be below 0.02. Both tests apply globally and separately to every matched layer. The tolerance for maximum relative length and absolute angle errors is 0.0001.

**Post-hoc follow-up.** The first two original LT runs missed the output-layer tolerance. We retained the original records and excluded this arm from the conclusions. On development seed 0 we checked a way to restore the output correlations. The follow-up kept the fixed maps and adjusted the output direction at each step against its own previous normalized output corrections. With those rows in $A$ and the target cosines from Q in $c$, we took ten steps on $\|Au-c\|^2/2$ with step size $1.5/\text{rows}(A)$. Each step removes the component along the current output gradient and restores unit length. We finally restore the source output length. No future correction, scoring label or test outcome enters this adjustment. This follow-up uses the same seeds and has a different intervention from LT.

### Test B · Change a layer's direction while keeping its gradient scaling

Here each arm computes its own Q proposal at its current weights and advances its own one-block history. In a selected layer $l$, split $q_l$ along and perpendicular to its local gradient $g_l$.

$$
p_l=\frac{g_l^\top q_l}{g_l^\top g_l}g_l,\qquad
q'_l=p_l+\|q_l-p_l\|_2 u_l.
$$

The unit vector $u_l$ is a fresh Gaussian direction projected off $g_l$ and normalized. Thus the layer's length and signed contribution to the global gradient dot product are preserved. Every other layer keeps its own Q proposal at that state. Subsequent gradients can change throughout the network. We run this intervention separately in each layer and in all three together. The single-layer and all-layer arms share the noise stream for each selected layer. These interventions scramble both orientation and persistence in the selected residual.

## Protocol and decision rules

- **Model and schedule.** Seeds 7001–7016. Fresh splits following the [Experiment 9 protocol](14_directions.md#protocol). Full-batch addition modulo 97 on 1,881 training pairs, 1,882 scoring pairs and 3,764 test pairs. The embedding dimension is 128 and the hidden layer has 512 ReLU units. Momentum 0.9, echo discount 0.25, learning rate 1 and weight decay 0.02 through step 400. Intervention steps 201–400. All arms then use learning rate 2, decay 0.01 and smoothing 0.3 through 4,000.
- **Hit.** Third consecutive check at or above 99% scoring accuracy, every 50 updates. Retention requires 99% on both scoring and test 200 updates after that hit. Every arm also has a fixed final test. Misses are shown separately and have no imputed update. Secondary 90% and 95% milestones use delayed scoring only and the same final margin.
- **Loss from changing the direction.** Q must hit earlier, retain the target and finish within 0.5 percentage points or better of the comparison on test. A finite miss loses to such a Q hit. Require 12 of 16 wins. Ties and numerical failures cannot win.
- **Recovery.** At least 12 seeds must have both conventional and Q hits, with Q earlier and retained. On at least 75% of those pairs the intervention must save at least 80% of Q's update saving relative to conventional training, retain the target and finish within 0.5 percentage points or better of Q on test. An arm could be consistently later and still recover most of the gain. Failure to pass either rule leaves an inconclusive comparison.
- **Scope.** The comparison counts optimizer updates. CUDA jobs overlapped and the controls have different costs. No wall-clock or compute saving is inferred. The randomization tests use one draw stream per seed and condition. The consistency thresholds are descriptive decision rules.
