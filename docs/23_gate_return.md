# Can an example receive its own influence back through another example?

30 December 2026 · [Plan 26](../plan.md#plan-26--screen-substantial-changes-to-edl-2026-12-30) · [Probe](../experiments/probe_gate_return.py) · [Reproduction](04_code_and_results_guide.md#25-plan-26-peer-gate-probe)

## Decision

**Investigate one extension to EDL.** Keep the evaluation of each example at weights discounted by its own history. Include the part of a peer's most recent update that would have changed if the original example's history had not switched that peer's ReLU gates. Apply the adjustment only when the original example is queried again.

The distinctive claim is the path **example A's past → example B's backward gate → B's weight update → A's next evaluation**. This makes EDL sensitive to a specific finite change in training that an accumulated vector of A's own gradients misses. It is a proposal, not a verified priority claim. Published work already covers the surrounding pieces, including gate switches in SAM. A useful paper would have to show that specifically closing this path changes learning in a beneficial way.

I would start with a single intervening update. Accumulating every inferred response as if independent produced a large opposing signal in a baseline replay. That version could overwhelm EDL. The similarity and centering direction remains shelved. There is no change to the production algorithm or the previously reported speed results.

## 1. Why this mechanism is worth isolating

[Current full EDL](../src/loo_toy.py) evaluates each example at its own shifted parameters and assigns the resulting gradient to that example's history. When A changes the weights, B can switch hidden units on or off. The associated change in B's gradient is credited to B. Subtracting A's history later leaves B's response in the model. That response can transmit or compensate for A's influence. Calling it memorization in advance would prejudge the question.

[Direction controls](14_directions.md) showed that the direction of the correction matters. [Layer controls](15_structure.md) found the largest disruption when scrambling the hidden layer, which also carried the largest share of the perturbation. Neither study establishes mediation by ReLU gates. The network in [ModMLP](../src/models.py) makes this path directly observable.

### A separating example

Consider scalar SGD, no momentum or decay. A has loss $(w-1)^2/2$ and updates $w=0$ to $1$ with step size one. Its direct history is $+1$. B has output $f_b(w)=b+\operatorname{ReLU}(w-b)$, target zero, half squared loss, and step size $1/2$. Compare two worlds, $b=1/2$ and $b=-1/2$.

* B sees the same output 1 and gradient 1 in both worlds. Both functions equal $w$ in a neighborhood of the factual point. Every local derivative there agrees.
* In both worlds the actual final weight is $1/2$. Subtracting A's full direct contribution gives $-1/2$. Replaying from zero without A gives zero in both worlds. In one world the gate is closed, in the other the prediction error is zero.
* Ask what B would write if **only its backward gate** were read at zero while the error signal remained 1. The gate at zero is closed in the first world and open in the second. After also removing A's direct contribution, the two evaluation points for A are 0 and $-1/2$. The next A gradients are $-1$ and $-3/2$.

This distinguishes the proposed readout from both direct subtraction and complete omission using the same observed updates. The toy uses full discount for clarity. It proves a distinction between quantities, not that one is more useful. An algorithm inspecting off-trajectory activations could also distinguish the cases.

## 2. Two versions of the change

### First choice — discount one update through a peer's backward gate

At update $t$ let $x_j$ be peer $j$'s first-layer input including a bias coordinate, $z_j$ its preactivation at its usual EDL evaluation point, $a_j$ its gradient with respect to the post-ReLU activation, and $U_i$ source $i$'s first-layer weight and bias history before this update. All other terms, including the peer's embedding, loss derivative and output matrix, are held fixed in this intervention.

$$
M_j=\mathbf{1}[z_j>0],\quad
M_{j|-i}=\mathbf{1}[z_j-\alpha U_i x_j>0],\quad
d_{ij}=a_j\odot(M_j-M_{j|-i}).
$$

For a full batch with $N$ rows, the difference of actual and patched mean gradients in this block is

$$
D_{i,t}=\frac{1}{N}\sum_{j\ne i}d_{ij}x_j^\top .
$$

For the next query of $i$ in consecutive full-batch steps, replace only the first-layer EDL evaluation weights by

$$
W^{\rm query}_{i,t+1}
 = W_{t+1}-\alpha U_{i,t+1}+\eta_t D_{i,t}.
$$

The plus sign follows by substituting the patched gradient in the most recent SGD step, holding the prior velocity fixed. The discount already appears in the gate test. All other layers retain their standard EDL shifts. During an actual trial, compute the next gradient at these weights in **both** forward and backward passes and feed that gradient to the usual optimizer and EDL history. Discard the extra term after one update. Set it to zero when first entering or leaving the active window. No new training objective, held-out gradient, or second learned model is required.

This is a controlled intervention on the backward computation. It is generally not the derivative of an ordinary forward loss evaluated at a single set of weights. The hypothetical gate is computed with an approximate EDL history, not a network retrained without $i$. No peer loss, output weight, embedding or other simultaneous trace is recomputed. It does not allocate interactions additively across sources. If no peer gates change, $D_{i,t}=0$ exactly. In a fixed linear model it collapses to EDL. The model still inherits any instabilities of the base method.

### Second choice — recompute the gate intervention as past responses change

A more ambitious version gives each source a velocity difference $v_i$ and weight difference $C_i$, initially zero. At each step, compute the peer mask at $z_j+(-\alpha U_i+C_i)x_j$. Preserve the fixed inputs and upstream gradients in that local test. With momentum $\mu$ and decoupled shrinkage $q$ update

$$
v_{i,t+1}=\mu v_{i,t}+D_{i,t},\qquad
C_{i,t+1}=qC_{i,t}+\eta_t v_{i,t+1}.
$$

Use $W-\alpha U_i+C_i$ for the source's evaluation. A prior response can now prevent a repeated gate crossing, or cause a new crossing. This is a nonlinear feedback system. There is no stability guarantee. The first check should compare against a small exact replay where the whole peer computation is allowed to change, separately measuring which information was intentionally kept.

**What was measured differs from either live version.** The numerical probe records the one-update term on ordinary B1. For accumulated values it evolves $v,C$ along that same B1 path using $-\alpha U_i$ alone in the gate test. It never feeds $C_i$ into the mask, source query, parameters, velocity or future histories. This measures a sum of controlled changes on a fixed path. It cannot predict a new optimizer's training curve.

## 3. Does the path exist in this checkout?

The [baseline](../experiments/factor_grok.py) uses analytic SGD for 200 updates and one-block EDL for updates 201–400. One CPU development run, seed 0, addition modulo 97, 20% train, 1,881 training examples, 512 ReLUs. The first 32 training rows serve as sources in the initial probe. For each source the script examines all 1,880 other training rows. At each checkpoint it reads the intervention from the current update and evaluates its effect on the source's **next hidden preactivation**, including the bias. No held-out labels were used. These are descriptive diagnostics from one shared trajectory.

[Single-update report](../results/gate_probe/v1_add97_f20_d128_h512_lr1_wd02_m9_B1a25_u201-400_t225-300-399_first32_allpeers_s0_cpu2_fp32.json)

| Update | Peer gate switches / 30,801,920 tests | Sources with nonzero response | Response / direct correction | Sources whose next gate pattern changes | Relative RMS error using one uniform peer |
|---:|---:|---:|---:|---:|---:|
| 225 | 34,348 | 32/32 | 1.61% | 3/32 | 36.99× |
| 300 | 62,342 | 32/32 | 1.29% | 6/32 | 30.64× |
| 399 | 51,172 | 32/32 | 1.43% | 5/32 | 29.44× |

The ratio is the norm of the stacked source responses divided by the norm of the stacked direct B1 hidden shifts. It is not a ratio of training gradients. For the last column, divide the sum of conditional variance traces by the sum of squared exact responses and take the square root. The variance is computed from all peers, not a Monte Carlo run. A single peer scaled by $(N-1)/N$ yields an unbiased estimate of the matrix difference but extreme error in these readouts. A nonlinear update evaluated using that estimate need not be unbiased.

[Momentum follow-up and direction checks](../results/gate_probe/v1_add97_f20_d128_h512_lr1_wd02_m9_B1a25_u201-400_t225-300-399_momentum_first8_allpeers_s0_cpu2_fp32.json). The first eight of the same sources were tracked throughout the window. The direction analysis was added after seeing the accumulated magnitudes.

| Update | One step / direct, eight sources | Accumulated / direct | Range with wrong source | Cosine with direct | Orthogonal norm fraction | Next hidden gate switches / 4,096 |
|---:|---:|---:|---:|---:|---:|---:|
| 225 | 1.58% | 1.05× | 0.34–0.36× | −0.830 | 55.1% | 98 |
| 300 | 1.25% | 2.83× | 1.27–1.34× | −0.843 | 52.9% | 324 |
| 399 | 1.41% | 4.48× | 1.68–1.85× | −0.882 | 46.4% | 387 |

Cosines are pooled across the eight sources. The orthogonal fraction projects out the direct preactivation shift separately for each source and reports the residual norm divided by the total response norm. Wrong-source controls rotate the eight accumulated matrices through each nonzero cyclic offset before evaluating them on the recipient's input. The rotations preserve the collection of matrices but not each recipient's response norm. Self-matching may arise partly from ordinary input alignment. These are neither independent replications nor significance tests.

**Interpretation.** The most recent response is small. The accumulated response points mostly against direct discounting and retains a component that cannot be copied by scalar rescaling of each source's preactivation correction. Large magnitudes might reflect compensation, repeated counting on a fixed trajectory, or amplification by the B1 approximation. A claim that this improves accuracy, speed, stability or memorization would be premature.

## 4. What the literature already covers

This targeted search extends the [EDL review](21_novelty.md). I searched web and arXiv records for combinations of “leave-one-out”, “cross-epoch”, “data reuse”, “Onsager correction”, “SGD trajectory”, “counterfactual replay”, “training data attribution”, “ReLU flips”, “activation patterns”, “grokking”, “frozen gates”, “backward Jacobian”, “SAM”, “momentum” and “interference”. The screen asks four questions. Does the method retain a source's history? Does it use that history to alter a different example's backward gate? Does it isolate the finite gate change while keeping the upstream signal fixed? Does it feed the resulting weight difference back to the original source during training?

| Closest work | What it rules out as a broad novelty claim | Distinction to defend |
|---|---|---|
| [Baek et al., §§2.2–2.3](https://arxiv.org/pdf/2405.03676#page=3), [Chen et al., NeurIPS 2023](https://papers.nips.cc/paper_files/paper/2023/file/e4d3fe32495088805bbbb4f1de63e947-Paper-Conference.pdf#page=4), [Singh et al., §3](https://arxiv.org/pdf/2502.02407#page=3) | Per-example perturbations, separating Jacobian and loss effects, and studying ReLU switches beyond local curvature in SAM already exist. This is the strongest overlap. | A's historical displacement is used on B. Only the change through B's mask is carried to A's next query. A same-example Jacobian perturbation does not perform this routing. |
| [DP-SAT, Appendix G.1](https://arxiv.org/pdf/2306.05651#page=18), [Attributing Data for SAM](https://arxiv.org/abs/2507.04059) | Using past gradients in perturbations and analyzing data influence under sharpness-aware training are established. | Keep separate histories for the receiving examples and change the subsequent training point of each receiver. |
| [Decoupled Descent](https://arxiv.org/abs/2604.27883), [iterative approximate cross-validation](https://arxiv.org/abs/2303.02732) | Correcting bias from reuse of the same data and tracking approximate omission trajectories are substantial prior work. The former studies a specific Gaussian mixture setting. | Target one nonlinear path. The scalar example shows why even perfectly replaying full deletion can measure a different quantity. |
| [Temporal dependence of training data influence](https://arxiv.org/pdf/2412.09538#page=5), [cross-epoch bias, Eq. 7](https://arxiv.org/pdf/2510.26185#page=4), [Source](https://arxiv.org/abs/2405.12186) | An example affects later gradients. Propagating its influence through a training sequence is well studied. A Hessian recurrence alone would be weak differentiation. | Within a fixed activation region the derivative of the mask vanishes. A finite crossing can survive even when local derivatives cannot distinguish two cases. The proposed intervention intentionally discards smooth paths. |
| [Neural Path Features](https://arxiv.org/pdf/2006.10529#page=3), [Two Training Clocks](https://arxiv.org/abs/2606.05863), [Grokking Can Be Steered](https://arxiv.org/abs/2611.19477), [SAM and grokking](https://arxiv.org/abs/2610.11206) | Separating ReLU gates from weights, freezing gates, and steering grokking through training choices are all occupied directions. | A different backward mask is evaluated for each ordered source and peer pair. A global freeze would remove many unrelated switches. |
| [Mechanistic Data Attribution](https://arxiv.org/pdf/2601.21996), [attribution and control during training](https://arxiv.org/abs/2609.33667), [edge and path interventions](https://arxiv.org/abs/1411.2127) | Linking examples to internal computation, steering training using attribution and isolating causal paths all have precedent. | The narrow contribution would be the training operation defined in §2. It does not identify a natural causal effect from observational training logs. |

Other directions screened include random subsets, as in [Data Banzhaf](https://proceedings.mlr.press/v206/wang23e/wang23e.pdf), and low-order extrapolation under [interference](https://arxiv.org/abs/2205.14552). They may help estimate interactions. Estimation alone gives little reason to change what EDL discounts. As emphasized by [Which Influence Are We Estimating?](https://arxiv.org/abs/2609.31214), the intervention matters. The same caution applies to describing the mask change as redundant information.

**Novelty assessment.** I found no exact match to all four criteria in the checked work. The combination could still be judged an incremental application of Jacobian perturbation unless the source-specific return has a demonstrable consequence. Several recent references are preprints. This is a targeted search with terminology and indexing limits, not a systematic priority guarantee. A method with an equivalent update under different terminology would supersede this claim. No claim of general-purpose learning follows from this proposal.

## 5. Cost and a finite decision

The exact all-source B1 gate test has $N(N-1)H$ comparisons per update for $H$ hidden units. Its one-block structure permits a source-peer input dot product followed by a scaled hidden vector plus bias. With input width $p$ this costs $O(N^2(p+H))$ for dense tests. An explicit parameter matrix for every source costs $O(NHp)$ memory, and dense cumulative matrices also make each pairwise test more expensive.

For one update, keep a list of changed gates and the previous inputs. For the next augmented input $x_i^+$ and incoming vector $r_i$, compute both products directly,

$$
D_{i,t}x_i^+=N^{-1}\sum_{j\ne i} d_{ij}(x_j^\top x_i^+),\qquad
D_{i,t}^\top r_i=N^{-1}\sum_{j\ne i}x_j(d_{ij}^\top r_i).
$$

Drop the bias coordinate when propagating to the embedding. A sufficient condition to skip a comparison is $|z_{jh}|>\alpha\|U_{i,h:}\|_2\|x_j\|_2$ for nonnegative discount. Indexing small normalized margins by unit could help avoid tests. The bound can be loose and indexing costs time. Sparse flips alone do not demonstrate a cheaper algorithm. Uniform one-peer sampling looks especially poor in §3.

**One bounded next decision.** On a small full-batch problem, verify the two products and the resulting source gradient against explicit matrices. Compare the isolated mask intervention with full replay and with gates held fixed. Then train using only the one-update version, alongside B1, a direct correction with matched per-source size, a wrong-source response matched in norm, and a fresh Jacobian perturbation. Use paired initializations. Set the common held-out quality target and time budget before training. Record failures, elapsed time, total work and peak memory, including all gate searches. Keep development seeds separate from any subsequent confirmation.

* Stop if the intervention fails the explicit calculation, has no effect on learning, or its benefit is reproduced by simple scaling or reassignment. In the last case the important information may be magnitude or regularization.
* If learning changes but getting to equal quality costs more, drop the efficiency claim. A mechanism result needs independent evidence that the isolated path accounts for the difference.
* Consider recurrent feedback only if the one-update test justifies the extra cost and a stability analysis explains when it is safe. Do not add the raw accumulated signal from §3.

This leaves a specific question for the paper. Does isolating the effect of A on the gates used to learn B, then discounting that effect for A alone, improve learning beyond what ordinary EDL and direct perturbations achieve?
