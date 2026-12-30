# What is new in echo-discounted learning?

30 December 2026 · [Plan 24](../plan.md#plan-24--literature-review-and-novelty-assessment-2026-12-30) · [Search record](21_search_record.md)

## Editorial decision

**Keep the paper. Narrow the originality claim to a particular optimizer and the evidence about when it accelerates modular generalization.** There is a credible algorithmic contribution. The underlying ideas have substantial precedent. The strongest objection is that a researcher could combine per-example sharpness-aware minimization with momentum from past perturbed gradients and arrive close to EDL. In fact, a simple, unnormalized, persistent version of that combination reproduces full EDL exactly with the coefficients below.

I found no verified earlier paper specifying the entire recurrence for this purpose, or testing its one-block approximation on modular grokking. This is a bounded literature finding. The mathematical equivalence below holds regardless of whether anyone previously published the combination. A search cannot establish independent invention, priority or a journal acceptance probability.

| Candidate claim | Assessment | What survives |
|---|---|---|
| Memorization can suppress useful learning signals | Established | Test whether an intervention based on a sample's own history helps in the modular setting. |
| Reduce the influence of an observation before reusing it | Established in several forms | A deterministic parameter-space implementation using the gradients already computed in this run. |
| Evaluate each example at different weights | Established by 1-SAM | Which direction, how long it persists, and how it is coupled to the model update. |
| Use earlier perturbed gradients for a later weight perturbation | Established by DP-SAT and OptSAM | Separate, persistent, unnormalized buffers keyed to training examples. |
| Full EDL as a new optimization principle | Weak | A specific instance of simultaneous gradient descent and ascent. The rates and choice of state are the contribution to evaluate. |
| Subtract a kernel diagonal or derive a spectral bound | Limited as standalone novelty | A useful derivation for this rule under restrictive assumptions. There is an exact negative-ridge connection in a special case. |
| Compress history into one block (B1) | Plausible engineering contribution | A particular temporal approximation to the example-specific perturbations and evidence of its cost at equal quality. Priority for compression itself is unresolved. |
| Perpendicular corrections can matter | Projection has precedent | The matched direction, magnitude and temporal controls on these tasks are informative. |
| Speed up grokking via perturbed weights | Established | Quantify what the persistent example index adds over existing alternatives. |
| Faster than the best contemporary methods | Unestablished | The existing speed claim applies to the schedules actually timed. |

## 1. The strongest challenge comes from the update itself

### What the implementation computes

Consider the full-batch SGD path of [LOOTrainer.step and forward](../src/loo_toy.py). Each example uses its own history, initially zero. Assume a fixed discount $\alpha>0$ and no clipping. Use $N$ examples, learning rate $\eta$, momentum $\mu<1$, decoupled decay $\lambda$ and define

$$
q=1-\eta\lambda,\qquad
h=\frac{\alpha\eta}{N(1-\mu)},\qquad
p_{i,t}=-\alpha u_{i,t}.
$$

In these coordinates the full algorithm is

$$
\begin{aligned}
g_{i,t}&=\nabla\ell_i(\theta_t+p_{i,t}),\\
m_{t+1}&=\mu m_t+\frac{1}{N}\sum_i g_{i,t},\\
\theta_{t+1}&=q\theta_t-\eta m_{t+1},\\
p_{i,t+1}&=q p_{i,t}+h g_{i,t}.
\end{aligned}
$$

The **plus sign** in the last line is decisive. Subtracting a stored descent displacement means adding a decayed sum of previous gradients. Each gradient is computed at that example's own shifted weights and feeds both recurrences. For the shared embedding, interpret the two stored row contributions as scattered back into weight space, adding them if the two input symbols coincide.

### Exact descent–ascent interpretation

This is a derivation from the repository code, not a result attributed to a paper. For fixed positive $h$ define

$$
F(\theta,p)=\frac{1}{N}\sum_i
\left[\ell_i(\theta+p_i)-\frac{1-q}{2h}\|p_i\|^2\right].
$$

Then $\nabla_\theta F=\bar g$ and $Nh\nabla_{p_i}F=h g_i-(1-q)p_i$. Thus the code takes **simultaneous** steps from the old state. It uses momentum descent with decoupled decay on the shared weights and plain ascent with step $Nh$ on each perturbation. No approximation or Taylor expansion is needed. For constant $0\le q<1$, the perturbation is an unnormalized exponentially weighted sum. With zero decay it is a cumulative sum.

Three implications matter for review.

1. This is an instance of a standard [descent–ascent framework](https://arxiv.org/abs/1906.00331) with a particular choice of variables and rates. The cited convergence assumptions do not automatically hold here. A nonlinear loss can be nonconcave in the ascent variables, the inner maximum need not exist, and the code never solves an inner maximization. A given perturbation can even reduce the loss.
2. Standard SAM typically builds a fresh radius-constrained perturbation at the current weights before computing the training gradient. EDL retains a separate state and evaluates once per example at its current shifted point. Different algorithms can have related objectives. An implementation of the displayed recurrence under a different name would be **the same algorithm**.
3. The identity does not extend unchanged to B1, clipped or adaptive discounts, random-identity controls, or an Adam preconditioner. In particular B1 compresses a matrix history and omits a covariance term. Do not present the full-state identity as its exact objective.

### How close can a memoryless rule get?

With smooth losses and a small shift, $g_i(\theta+p_i)\approx g_i(\theta)+H_i(\theta)p_i$. If $p_i$ is replaced by $c g_i(\theta)$, the leading correction is $c H_i g_i=\nabla_\theta(c\|g_i\|^2/2)$ for constant $c$. This links an **instantaneous** unnormalized control to [per-example gradient regularization](https://arxiv.org/pdf/2303.17940). EDL's actual buffer can point elsewhere. The approximation is local within smooth regions and can break across ReLU boundaries. It motivates a control, without establishing a mechanism.

### What does an echo measure?

The momentum implementation credits a gradient with the factor $1/(1-\mu)$ immediately. At the experimental $\mu=0.9$ this gives ten times the first realized contribution before future optimizer steps. See [the attribution check](03_echo_discounted_learning.md#92-results-in-results-that-were-not-reported-in-any-doc) and the code above. Even an exact decomposition of a realized path would miss the changes in every later gradient caused by removing a sample and retraining. Use **discounted gradient history** in the manuscript. Treat “removing memorization” as a hypothesis.

## 2. Closest papers, compared by update

The rows below separate the axis along which a perturbation is indexed from the information used to construct it. These distinctions are more diagnostic than differences in motivation.

| Source and evidence | What it already does | Material difference from full EDL |
|---|---|---|
| [Foret et al., SAM](https://arxiv.org/pdf/2010.01412), algorithm and m-sharpness discussion. [Andriushchenko & Flammarion, ICML 2022](https://proceedings.mlr.press/v162/andriushchenko22a/andriushchenko22a.pdf), 1-sharpness | Compute a descent gradient at perturbed weights. The perturbation can be local to a subset as small as one example. | The usual first-order perturbation uses a fresh local gradient and a radius. |
| **[Baek, Kolter & Raghunathan, ICLR 2024](https://arxiv.org/pdf/2405.03676), §§2.2–2.3** | Explicitly compute one perturbation per sample in 1-SAM. The hybrid controls separate changes to the logit factor and the Jacobian. | Current sample gradient versus persistent sample history. Their hybrid tests also predate any broad claim to isolating parameter versus logit effects. |
| **[Park et al., ICML 2023](https://proceedings.mlr.press/v202/park23g.html), [Appendix G.1, equations 13–15](https://arxiv.org/pdf/2306.05651#page=18)** | DP-SAT-Momentum constructs the next ascent direction from accumulated previous perturbed gradients. This is the closest temporal match. | A shared privatized, normalized direction. EDL retains individual directions and magnitudes. Removing privacy operations and splitting the buffer by example would be a new control, not a reproduction of their published method. |
| [Xie, Pethick & Cevher, SAMPa](https://papers.neurips.cc/paper_files/paper/2024/file/5bf2b802e24106064dc547ae9283bb0c-Paper-Conference.pdf#page=3), OptSAM display | Explicitly considers perturbing with the previous perturbed gradient and using one gradient evaluation per update. | Shared normalized last gradient. OptSAM is a comparator in this paper, distinct from the authors' final SAMPa. |
| [Becker et al., Momentum-SAM](https://arxiv.org/pdf/2401.12033), eq. 5 and Alg. 1. [Li & Giannakis, VaSSO](https://arxiv.org/pdf/2309.15639), eq. 4 | History determines where to evaluate a gradient. | MSAM uses a **negative** normalized shared momentum direction in its convention. VaSSO smooths ordinary stochastic gradients for the ascent direction. Neither matches the positive, per-example recurrence above. |
| [Zhou et al., δ-SAM](https://aclanthology.org/2022.findings-emnlp.417/) and [Behdin et al., mSAM](https://arxiv.org/pdf/2302.09693) | Approximate per-instance perturbations by reweighting, or separately perturb micro-batches and average their updates. | Reweighted shared or fresh subgroup perturbations. δ-SAM is a weaker direct comparator than actual 1-SAM for the identity question. |
| [Song et al., DGSAM](https://arxiv.org/pdf/2503.23430), §4, eqs. 4–5 | Compute successive domain-specific perturbations and reuse gradients for descent. | A sequential path through domains starting at the shared model each iteration. Persistent parallel histories by example are different even if each domain held one example. |
| [Liu et al., LookSAM](https://arxiv.org/pdf/2203.02714#page=4), Fig. 3 and eq. 5 | Break the perturbed gradient into parallel and orthogonal components relative to the ordinary gradient, reusing the latter between refreshes. | EDL tests a different source of the correction and different controls. Projecting the correction or the shifted gradient gives the same orthogonal vector since the ordinary gradient projects to zero. |
| [Meng, Cao & Zou, PEGR](https://arxiv.org/pdf/2303.17940), introduction and theory | Analyze the mean squared per-example gradient norm as a regularizer for signal learning and noise memorization. | An explicit current-gradient penalty. No recursive history in its evaluation point. |
| [Zheng et al., ATTA](https://arxiv.org/abs/1912.11969) | Carry adversarial examples across epochs. | The retained perturbations act on inputs. This is a precedent for persistence, outside weight-space optimization. |

## 3. Older ideas that limit the conceptual claim

**Fractional removal.** In [Minka's Power EP](https://tminka.github.io/papers/minka-power-ep.pdf#page=2), eqs. 11–12, dividing an approximate distribution by a fractional power of one site subtracts a fraction of that site's natural parameters. The algebra of a partially removed contribution is old. EP then projects a distribution and updates a site. EDL uses a loss gradient at a displaced neural network and has no such projection. An analogy in natural parameters does not equate the two recursions.

**Reducing self-prediction bias.** [Prokhorenkova et al., CatBoost](https://arxiv.org/pdf/1706.09516), §4.2, use ordered training prefixes so a point's own target has not trained the model supplying its residual. [Bayat et al., Memorization-Aware Training](https://arxiv.org/pdf/2412.07684) directly motivate intervention by the loss of training signal after memorization and use held-out predictions to shift logits. EDL changes the forward and backward evaluation point with no auxiliary held-out predictor. Its history cannot guarantee exclusion.

**Estimating influence.** [Nickl et al., Memory Perturbation Equation](https://papers.neurips.cc/paper_files/paper/2023/file/550ab405d0addd3de5b70e57b44878df-Paper-Conference.pdf) study sensitivity to data changes, including during training. [Bae et al., Source](https://arxiv.org/abs/2405.12186) approximate how changes propagate through training. EDL instead feeds a trajectory-dependent vector back into the next update. The older project summary that attribution only happens after training is too broad.

**Storing sample histories.** [Defazio et al., SAGA](https://arxiv.org/pdf/1407.0202), §2, use a derivative table for variance reduction. [Xu et al., DP-PMLF](https://arxiv.org/pdf/2511.08841#page=4) compute an exponentially weighted gradient history for each sample before clipping. These methods undercut any claim to inventing sample-level gradient memory. Their histories enter gradient processing rather than defining each example's shifted network.

**Factorization.** [Goodfellow's per-example gradient computation](https://arxiv.org/pdf/1510.01799) and [Roulet & Agarwala](https://arxiv.org/pdf/2510.00236) use the structure of example gradients to avoid materializing every entry for useful statistics. For an affine layer a sample's weight gradient factors into a backpropagated vector and an activation. B1 replaces $\sum_j w_j d_j x_j^\top$ by $(\sum_j w_j d_j)(\sum_j w_j x_j/\sum_j w_j)^\top$ within one example's time window, up to the common gain. It drops a weighted cross-covariance. The specific use in [forward and backward corrections](../experiments/factor_grok.py) and the [measured accuracy–cost tradeoff](08_factors.md#what-changed) are defensible. A claim of first-ever rank-one compression would need a separate compression review.

## 4. What the kernel result means

[Jacot, Gabriel & Hongler](https://arxiv.org/abs/1806.07572) supply the tangent-kernel background. Consider scalar fixed features $x_i$, squared error with the one-half convention, zero initialization, no momentum or decay, and full EDL. Write $X$ for the feature matrix with rows $x_i^\top$, $K=XX^\top$, $D=\operatorname{diag}(K_{11},\ldots,K_{NN})$, $u_i=b_i x_i$ and $\theta=X^\top b$. From the update,

$$
\tilde z=(K-\alpha D)b,\quad z=Kb,\qquad
b_{t+1}=b_t-\frac{\eta}{N}[(K-\alpha D)b_t-y].
$$

Thus the discounted residual sees the shifted kernel. The actual model still predicts with $K$. If $A=K-\alpha D\succ0$ and $0<\eta/N<2/\lambda_{\max}(A)$ then $b_\infty=A^{-1}y$. For equal squared norms $D=dI$ this gives

$$
\theta_\infty=X^\top(K-\alpha dI)^{-1}y.
$$

This is the **negative-ridge estimator formula** with dual shift $-\alpha d$ in unaveraged units. [Kobak, Lomond & Sanchez](https://arxiv.org/pdf/1805.10939) already study negative ridge. The equality concerns the estimator at convergence. A negative quadratic penalty can make a primal minimization problem unbounded, and the formula says nothing by itself about test risk, speed or adaptive features.

For $D\succ0$, congruence gives $A\succeq0$ exactly when $\alpha\le\lambda_{\min}(D^{-1/2}KD^{-1/2})$. This is a standard matrix argument. Equality can leave a zero mode. If $K$ is singular with positive diagonal, a positive discount already gives a negative direction in this model. Congruence preserves inertia, not generally eigenvalues. Claiming that every ordinary mode loses exactly $\alpha$ in learning rate requires additional normalization.

**Empirical caution.** [The original diagnostic](../src/loo_toy.py) computes a normalized Gram matrix of per-example loss gradients at evaluation points. This differs from a fixed scalar-output tangent kernel. The MLP experiments use multiclass cross-entropy, moving features, momentum and decay. The diagnostic can motivate a hypothesis, but the theorem supplies no numerical stability guarantee for those runs.

## 5. Is the grokking result itself new?

[Power et al.](https://arxiv.org/abs/2201.02177) established the delayed-generalization benchmark. The most relevant competition is a set of methods that could explain or reproduce the same speed gain. Preprint dates below refer to public records, not acceptance or evidence of influence on EDL.

| Work | Competing explanation or comparison |
|---|---|
| **[Harwani, 8 October 2026 preprint](https://arxiv.org/pdf/2610.11206#page=6), §5.1** | SAM with weight decay already accelerated generalization in modular addition with one- and two-layer transformers, including modulus 97. The paper reports up to fourfold epoch acceleration. Its epoch ratios cannot be ranked against B1 wall times. This predates the project's 22 October internal record. |
| [Lee et al., Grokfast](https://arxiv.org/pdf/2405.20233#page=3), Alg. 2 | Amplify the slow component of the aggregate gradient. Tests whether filtering history alone suffices. |
| [Prieto et al., StableMax and ⊥Grad](https://arxiv.org/abs/2501.04697) | Address numerical saturation and radial logit scaling. Distinguish projection relative to weights from EDL projecting a correction relative to the ordinary gradient. |
| [Zhou et al., NeuralGrok](https://arxiv.org/abs/2504.17243) and [Walker et al., GrokAlign](https://arxiv.org/abs/2506.12284) | Learn a gradient transformation or regularize Jacobian alignment. These establish a broader tradition of intervening in gradient geometry. |
| [Saheb Pasand & Dohmatob, Egalitarian GD](https://arxiv.org/abs/2510.04930) | Equalize speeds along gradient singular directions. Include a faithful implementation if claiming leadership over matrix optimizers. |
| [Tiwari et al., radial suppression](https://arxiv.org/abs/2606.32000) and [Kazanskii, GeomDR](https://arxiv.org/abs/2607.11666) | Change activation norms or representation dimensionality. Both address delayed generalization with a different intervention. |
| [Ta, phased norm-gated decay, 25 December 2026 preprint](https://arxiv.org/abs/2612.41913) | Timing regularization around memorization is itself a competitive strategy. This public record is later than the original internal work, relevant to the submission. Compare to an ordinary schedule with precisely the same switch points. |
| [Cross-Sample Gradient Interactions, submission record](https://openreview.net/forum?id=Sg4T7eZhY1) | **Unverified lead.** The [indexed abstract](https://acceptodds.com/papers/iclr2027-60367) describes a penalty on cross-example gradient conflict. The primary text was inaccessible during review. Recheck before submission. No priority decision rests on it. |

## 6. What the existing results can support

| Evidence | Safe reading | Remaining alternative |
|---|---|---|
| [Original identity comparison](02_confirmatory_preregistration.md) | Swapping histories disrupted the gain. | Wrong-example shifts can actively hurt. The sparse embedding control transfers stored row values to the recipient's token positions, not a literal permutation of dense parameter vectors. This control alone does not isolate historical information from current example direction. |
| [Repeated timings](09_repeat.md) | On 20% addition modulo 97, one-block EDL saved a median 34.7% elapsed time and 42.7% **modeled** arithmetic versus the fastest eligible conventional schedule per seed. Eight seeds, five runs each. | One GPU, one task setting, incomplete arithmetic model. This does not measure full-history EDL against SAM. |
| [Direction controls](14_directions.md) and [structure controls](15_structure.md) | Perpendicular-only correction beat conventional, length-matched and random perpendicular comparators on 16 fresh seeds. Layer and temporal remapping also mattered. | An instantaneous 1-SAM correction could contain a similarly useful direction. Computing both gradients has a cost. |
| [Operation transfer](16_operations.md) | Full EDL reached sustained 99% earlier than both SGD variants in 24 paired cases across three further operations. | Same architecture and modulus, related splits and reused seeds. These are not 24 independent datasets or timing wins. |
| [MNIST](10_image_b1.md), [transformer](17_transformer.md), [limits](19_limits.md), [forecasts](20_forecast.md) | Clear boundaries on efficiency, stability and predictability. | Keep these results visible. A general-purpose EDL program can wait. |

The [original baselines and audit notes](04_code_and_results_guide.md) document local reimplementations, uneven logging and incomplete old grids. The [original protocol's post-hoc notes](02_confirmatory_preregistration.md) also explain why chronology cannot be established from the initial commit. Distinguish the earlier test-threshold screens from the later validation-based studies.

## 7. The experiment that changes the novelty verdict

**Does retaining the same example's history help beyond a fresh perturbation or a shared history?** Start with one full-batch modular addition setting and identical initial weights, data partitions, optimizer and schedule. Use full-state EDL to test the rule. Time B1 separately as the practical approximation.

| Arm | Purpose |
|---|---|
| Matched no-echo schedule, tuned smoothed SGD and Grokfast-EMA | Conventional, schedule and aggregate-history controls. |
| SAM with weight decay and 1-SAM | Published batch and sample perturbations. Give each a real radius search on development seeds. |
| Instantaneous sample gradient with the same per-sample shift length as EDL | Keep identity and scale while replacing direction. Treat this as a diagnostic with a specified source for the lengths, never a cheap deployable baseline. |
| Per-example last shifted gradient only | Discard older directions. Match perturbation norm or tune its scale so a shorter buffer is not simply a smaller step. |
| Shared decayed history of shifted gradients | Remove the index but keep persistence. Normalize scale explicitly. This is a derived ablation, not the published private algorithm. |
| Full EDL and B1 | Report exact rule and compressed schedule separately, each against its matched control. |

For a clean direction diagnostic, maintain a shadow history in each arm using its own past applied sample gradients. At each step use its pre-update norm and the candidate unit direction, declaring zero-direction handling in advance. A cheaper first check can branch from common checkpoints for one update, but it cannot establish the long-run result. Include the ordinary SAM and 1-SAM arms without shadow buffers for actual cost comparisons.

Freeze validation tuning budgets, seeds, evaluation cadence, deadline and miss handling before confirmation. Reuse the [sustained-validation and delayed-test protocol](09_repeat.md), report paired seed uncertainty and failures, then compare synchronized elapsed time, peak memory and modeled work separately. Measure time to fit and the subsequent delay separately if claiming a shorter grokking delay.

* If current-gradient or last-gradient controls match EDL within a predeclared practically meaningful margin, weaken the historical-credit explanation. A cheaper implementation could still be useful.
* If a shared history matches EDL, the evidence for storing an individual buffer weakens.
* If full EDL beats both alternatives and B1 retains the gain at lower measured cost, the central algorithmic and practical claims strengthen. No finite benchmark proves priority.

## 8. Suggested manuscript wording

> We study whether the history of an individual example's gradients can shorten delayed generalization in modular arithmetic. Echo-discounted learning evaluates each example at shared parameters shifted by a decayed, unnormalized sum of its own past gradients evaluated at shifted parameters. The full-batch rule has a simultaneous descent–ascent interpretation related to individual sharpness-aware training and history-based perturbations. We evaluate a one-block approximation, test which components of the resulting update carry the benefit, and document settings where the advantage does not transfer.

Use the comparisons in §2 alongside this paragraph. Reserve any claim that accumulated history is necessary for the direct controls above. Avoid “first,” “exact leave-one-out,” “guaranteed stability for neural networks,” and “state of the art” on the present evidence.
