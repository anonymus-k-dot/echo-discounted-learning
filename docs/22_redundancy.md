# What should count as an echo?

30 December 2026 · [Plan 25](../plan.md#plan-25--redundancy-independent-evidence-and-echo-sharing-2026-12-30) · [Checks](../experiments/check_redundancy.py) · [Saved values](../results/redundancy/v1_linear_lr0.5_a0.5_m0_wd0_t2-64_copies1-2-4_split1-3_noise0.25.json)

**Decision.** Keep EDL's gradient evaluation rule. Change the unit of memory from a database row to the observation that generated it when that relationship is known. Use independent sources to estimate which part of the history is common. Treat usefulness as a separate question about prediction on fresh sources. A similarity score alone cannot answer all three questions.

This is a mathematical proposal and a CPU reference check. Neither the existing trainer nor the grokking results use this extension.

## 1. Three quantities that should stay separate

Let $D_i$ be an observation, $H$ the evidence already available, $\Theta$ the unknown rule or parameter of interest, and $Y_*$ the desired answer on a fresh independent source with input $X_*$. Include the observation design and known metadata in the conditioning set. Choose the target population first, because predicting another view of a known object and predicting a new object are different tasks.

**Incremental predictive information.** Define

$$
G(i\mid H)=I(Y_*;D_i\mid X_*,H).
$$

Under the true probabilistic model this is the expected reduction in optimal predictive log loss. Call an observation completely predictively redundant relative to $H$ when $G=0$. An exact copy of something in $H$ adds zero. An irrelevant independent measurement also adds zero. For learning about a latent rule directly replace the prediction target by $\Theta$. If $G(i\mid\varnothing)>0$, the fraction $1-G(i\mid H)/G(i\mid\varnothing)$ measures diminished information under the same design. It can be negative through synergy. It is not a probability of copying, and it depends on the rest of the evidence. This definition uses population expectations, not an estimate obtained from a single gradient.

**Repeated evidence.** Let $s_i$ identify the acquisition event that supplied the evidence in row $i$. Exact replicas share an event. Different measurements can have identical recorded values. A hard relation is $S_{ij}=\mathbf{1}\{s_i=s_j\}$. With a generative model for uncertain linkage and metadata $M$, use a posterior co-membership matrix

$$
S_{ij}=\Pr(s_i=s_j\mid M).
$$

This measures shared origin. It can capture a copy even when a known transformation changes its appearance. Two views may still add information about different aspects of the object. Grouping them is then a choice of generalization unit, not a proof of redundancy. For overlapping sources or partially correlated errors a partition may be inadequate. In a random-effects model $Y_{sv}=f_\Theta(X_{sv})+B_s+\epsilon_{sv}$ with independent, centered source and view noise, the covariance of errors for distinct views of one source is $\operatorname{Var}(B_s)$, while different independent sources have zero conditional covariance. The same-source correlation is $\sigma_B^2/(\sigma_B^2+\sigma_\epsilon^2)$ under equal variances. Estimating it requires replication or assumptions. Raw output correlation includes the shared rule.

**Useful knowledge.** For a model state $\theta$ and a proposed contribution $v$, define

$$
U_\theta(v)=\mathbb E_*\,[\ell_*(\theta)-\ell_*(\theta+v)].
$$

A positive value means the change lowers target risk. A component common to many sources is a candidate for useful knowledge. Common bias can also be shared, and a rare contribution can be useful. For an already incorporated vector, compare $\theta-v$ to $\theta$ instead. That is an intervention on weights, not the result of retraining without the source. Estimate utility with other source groups excluded from fitting the proposal, using training folds or validation data and reserving the test set. One-step utility and long-run generalization are different endpoints. No second learning rule is needed for this diagnostic.

### Why the distinction is identifiable only with assumptions

Let a fair hidden bit be observed correctly with probability $3/4$. After one report of 1, the probability that the bit is 1 is $3/4$.

| Second report | Posterior after observing two ones | Expected information of the second report about the bit |
|---|---:|---:|
| Copy the first report | 0.75 | 0 bits |
| New measurement with independent error given the bit | 0.90 | 0.14316 bits |

For the second row, the posterior is $0.75^2/(0.75^2+0.25^2)$. The information gain **before** observing the second report is $h_2(5/8)-h_2(1/4)$, where $h_2$ is binary entropy. The realized data in both rows are identical. Any rule given only these rows and a fixed training seed receives the same inputs and produces the same gradient history. It cannot always classify the two origins correctly. This is a pointwise impossibility, not a claim that source dependence can never be inferred statistically.

If copying and fresh measurement have equal prior probability in this model, agreement raises the posterior probability of copying only to $1/(1+5/8)=8/13$. Different priors or error models change it. Matching gradients cannot justify setting that probability to one.

## 2. What to do inside EDL

### First fix the observation weights

For $m$ equally important sources, allocate mass $1/m$ to each. Let row weights $w_i>0$ sum to $1/m$ inside each source. Split a row's old mass among its exact copies, retaining the old mass of other views. If source frequencies are intentionally unequal, preserve their chosen total weights instead. A selective duplication with unchanged uniform row weights changes the objective itself, even for plain SGD.

Use a fixed relation $R$ and the full-batch SGD path of [the existing rule](21_novelty.md#what-the-implementation-computes), initially zero histories. Write $q=1-\eta\lambda$, $c=\eta/(1-\mu)$. Then

$$
e_{i,t}=\sum_j R_{ij}u_{j,t},\qquad
g_{i,t}=\nabla\ell_i(\theta_t-\alpha e_{i,t}),\qquad
u_{i,t+1}=q u_{i,t}-c w_i g_{i,t}.
$$

The model uses $m_{t+1}^{\rm opt}=\mu m_t^{\rm opt}+\sum_i w_i g_{i,t}$ and $\theta_{t+1}=q\theta_t-\eta m_{t+1}^{\rm opt}$. The vector $u$ is a decayed gradient history with immediate momentum credit. The weights already appear in the stored history, so do not divide it by the number of copies again.

* **Row EDL** uses $R=I$. An independent repeated measurement gets its own history.
* **Source pooling** uses $R=S=ZZ^\top$, where $Z$ is the one-hot row-to-source matrix. Store $V_s=\sum_{i:s_i=s}u_i$. Read $e_i=V_{s_i}$. A hard group is exactly ordinary weighted full-history EDL on its within-source averaged loss. If its rows are identical, simply deduplicating and preserving weights gives the same updates. That limits the novelty claim.
* **Uncertain origin** can use a frozen $R=S=\mathbb E[ZZ^\top\mid M]$. This is positive semidefinite because $a^\top S a=\mathbb E\|Z^\top a\|^2$. It averages the readout at fixed histories. In general it does not average the nonlinear training trajectories over possible partitions. Posterior source weights may also need inference. Co-membership probabilities alone do not resolve the weighting question. Preserve known copy ties exactly.

**Copy-splitting proposition.** Suppose a row is replaced by identical rows with total mass preserved and the same source. Initialize at zero or split its previous history additively. For every readout, the sum of the split contributions equals the original contribution. Each copy therefore sees the same network and gradient as the old row. Their weighted gradients sum to the old weighted gradient, preserving both shared optimizer state and the summed history. Induction proves equality for every update. This also applies to the centered readout below and to any fixed relation that duplicates the corresponding row and column. It assumes identical forward computation, matched randomness and the same batch schedule. A changed minibatch sequence, random augmentations, new statistics or nonlinear compression need separate checks.

### Then ask which part of an echo is common

Pooling does not separate common directions within the history. As a minimal additional hypothesis, choose comparable independent sources using the experimental design. Within a stratum of $m$ equal-mass sources, define

$$
\bar V=\frac1m\sum_s V_s,\quad e_i=V_{s_i}-\bar V,\quad
R=Z\left(I_m-\frac{\mathbf1\mathbf1^\top}{m}\right)Z^\top .
$$

Equivalently $e_i=(m-1)(V_{s_i}-\bar V_{-s_i})/m$ for $m>1$. The scale is that of ordinary EDL's mass-weighted histories. For multiple strata apply the centering block by block. With unequal masses $\pi_s$, compare histories per unit mass, for example $\pi_s(V_s/\pi_s-\sum_t V_t)$ within a single population with $\sum_t\pi_t=1$. The symmetric kernel results below assume equal masses for centering.

Under the model $V_s=b+d_s$ with a common component $b$ and independent zero-mean deviations, the leave-other-source mean estimates $b$ without using $V_s$ directly. At a fixed checkpoint, a common additive component cancels exactly even without independence. In actual training the histories interact through the model, so the statistical independence assumption is strong. Centering protects the sample mean in the **temporary discount** only. It cannot guarantee preservation of a learned feature over subsequent optimization.

**Why positive similarities alone cannot do this.** To cancel every constant history, a linear readout on source histories needs $R_{\rm src}\mathbf1=0$. A nonnegative matrix with that property must vanish. Requiring invariance to renaming exchangeable sources forces a common diagonal and a common off-diagonal. With zero row sums this leaves a scalar multiple of $I-\mathbf1\mathbf1^\top/m$ for $m>1$. Requiring that every zero-mean history be passed unchanged fixes the scalar at one. This is ordinary centering. Its negative off-diagonal entries cannot be probabilities. Thus the previous suggestion to use a single nonnegative similarity matrix for both jobs was insufficient.

With one source this rule gives no correction. With dissimilar peers it can discount genuine specialization. Even under ideal peer selection, removing a vector from the perturbation does not remove its effect on the loss residual. The numerical examples below show why.

## 3. What the math predicts and what the checks found

For scalar fixed features, half squared loss, no momentum or decay, and a fixed symmetric readout $R$, let $K=XX^\top$, $W=\operatorname{diag}(w_i)$ and $r$ be the discounted predictions minus targets. Substituting the updates gives

$$
r_{t+1}=r_t-\eta A W r_t,\qquad A=K-\alpha(R\odot K).
$$

The $i,j$ entry comes from a shared model step $-\eta K_{ij}w_j r_j$ and the discounted history term $+\alpha R_{ij}\eta K_{ij}w_j r_j$. This recovers the original diagonal correction for $R=I$. For uniform weights the mean-loss convention supplies $1/N$. Stability depends on the eigenvalues of $W^{1/2} A W^{1/2}$ for positive weights. A negative eigenvalue gives a growing residual mode for every positive step size. A zero eigenvalue can leave an undamped component. Decay in every mode requires all eigenvalues strictly between zero and $2/\eta$. These are fixed-feature results only.

**Collision between independent evidence and stability.** For two identical unit feature vectors from distinct sources, $K=\mathbf1\mathbf1^\top$. On the contrast $(1,-1)$, $K$ vanishes while $R=I$ and $R=I-\mathbf1\mathbf1^\top/2$ both act as identity. Therefore $A$ has eigenvalue $-\alpha$ there. More generally, any positive semidefinite $R$ nonzero on this contrast gives a negative quadratic form on it. Pooling the two as one source hides the instability but asserts a relationship that may be false. Identical labels with symmetric initialization need not excite the growing mode. Conflicting reports do.

### Deterministic checks

[Reproduction script](../experiments/check_redundancy.py) · [Machine-readable output](../results/redundancy/v1_linear_lr0.5_a0.5_m0_wd0_t2-64_copies1-2-4_split1-3_noise0.25.json). All trajectories start at zero with $\eta=\alpha=1/2$, full-batch mean half squared error and zero momentum and weight decay. Every step checks the parameter recurrence against the residual recurrence. These are illustrative constructions with known answers, not estimates of neural-network performance.

**One observation, $x=y=1$.** The original row formula gives $\theta_2=0.75+0.125/k$ for $k$ equal-weight copies. Source pooling gives 0.875 every time. The centered variant gives 0.75 because there is no independent peer. If four identical rows really are independent, source pooling correctly keeps four separate buffers and gives 0.78125. The origin matters even when the array of values is the same.

**Shared and opposing components.** Let $x_A=(1,1)$, $x_B=(1,-1)$, $y_A=y_B=1$. Both sources support the first coordinate and disagree on the second. At the first step $V_A=(0.25,0.25)$ and $V_B=(0.25,-0.25)$. Centering reads $(0,0.25)$ and $(0,-0.25)$, canceling the common direction exactly. Evaluate the ordinary model on a fresh probe $x_*=(1,0), y_*=1$. Independently, split source A into identical rows with masses $1/8,3/8$ and keep B at $1/2$.

| Rule | Unsplit first coordinate, step 2 | Unsplit first coordinate, step 64 | Unsplit probe loss, step 64 | Largest coordinate change under splitting, steps 1–64 |
|---|---:|---:|---:|---:|
| SGD | 0.7500 | 1.0000 | 0 | 0 |
| Row EDL | 0.8750 | 2.0000 | 0.5000 | 16.2547 |
| Source pooling | 0.8750 | 2.0000 | 0.5000 | below $10^{-12}$ |
| Centered source history | 0.8125 | 1.3333 | 0.0556 | below $10^{-12}$ |

The shared coordinate still overshoots. For the centered rule its scalar trajectory is $a_{t+1}=a_t+\eta[1-(1-\alpha/2)a_t]$. The opposing coordinates affect the residuals at the shifted points, and those residuals update the ordinary shared coordinate. Centering helps here relative to row EDL at the later endpoint, yet SGD is best. The large split error for row EDL uses **unequal** copy masses, which excite an unstable contrast. It is not the effect size expected from ordinary dataset-wide replication.

**Conflicting evidence.** For inputs both equal to one with labels $+1,-1$ and independent source IDs, the centered model stays at zero by symmetry. Its first echo grows to approximately 3,754.57 by step 64, in agreement with $[(1+\eta\alpha/2)^{64}-1]/\alpha$. Checking ordinary accuracy or weights alone would miss this failure.

## 4. Novelty assessment

**Low novelty for grouping or centering alone. Limited, unconfirmed novelty for their use in the persistent EDL feedback loop.** I found no exact match for this whole proposal in the reviewed sources. It would be misleading to claim that similarity, evidence discounting, per-group perturbations or removal of a common gradient are original. Two reductions matter.

1. Hard source pooling collapses to weighted EDL on grouped losses. With fixed $R=FF^\top$, the perturbations can be written as $p=FB$ with $B_{t+1}=qB_t+\alpha c F^\top Wg_t$ from zero. This is ascent in shared perturbation coordinates with decay, paired with the usual descent on the model. It extends the [previous descent–ascent derivation](21_novelty.md). Exact distinct source identity has rank equal to the number of sources, so a fixed small memory cannot represent arbitrarily many independent sources exactly.
2. For equally weighted source losses and smooth ordinary gradients $g_s$, replace the persistent shift temporarily by $\epsilon(g_s-\bar g)$. The mean shifted gradient is, to first order,
$$
\bar g+\frac{\epsilon}{m}\sum_s H_s(g_s-\bar g)
=\nabla_\theta\left[\bar\ell+\frac{\epsilon}{2m}\sum_s\|g_s-\bar g\|^2\right].
$$
The derivative of the mean cancels because the deviations sum to zero. This is a gradient-variance penalty. Only the instantaneous surrogate is expanded here. A persistent history need not track that direction.

| Closest work | What is already established and what differs |
|---|---|
| [Krause & Guestrin, value of information](https://arxiv.org/abs/1207.1394) and [Pochampally et al., Fusing Data with Correlations](https://arxiv.org/abs/1503.00306) | Information gain for selecting observations and explicit reasoning about copying or correlated sources predate EDL. The fair-bit example applies these ideas. |
| [Zhang et al., Counterfactual Memorization](https://arxiv.org/pdf/2112.12938), §5, and [Feldman & Zhang](https://arxiv.org/abs/2008.03703) | Duplicate examples complicate measurement of individual memorization. Memorizing rare evidence can also aid generalization. Neither observation by itself prescribes an EDL readout. |
| [Han et al., replication robustness](https://arxiv.org/abs/2006.14583) and [Cui et al., effective number of samples](https://arxiv.org/abs/1901.05555) | Replication-sensitive valuation and diminishing benefit of similar samples are prior concerns. Here the invariance concerns an entire optimizer trajectory at fixed observation mass. |
| [Davies & Ghahramani, random partition kernels](https://arxiv.org/pdf/1402.4293), §3 | Co-membership probability and its positive semidefinite kernel construction are established. The possible application is to EDL's memory. |
| [Baek et al., 1-SAM](https://arxiv.org/pdf/2405.03676), §2, [G²-SAM](https://www.mdpi.com/2227-7390/13/20/3343), Alg. 1, and [DGSAM](https://arxiv.org/pdf/2503.23430), §4 | Perturbations already vary by example, group or domain. These approaches use fresh local directions, group-gap guidance or a sequential domain path. |
| **[Li et al., Friendly SAM](https://arxiv.org/pdf/2403.12350), Alg. 1** | Especially close. Removes an estimate of the full gradient from a batch gradient before perturbation. Here centering acts across comparable source-specific histories of previously shifted gradients with fixed source weights. A baseline using only fresh centered gradients is essential. |
| **[Park et al., DP-SAT-Momentum](https://arxiv.org/pdf/2306.05651#page=18), Appendix G.1**, and [Xu et al., DP-PMLF](https://arxiv.org/pdf/2511.08841#page=4) | A normalized shared history of perturbed gradients and per-sample momentum before clipping are separate precedents. EDL retains unnormalized histories that feed back into source-specific evaluation points. |
| [Zhu et al., ICML 2023](https://proceedings.mlr.press/v202/zhu23e/zhu23e.pdf#page=7), §4.2 and Appendix C, and [Fish](https://arxiv.org/abs/2104.09937) | Gradient variance regularization and cross-domain agreement are existing ideas. The first-order reduction weakens originality claims for an instantaneous version. |
| [Decoupled Descent](https://arxiv.org/abs/2604.27883) and [interaction-aware group attribution](https://arxiv.org/abs/2605.15675) | Related preprints address bias from data reuse in a specific asymptotic model and pair interactions in valuation. Neither result transfers a guarantee to EDL. |

**Search scope.** Targeted English web and arXiv full-text searches on 30 December 2026 supplement the [earlier review](21_search_record.md). The comparison above uses primary papers and author abstracts. It is not exhaustive. The following searches are representative.

- `"memorization" duplicates "leave-one-out" memorization duplicate groups influence leave group out duplicates of examples counterfactual memorization Feldman`
- `label noise repeated observations correlated independent evidence repeated labeling data copying data fusion truth discovery source dependence copying Dong`
- `random partition kernels probability same partition Davies Ghahramani positive semidefinite Bayesian co clustering similarity`
- `"sharpness-aware" momentum "per-sample" perturbed gradients kernel per instance perturbations persistent previous sample-wise historical gradient ascent optimizer memory`
- `"gradient variance" "sharpness-aware minimization" per example gradient variance regularization gradient diversity SAM gradient sample variance minimizes gradient variance regularization`

## 5. Decision for the existing project

[The modular generator](../src/data.py) enumerates each ordered input once. Exact source pooling with one source per pair is identical to the original rule there. It cannot explain the existing gain. Assigning $(a,b)$ and $(b,a)$ the same source because addition is commutative would inject task knowledge. [Related pairs reach across some historical splits](16_operations.md). Use such relations only as explicitly labeled oracle controls. The existing [forecast study](20_forecast.md) is another reason to avoid assuming that gradient similarity is reliable provenance.

The most informative next check is to vary **origin independently of agreement**. Construct training observations with known copy IDs, independently repeated noisy observations and a shared spurious bias. Give exact copies the same total mass as the original. Include independent measurements with identical realized values. Measure utility on untouched sources where the shared rule remains and the nuisance changes. Compare deduplicated weighted EDL, fresh centered perturbations, persistent centering, shuffled source IDs and SGD. Report ordinary-model risk, echo norm and compute. If source histories add nothing beyond deduplication or a fresh centered perturbation, keep the invariance result and drop the stronger algorithmic claim.

**Recommendation.** Use known provenance for bookkeeping. Abstain from linking rows on similarity alone when provenance is missing. Treat centering as a falsifiable diagnostic, not a production replacement. The strongest finding so far is the difference between invariance to copies, protection of a common direction and actual predictive utility.
