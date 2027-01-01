# Echo-discounted learning for modular addition

## Abstract

We study whether a training example's gradient history helps a network generalize beyond memorized additions. Echo-discounted learning (EDL) evaluates each gradient at weights shifted by a decayed sum of that example's previous gradients. We compare twelve training rules on addition modulo 97, assigning both operand orders to the same partition. Full EDL reached three consecutive 99% validation checks on five of eight seeds. Three also retained 99% on validation and test 200 updates later. No comparator qualified. At 1,000 updates, median validation accuracy was 59.9% for full EDL and at most 1.9% for each comparison method. Full EDL required 24.69 seconds per 1,000 updates versus 1.08 for SGD. Neither the prespecified reliability criterion nor the compressed method's efficiency criterion passed. The results establish a gap in validation performance under this protocol while leaving the benefit at equal computing cost unresolved.

## 1   Introduction

A network can fit every training sum long before it predicts unseen sums. Power et al. [1] called this delayed generalization grokking. Does the history of each training example help close the gap?

Before computing an example's gradient, we move the weights against the descent contributions attributed to that example. Our motivation is that fitting an example through its own updates may weaken its future learning signal. A competing explanation is that a fresh perturbation would change the gradient in an equally useful direction. We compare both accounts and measure the cost of compressing the history.

A random split can expose (a, b) in training and (b, a) in testing. Our network concatenates two embeddings and has no guarantee of commutativity. We keep both orders together and report earlier random-split results separately.

## 2   Related work

Sharpness-aware minimization (SAM) evaluates a gradient at displaced weights [2]. In 1-SAM, even the displacement can be specific to an individual example [3]. Harwani [4] reports earlier modular generalization using SAM with weight decay in transformers. Our comparison asks whether keeping the direction and magnitude of past sample gradients adds value in a shared-embedding multilayer perceptron.

Prior work also uses gradient history. DP-SAT-Momentum uses earlier perturbed gradients to construct a shared ascent direction in a private training procedure [5]. Grokfast amplifies a slowly varying component of the aggregate gradient [6]. SAGA stores sample derivatives for variance reduction [7]. EDL uses a separate, unnormalized history to choose each example's next evaluation point. We study this combination without claiming priority for any of its ingredients.

---

## 3   Method

### 3.1   A persistent displacement for each example

Let N be the training set size, θ the shared parameters, and Lᵢ the loss on example i. Each example carries a displacement pᵢ in parameter space. Initialize all displacements and the shared momentum m to zero. With learning rate η, momentum μ, decoupled decay λ and discount α, define q = 1 − ηλ and h = αη / [N(1 − μ)]. One full-batch update is

> gᵢ = ∇Lᵢ(θ + pᵢ)                                        (1)
> m′ = μm + Σᵢ gᵢ / N                                    (2)
> θ′ = qθ − ηm′,                     pᵢ′ = qpᵢ + hgᵢ        (3)

All gradients use the old state. The plus sign in the last term arises because the stored contribution to descent points against the gradient. With μ = 0.9, the history credits ten times the immediate gradient contribution at insertion. This multiplier anticipates a momentum tail. It cannot recover the parameters that training would have produced had the example been absent. Inference uses θ alone.

### 3.2   Descent and ascent

For h > 0 consider the function

> F(θ, p) = (1/N) Σᵢ [Lᵢ(θ + pᵢ) − (1 − q) ‖pᵢ‖² / (2h)].     (4)

Differentiation gives ∇θ F = Σᵢ gᵢ / N and Nh ∇pᵢ F = hgᵢ − (1 − q)pᵢ. Thus (1)–(3) take a momentum descent step with decoupled decay in θ and a simultaneous ascent step of size Nh in each pᵢ. The ascent can be nonconcave. This identity implies neither convergence nor exact maximization.

A restricted case illustrates the risk. For fixed scalar linear features xᵢ, squared loss, no momentum or decay, and residuals rᵢ = xᵢᵀ(θ + pᵢ) − yᵢ, substitution gives r′ = [I − (η/N)(K − αD)]r, where K is the feature Gram matrix and D its diagonal matrix. With positive diagonal entries, congruence shows that K − αD is positive definite exactly when α is below the smallest eigenvalue of the diagonally normalized Gram matrix. A negative eigenvalue gives an expanding residual direction. The neural-network experiments use moving features and cross-entropy, outside this argument.

### 3.3   A one-block approximation

For an affine layer, the per-example gradient is an outer product of the incoming derivative and the layer input. Full EDL accumulates those matrices. One-block EDL (B1) replaces the weighted sum of outer products by the weighted sum of derivatives times the transpose of the weighted mean input. Weights decay by q per update. The omitted term is proportional to their weighted cross-covariance. Biases and the two embedding contributions per pair retain their exact recurrences along the approximate trajectory. If the operands coincide, both contributions affect the same embedding row.

---

## 4   Paired evaluation

### 4.1   Data and model

We enumerate all 9,409 ordered additions modulo 97. We shuffle the 97 diagonals separately from the 4,656 unordered off-diagonal pairs. Training, validation and testing receive 19, 38 and 40 diagonals and 931, 1,863 and 1,862 complete pairs, respectively. This gives 1,881 training examples and 3,764 examples in each held-out split. Within a seed all methods start from identical tensors and partitions.

Each operand indexes a shared 128-dimensional embedding initialized with independent standard normal entries. A fully connected layer maps the concatenation to 512 ReLU units. A linear readout supplies 97 logits. We minimize full-batch cross-entropy with momentum 0.9. The default learning rate is 1 with decay 0.02. Smoothed updates use rate 2 and decay 0.01. Both settings multiply parameters by 0.98 before subtracting the scaled momentum.

### 4.2   Comparisons

| Method | Displacement or gradient modification | Development grid |
|---|---|---|
| SGD | No displacement | Fixed |
| Full EDL | Accumulate shifted sample gradients as in (3) | α = .125, .25, .375 |
| SAM | Current mean gradient, normalized | ρ = .05, .5, 2 |
| 1-SAM | Current sample gradient, normalized | Same ρ |
| Shared | Decayed sum of past shifted mean gradients, normalized | Same ρ |
| Fresh | Current sample gradient times c | c = .0025, .01, .04 |
| Previous | Last shifted sample gradient times c | Same c |
| EMA | Add a multiple of the mean gradient EMA | Gain .5, 1, 2 |
| Smoothed SGD | Smooth labels toward the uniform distribution | .1, .2, .3 |

*Table 1. Continuous methods. Normalization acts on the whole parameter vector, including embeddings and biases. The mean history decays by 0.98. EMA starts at zero and adds 0.02 times each new gradient. Shared and EMA are controlled adaptations, without privacy operations or adaptive preconditioning.*

Three fixed schedules start with 200 ordinary updates and switch to smoothing 0.3 after update 400. During updates 201–400, the control continues SGD, B1 uses compressed EDL and the exact window uses full EDL. Both histories start empty at 201, use α = .25 and end at 400. Momentum carries across transitions.

### 4.3   Selection and outcomes

On development seeds 27001 and 27002 we select each grid independently. We maximize retained validation successes, minimize total qualifying updates with 4,050 per miss, then maximize final validation accuracy, assigning zero to numerical failures. Remaining ties follow grid order. We lock all choices before evaluating seeds 27101–27108. This is a locally recorded protocol, without an external preregistration timestamp.

We check unshifted accuracy every 50 updates. The third consecutive validation check at or above 99% must occur by update 4,000. After 200 further updates, validation and test must both reach 99%. Development uses validation alone. A miss gives no information about later convergence.

---

## 5   Grouped-pair results

Full EDL was the only method to reach the validation target. Five of eight runs qualified, and all five still had at least 99% validation accuracy after another 200 updates. Two fell short on test by six and nine correct predictions, respectively, relative to the required 3,727 out of 3,764. The three other runs never qualified. All 96 confirmation runs stayed finite.

![Validation accuracy by seed and checkpoint](grouped.png)

*Figure 1. Validation accuracy (%) on seeds 27101–27108, labeled by their last two digits. A uses a common checkpoint. B shows accuracy 200 updates after qualification or at update 4,000 for a miss. Orange outlines mark the three runs that passed both delayed checks. Rounded validation values alone do not determine success.*

### 5.1   Prespecified comparisons

Full EDL earns a material win when it succeeds and the comparator misses, or when both succeed and the comparator requires at least 1.10 times its updates. The criterion required seven wins out of eight against each of SAM, 1-SAM, Fresh, Previous and Shared. Full EDL earned three against each. These were the same three seeds throughout. Treating the five comparisons as independent would overstate the evidence.

The second criterion required B1 to use both less time and less modeled work than the switch-only control on at least seven seeds where both succeeded. Neither schedule qualified on any seed. The exact window also missed on all eight. Compression alone therefore cannot account for the failure of this short intervention.

### 5.2   Uncertainty

The eight splits and initializations are the replication units. Descriptive 95% Wilson intervals for retained success span 13.7–69.4% for full EDL and 0–32.4% for each other method. These marginal intervals do not test paired differences. Without a single pair of successful methods on the same seed, the planned conditional bootstrap for time and work ratios is undefined. No test accuracy is available for runs that missed the validation target.

---

## 6   Validation performance and computational cost

At a common budget of 1,000 updates, full EDL had higher validation accuracy on every seed than every other tested method. Its lowest value was 45.16%. The highest value across all other runs was 6.00%. This comparison describes performance per update. Full EDL consumed substantially more time, memory and matrix arithmetic. We added this checkpoint summary and the Wilson intervals during confirmation, after development exposed frequent misses. Neither changed the decision criteria.

| Method | Fit | Val. 1k | Val. end | Sec. 1k | TOp 1k | MiB |
|---|---|---|---|---|---|---|
| SGD | 50 | 0.00 | 0.27 | 1.08 | 2.081 | 89.9 |
| Smoothed SGD | 50 | 0.03 | 64.65 | 1.09 | 2.081 | 89.9 |
| EMA | 50 | 0.00 | 0.08 | 1.25 | 2.081 | 90.7 |
| SAM | 100 | 0.00 | 4.20 | 2.20 | 4.120 | 90.7 |
| 1-SAM | 50 | 0.00 | 1.91 | 2.08 | 3.451 | 97.7 |
| Fresh | 50 | 0.00 | 1.53 | 1.63 | 3.451 | 97.7 |
| Previous | 1,825 | 0.19 | 50.35 | 1.44 | 2.091 | 108.1 |
| Shared | 100 | 0.00 | 2.09 | 1.64 | 2.081 | 90.7 |
| Full EDL | 50 | 59.92 | 99.03 | 24.69 | 4.460 | 1,393.7 |
| Switch only | 50 | 0.00 | 23.62 | 1.08 | 2.081 | 89.9 |
| Exact window | 50 | 1.86 | 80.33 | 5.77 | 2.557 | 1,393.8 |
| B1 window | 50 | 1.61 | 76.70 | 1.18 | 2.083 | 111.5 |

*Table 2. Medians across all eight seeds. Fit is the first observed update at 99% training accuracy. Val. gives validation percentages after 1,000 updates and at each run's endpoint. Time and trillions of modeled operations (TOp) are cumulative through update 1,000. MiB denotes peak allocated GPU memory across the full run.*

### 6.1   Time to quality

Among the three retained full EDL runs, the median target took 2,500 updates, 61.68 seconds and 11.15 trillion modeled operations. The median interval from observed training fit to the target was 2,400 updates. Excluding five unsuccessful seeds makes these conditional numbers optimistic for planning a new run. No equal-quality speedup can be estimated.

### 6.2   Measurement limits

We used PyTorch 2.14.0 with CUDA 13.0 and deterministic operations on an RTX 5060 Laptop GPU. Synchronized time includes method-specific history allocation and scheduled checks. Model placement, common momentum and target preparation, warm-up and the final test pass are excluded. We rotated method order, with one run per method per seed. GPU thermal throttling was observed during development. Power and other system activity were uncontrolled.

The arithmetic model counts affine matrix products, history matrix updates, factor products and scheduled evaluation products, with two operations per multiply-add. It excludes most vector operations, embedding scatter, nonlinear functions and memory traffic. Full EDL stores a dense history for each example at each affine layer. Its cost in seconds is much larger than matrix counts alone suggest.

---

## 7   Evidence from earlier experiments

### 7.1   Ordered-pair splits

An earlier timing study used the same addition task and model but assigned ordered pairs independently of their reversals. Eight seeds each contributed five rounds, with method order rotated. Each seed's fastest eligible conventional schedule supplied the timing and arithmetic reference. The compressed window saved a median 34.7% of elapsed time and 42.7% of modeled work across seeds. It reached the delayed quality threshold in all 40 runs. A timing loss in one round illustrates the variation within seeds. These results use a different split and a broader arithmetic model than the grouped study.

On three further operations, we compared full EDL at α = .25 against plain and smoothed SGD. Each cell below uses four seeds. The same seeds recur across operations and the smaller training set is nested in the larger one. The 24 comparisons therefore measure consistency within a task family.

| Operation | Train | Full EDL | Smoothed SGD | Plain SGD |
|---|---|---|---|---|
| Multiplication | 20% | 700 | 2,000 | 2,500 (2/4) |
| Subtraction | 20% | 700 | 2,425 | No hits |
| Sum of squares | 20% | 725 | 1,250 | No hits |
| Multiplication | 30% | 500 | 775 | 900 |
| Subtraction | 30% | 475 | 500 | 750 |
| Sum of squares | 30% | 400 | 500 | 600 |

*Table 3. Median updates to the third qualifying validation check among hits by 6,000. Unless marked otherwise, all four runs hit. Full EDL retained 99% on validation and test 200 updates later in every case. This experiment measured updates only.*

### 7.2   What the direction controls establish

A separate experiment decomposed the difference between the B1 and ordinary gradients into components parallel and orthogonal to the ordinary gradient. Adding only the orthogonal component to the ordinary gradient beat conventional training, a random orthogonal correction of the same length and a matched rescaling in all 16 paired addition runs. The median target was 1,225 updates, compared with 2,600 for random directions among their 14 hits. Computing the decomposition required two gradients. This experiment identifies useful directional information but cannot identify how much of it requires a long history.

### 7.3   Limits of transfer

On MNIST with 1,000 or 10,000 training images, both B1 windows met the specified quality targets in all 96 B1 trials. Neither window achieved a joint time and arithmetic win over the fastest passing control in any round. On a one-layer modular transformer, α = .25 caused numerical failure on four of four seeds. At α = .0025, EDL and its matched frozen-preconditioner control retained 99% on the same three of four seeds. The median update saving was zero and EDL took longer in all four comparisons.

---

## 8   Discussion

The strongest evidence for EDL concerns a particular model, split and stopping rule. Even a run that clears the validation threshold at three successive checks may fall just below it on a new sample of pairs. This matters for interpreting a learning curve. A high average accuracy and reliable attainment of a prespecified target answer different questions.

Our comparisons leave several explanations open. We tuned the size of each perturbation over a limited grid. A history alters both the direction and the length of the displacement, whereas 1-SAM fixes its length. The previous-gradient control discards all but one step and the shared control also changes normalization. A direct comparison of trajectories with exactly matched sample displacement lengths could isolate direction more sharply. These results cannot establish that long memory is necessary.

The grouped partition removes access to reversed operands across splits. It also changes which sums and symbols occur together in training. The earlier and current studies used different seeds, competitor sets and timing procedures. A causal estimate of the effect of grouping would require varying the split policy in a paired design. The present comparison demonstrates the limits of extrapolating across protocols.

## 9   Conclusion

Full EDL produced a large validation advantage per update on grouped modular addition. Its practical cost was substantial, and five of eight runs failed the retained accuracy requirement. The compressed method reduced memory use but did not reach the same target. This evidence supports studying how persistent sample gradients affect learning. It does not support recommending EDL as a generally faster optimizer.

## References

[1] A. Power, Y. Burda, H. Edwards, I. Babuschkin and V. Misra (2022). Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets. [arXiv:2201.02177](https://arxiv.org/abs/2201.02177).

[2] P. Foret, A. Kleiner, H. Mobahi and B. Neyshabur (2020). Sharpness-Aware Minimization for Efficiently Improving Generalization. [arXiv:2010.01412](https://arxiv.org/abs/2010.01412).

[3] C. Baek, Z. Kolter and A. Raghunathan (2024). Why is SAM Robust to Label Noise? [arXiv:2405.03676](https://arxiv.org/abs/2405.03676).

[4] M. Harwani (2026). Do Flatter Minima Drive Better Generalization? An Algorithmic Separation in Grokking. [arXiv:2610.11206](https://arxiv.org/abs/2610.11206).

[5] J. Park, H. Kim, Y. Choi and J. Lee (2023). Differentially Private Sharpness-Aware Training. [arXiv:2306.05651](https://arxiv.org/abs/2306.05651).

[6] J. Lee, B. G. Kang, K. Kim and K. M. Lee (2024). Grokfast: Accelerated Grokking by Amplifying Slow Gradients. [arXiv:2405.20233](https://arxiv.org/abs/2405.20233).

[7] A. Defazio, F. Bach and S. Lacoste-Julien (2014). SAGA: A Fast Incremental Gradient Method With Support for Non-Strongly Convex Composite Objectives. [arXiv:1407.0202](https://arxiv.org/abs/1407.0202).

---

## Appendix A   Reproduction and audit

### A.1   Development choices

Only one of 56 development runs satisfied the sustained and delayed validation criteria. Full EDL at α = .25 qualified on both development seeds, at 1,850 and 1,750 updates. The latter finished at 98.96%. For each other tunable method, every setting missed the target, so mean terminal validation accuracy resolved the choice. The table reports percentages from the selected runs. The test split played no role.

| Method | Selected value | Seed 27001 | Seed 27002 |
|---|---|---|---|
| Full EDL | .25 | 99.44 | 98.96 |
| SAM | 2 | 0.69 | 5.31 |
| 1-SAM | .05 | 17.38 | 4.54 |
| Shared | 2 | 0.50 | 5.79 |
| Previous | .04 | 11.66 | 73.70 |
| Fresh | .01 | 22.34 | 12.91 |
| EMA | 2 | 0.32 | 0.16 |
| Smoothed SGD | .2 | 91.18 | 76.12 |

*Table A1. Terminal validation accuracy at each selected setting. Several choices lie at a grid boundary. The comparison is limited to these search budgets.*

### A.2   Implementation checks

For each of the seven custom update rules we constructed a dense reference on a small network. We flattened all weights into a single vector, differentiated cross-entropy independently at each displaced vector and used the resulting sample gradients to update the reference state. The inputs included repeated operands. Over five steps the maximum absolute parameter discrepancy in double precision was below 5 × 10⁻¹⁴. A separate CPU check compared the new full implementation with the original training code and verified agreement with B1 through the first single-observation correction.

### A.3   Reproducing the evidence

The accompanying repository generates all modular data locally. The file experiments/final_compare.py contains the development grids and CUDA training loop. Its output in results/final includes the protocol, software versions, checksum, fixed choices and every scheduled check. The analysis in experiments/analyze_final.py reconstructs streaks from counts, rejects incomplete paired grids and verifies selection. The CSV lists all individual runs. The detailed replay commands are in section 26 of the code and results guide.

The earlier timing, transfer, direction and boundary studies in Section 7 correspond to repository reports 09, 16, 14, 10 and 17. Their metrics use their own protocols. We do not pool these runs with the grouped comparison. The original historical study recorded its protocol and outcomes in the same initial commit, so the repository alone cannot verify their chronological order.
