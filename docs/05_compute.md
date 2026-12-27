# Can EDL train faster on the same compute budget?

27 December 2026 · Plan 8 · [code](../experiments/compute_check.py) · [measurements and inputs](../results/compute_v1_mnist_w512x2_b128_lr0.03_wd0.0005_m0.9_a0.1_s1-4_e200.json)

**Yes in principle for total arithmetic. The current image evidence fails the joint test.** On four paired MNIST splits, factored EDL reached sustained 89% validation accuracy in a median 30 epochs, the same as SGD. Its median time was 0.554 s versus 0.330 s. EDL was slower on all four seeds. On synthetic RGB batches, a mathematically equivalent simplification nearly eliminated the extra matrix arithmetic of factored SGD echoes, yet updates still took 2.23 times as long as SGD.

The interesting scientific question is whether the learning benefit survives a cheap representation of history. We can reduce the cost of *using* a rank-one echo algebraically. Recovering the learning effect of a full history is a separate problem.

## 1. Define the win before counting

Pick an architecture, training set, evaluation cadence and a quality target on separate validation data. Let E and S denote EDL and a conventional baseline. For each run that reaches the target, record the updates needed, $n$, average training FLOPs per update, $f$, and average update time, $t$. Include any different setup, data or evaluation costs as $F_0$ and $T_0$ accumulated to that target.

$$
F_E=F_{0,E}+n_E f_E \le F_{0,S}+n_S f_S,
\qquad
T_E=T_{0,E}+n_E t_E < T_{0,S}+n_S t_S.
$$

When the extra terms cancel or are amortized, define $r=n_E/n_S$, $c=f_E/f_S$, $w=t_E/t_S$. Both $rc\le1$ and $rw<1$ must hold. The required fractional reduction in updates is at least $1-1/c$ for arithmetic and strictly greater than $1-1/w$ for speed. With 30% fewer steps, each ratio can be at most 1.429 for parity, or 1.286 for a 10% time saving. If batch sizes change, count actual operations across batches. Report non-crossings as censored and keep peak memory and energy separate.

**Per-step parity is a stronger demand.** Adding an echo correction to the same dense computations adds positive work in the implementations below. A wall-time overhead can be hidden by scheduling. Identical per-step FLOPs would require saving work elsewhere or exploiting additional structure. No universal lower bound on every possible EDL implementation follows from this accounting.

## 2. What is actually being accumulated?

For SGD with momentum $\mu$, learning rate $\eta$, weight decay $\lambda$, batch size $B$ and $\rho=1-\eta\lambda$, the repository uses

$$
g_{i,t}=\nabla\ell_i(\theta_t-\alpha u_{i,t}),\quad
u_{i,t+1}=\rho u_{i,t}-\frac{\eta}{B(1-\mu)}g_{i,t}.
$$

Absent examples receive decay only. The common model uses a momentum buffer on the mean gradient and decoupled decay. “Full” below means storing this recurrence without factorization. It credits the momentum tail immediately. It differs from tracking each realized momentum update or retraining without the example.

**Where faster learning could come from.** Consider a linear model with loss $\ell_i=\frac12\lVert z_i-y_i\rVert^2$, no momentum or decay, zero initial echoes and full-batch updates. Stack the prediction Jacobians with respect to parameters as the rows of $J$. Let $K=JJ^T$, $D$ be its diagonal matrix for scalar outputs, $h=\eta/B$, and $e_0=y-z_0$. The first update is identical. At the second evaluation, the discounted training residual is $(I-h(K-\alpha D))e_0$, versus $(I-hK)e_0$ in ordinary training. Therefore, with validation cross-kernel $K_*=J_*J^T$, the change in **ordinary validation predictions** after two updates relative to SGD is exactly

$$
\Delta=\alpha h^2 K_*D e_0.
$$

If $e_*$ is the remaining SGD validation residual, the EDL squared error is smaller exactly when $2 e_*^T\Delta>\|\Delta\|^2$. This is the transfer condition. Repeating a useful signal can move predictions toward the target. A residual unrelated to validation can waste work or make the error larger. With no repeated examples, zero initial echoes and no cross-example sharing of echo state, the two trajectories coincide and there is no learning advantage to pay for bookkeeping.

### A constructive example and its limit

Take two orthogonal unit input vectors, a zero-initialized bias-free linear map, squared loss summed over output coordinates and averaged over the two examples, $h=0.5$, $\alpha=0.1$. Choose nonzero labels with nonzero sum. Use their normalized input sum as an unseen validation input, with the corresponding linear combination of the labels. Each sample only affects its own training prediction, so the relative validation errors after $t$ updates are

$$
E_S(t)=0.5^t,\qquad E_E(t)=\left|1-\frac{1-0.55^t}{0.9}\right|.
$$

The formula follows by summing the geometric series of discounted residuals. The EDL prediction coefficient increments by $0.5(0.55)^t$ at step $t+1$. At update three, errors are 12.5% and 7.375%. EDL stays below 12% from update three onward (limiting error 11.11%), SGD from update four. The one-layer factorization in §3 is exact here. For a 128 by 128 map the reduced correction costs at most $2d+7m=1,152$ modeled operations on top of $4dm=65,536$ per example. Three such updates use less arithmetic than four ordinary updates. Any implementation with update-time ratio below 4/3 and equal other costs would finish sooner.

This establishes possibility under a fixed training recipe. A retuned SGD step with $h=1$ solves this toy in one update. SGD also converges to zero error with the original step size while EDL overshoots. Choosing a convenient target alone cannot establish superiority over tuned methods. The CPU diagnostic prints these four errors.

## 3. Derive the layer costs

For one example, let a layer have input $a\in\mathbb R^d$, output width $m$, weights $W$, bias $b$ and preactivation gradient $\delta$. Write $q=1$ when gradients must propagate to the previous layer, $q=0$ for fixed input pixels. Count a multiply-add as two operations. Use the usual dense product convention $2dm$ per matrix-vector product, amortizing batch reductions.

| Work | Arithmetic per example per layer |
|---|---:|
| Forward $Wa$ | $2dm$ |
| Accumulate weight gradient $\delta a^T$ | $2dm$ |
| Input gradient $W^T\delta$ | $2qdm$ |
| **Shared baseline** | **$2dm(2+q)$** |
| Full echo, additional forward and backward products | $2dm(1+q)$ |
| Full echo, decay and accumulate scaled outer product | $3dm$ |
| Factored echo, current dense all-ones products only | $2dm(1+q)$ |
| Factored echo, reduced correction and state arithmetic | $2d+7m+q(2d+2m)$ |

These are transparent operation estimates, not hardware counters. The full row assumes a pre-scaled output vector, one decay multiplication, one product and one addition per weight. It models separate corrections as in [loo_toy](../src/loo_toy.py#L71), with touched state or lazy decay. Charging full-table decay at every minibatch adds work for absent rows, as in [echo_layers](../src/echo_layers.py#L218). The baseline and dense estimates omit lower-order terms. The reduced estimate explicitly retains vector operations because they are its entire extra cost. Common biases, activation, loss, optimizer arithmetic, indexing, scalar powers, data loading, evaluation and initialization are outside this affine model. A direct comparison of complete workloads must also count these, including any differential smoothing or auxiliary losses.

### Full history vs factored history

The full echo for a weight matrix sums terms $\delta_t a_t^T$ with their time-dependent coefficients. Each has rank one but their sum can have rank up to $\min(d,m,\text{visits})$. [LoopTrainer](../src/loop_mlp.py#L119) stores a decayed signed sum $c$ of output gradients and just the latest activation $\bar a$. The approximation is $U\approx c\bar a^T$ with bias echo $c$. It is exact for a fixed input layer. Changed crops, augmentations or learned hidden features invalidate that general guarantee. If $b_t$ denotes each signed and scaled past gradient vector, the omitted matrix is $\sum_t b_t(a_t-\bar a)^T$ and its Frobenius norm is bounded by $\sum_t\|b_t\|\|a_t-\bar a\|$. Measure activation drift before assuming a low-rank echo preserves the benefit.

### The avoidable multiplication

[The SGD preconditioner](../src/loop_mlp.py#L62) creates all-ones matrices. [The forward pass](../src/loop_mlp.py#L89) multiplies by them. Every output coordinate repeats the same sum. With the decayed echo $c$ and detached historical activation $\bar a$, compute instead

$$
s=1+\bar a^Ta,\quad z=Wa+b-\alpha c s,\quad
\nabla_a\ell=W^T\delta-\bar a((\alpha c)^T\delta).
$$

The gradient with respect to $W$ is still $\delta a^T$ at the corrected activations. The dot plus bias costs $2d$. Decay, scale, multiply and subtract cost $4m$. Updating $c$ costs $3m$ using the mean-loss gradient. For earlier trainable layers add one dot and a scaled vector subtraction. This changes the factored correction from $O(dm)$ to $O(d+m)$ for SGD. A generic elementwise Adam preconditioner cannot be simplified by this identity.

[The diagnostic](../experiments/compute_check.py) checks the two forms against the repository trainer across 15 updates, including repeat visits, gaps and short batches. Maximum absolute discrepancy across loss, weights, gradients, activations, echo coefficients, timestamps and momentum was below $1.2\times10^{-7}$ on CPU and CUDA. This checks the factored recurrence on a small example. It does not equate it with a full echo.

## 4. What would have to change on images?

Assume two hidden layers of 512, ten outputs, FP32 and fixed inputs. The RGB calculation uses 3,072 inputs. These estimates are independent of accuracy.

| Architecture | SGD operations per example | Full echo ratio | Dense factored ratio | Reduced factored ratio |
|---|---:|---:|---:|---:|
| MNIST | 3,209,216 | 2.208× | 1.583× | 1.00435× |
| RGB | 7,895,040 | 2.233× | 1.534× | 1.00235× |

On RGB inputs the reduced arithmetic increment is 18,522 operations per example. Full echoes need about 55.2% fewer updates for arithmetic parity, current dense factored echoes about 34.8%, and reduced factored echoes about 0.234% under this model. The last figure is too small to treat as a precise end-to-end threshold.

FP32 storage for $N$ examples is $4N\sum_l (d_l+1)m_l$ bytes for full echoes and $4N\sum_l(m_l+q_l d_l)$ for factored echoes with input reuse. These are state sizes, excluding input data, metadata, the network and training buffers.

| Examples | Full state | Factored state |
|---|---:|---:|
| 1,000 MNIST | 2.68 GB | 8.23 MB |
| 5,000 RGB | 36.82 GB | 41.16 MB |
| 50,000 RGB | 368.23 GB | 411.60 MB |

Even in reduced form, reading and writing 2,058 floats for 128 samples entails about 2.11 MB of logical state traffic per update, before intermediates. This is not a DRAM counter. Small reductions, gather/scatter, autograd and kernel launches can dominate elapsed time. The timings below do not isolate those causes. Convolutions aggregate many spatial outer products per image, so the single-vector derivation cannot simply be applied to a ResNet.

## 5. Timed checks on this GPU

Measured on an RTX 5060 Laptop GPU, PyTorch 2.14.0+cu130, FP32 highest matmul precision. Times include host overhead and synchronization at measurement boundaries. Treat the figures as local diagnostics. The GPU was not locked to fixed clocks and no energy or hardware FLOP counters were collected.

### Synthetic RGB, cost only

5,000 generated vectors and labels, batch 128, identical model initialization, batches and momentum update. Each method processes 39 full batches per block. Discard the first block, rotate method order and take the median of six block means. The dense comparator uses the same diagnostic as reduced, changing the dot product to an all-ones matrix multiplication. It isolates the algebra and excludes the original trainer's extra bookkeeping and per-step loss synchronization.

| Method | Median time per step | Ratio to SGD | Reduction in updates needed for a time win |
|---|---:|---:|---:|
| SGD | 1.308 ms | 1.00× | — |
| Dense factored EDL | 3.255 ms | 2.49× | >59.8% |
| Reduced factored EDL | 2.923 ms | 2.23× | >55.2% |

The reduction saved about 10% of the dense comparator's elapsed step time. At 30% fewer updates, the reduced method would use roughly 70.2% of SGD's modeled affine arithmetic but take 156% of its training time if these rates held. To finish 10% sooner with that step reduction, the budget would be about 1.68 ms per update. These are projections. No CIFAR-10 examples were trained or evaluated.

### MNIST, time to validation quality

The older E2 seed-0 clean test traces first reached 90% at epochs 40 (factored α=0.1) and 200 (SGD), but both first reached 88% at epoch 20. Those checkpoint crossings are sensitive to tiny fluctuations and E2's standard mode maintains unused echo state. This motivated a fresh paired diagnostic with ordinary baselines.

Use the [Plan 8 protocol](../plan.md). For each seed, shuffle the MNIST training pool, reserve 10,000 for validation, then draw 100 per class from the remaining 50,000 and center using the selected training mean. No test accuracy enters the experiment. Clone the same initial network and repeat identical minibatch sequences within a seed. Use learning rate 0.03, decoupled weight decay 0.0005, momentum 0.9, batch 128 including a shorter last batch, and 200 epochs. EDL uses α=0.1 and no smoothing. The two baselines have no echo state. Rotate method order and warm up on separate models. Time from cloning and state allocation through validation, with data already on device. Log every five epochs. Completion is the third consecutive checkpoint at or above target. Report the completion time, without backdating it to the first crossing.

| Target | SGD | SGD + smoothing 0.1 | Reduced factored EDL |
|---|---:|---:|---:|
| 85%, median seconds | 0.188 | 0.308 | 0.372 |
| 88%, median seconds | 0.260 | 0.376 | 0.472 |
| **89%, median seconds** | **0.330** | **0.409** | **0.554** |
| 89%, epochs by seed 1–4 | 40, 30, 30, 30 | 30, 30, 25, 30 | 30, 30, 30, 30 |
| 90%, successes by epoch 200 | 0/4 | 4/4 | 1/4 |
| Mean validation accuracy at 200 | 89.66% | 91.46% | 89.57% |

All methods succeeded on all four seeds through 89%. At 89%, EDL used fewer epochs than SGD once and tied three times. It never used fewer than smoothing. Neither comparison produced a paired time win. At 90%, a median time across all seeds is unavailable for two methods. Conditioning only on successes would obscure that. The study has four training splits, a single timing run per method per split and fixed settings. It tests this formulation and recipe, without establishing an optimum or ruling out other tasks.

## 6. Cross-check against modular arithmetic

The embedding is trainable, so both dense layers require input gradients. The separate full-echo contractions and updates cost approximately $(6+7)/6=2.167$ times baseline affine arithmetic. Recompute from [archived criteria](../results/conf/criteria.txt) and underlying JSON with one added to each logged step because the scripts evaluate after updating. At the first logged crossing, the modeled total EDL/label-smoothing ratios are

| Training fraction | Target | Ratios in seed order |
|---|---:|---|
| 30% | 99% | 1.24, 1.24, 1.73, 1.45 |
| 20% | 99% | 0.48, 0.72, 0.62, 0.87 |
| 15% | 90% | censored, censored, censored, 0.38 |

The 20% runs suggest enough step savings to cover the estimated arithmetic. Their logs have unequal evaluation intervals and shared-device timing. They cannot establish a wall-time win. These runs use full echoes on a different task. Multiplying their step savings by the reduced image trainer's cost would mix two different algorithms and workloads.

## 7. Decision and next test

The image comparison failed the speed criterion. Two separate constraints matter.

1. **Learning.** On the same inputs and initial weights, compare full and factored histories with common SGD and smoothing baselines. Record the error in each layer's forward correction and backward correction. For fixed unaugmented images, the first layer can use the exact factorization in both arms. This saves memory while isolating hidden-state approximation. Do this before extrapolating from modular arithmetic.
2. **Execution.** Profile the reduced step by operation, including gather/scatter, dot reductions and optimizer launches. Benchmark an equally optimized baseline. A 30% update reduction would still require the RGB prototype to fall below 1.87 ms per step for parity on the measured setup, absent differential fixed costs. If the method ties SGD on update count, merely eliminating overhead buys a tie.

For a stronger claim, freeze an independent validation target and final-quality tolerance, tune competing recipes with equal budgets, repeat timings across paired seeds, include failed runs, and measure complete operation counts, time and peak memory. Check final quality on untouched data. A simultaneous win must occur in the same workload against the same comparator.
