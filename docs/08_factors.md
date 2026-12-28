# Experiment 3 · Bounded factored echoes

28 December 2026 · [Plan 11](../plan.md) · [Trainer](../experiments/factor_grok.py) · [Audit](../experiments/analyze_factors.py) · [Evidence and replay](04_code_and_results_guide.md#11-plan-11-bounded-factored-echoes)

## Primary result

**One block spanning updates 201–400 (B1) passed the timing, learning, arithmetic and end-to-end tests on all eight seeds.** Its active updates averaged 1.35 ms by median across seeds. Even the slowest window averaged 2.80 ms. The 6.63 ms target applies to window means, not the latency of every individual update.

![Active time, total training time and arithmetic for each confirmation seed](../results/factors/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_dev1_B1_F16_s21-28.png)

| Method | Passed | Updates | Seconds to target | Modeled TFLOPs | Window ms/update | Echo MiB | Seconds through retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| **One block (B1)** | **8/8** | **1,375** | **1.894** | **2.867** | **1.352** | **16.09** | **2.166** |
| Recent 16 (F16) | 8/8 | 2,350 | 3.588 | 4.926 | 1.974 | 164.30 | 3.875 |
| Full EDL (EHO) | 8/8 | 1,525 | 6.614 | 3.652 | 25.022 | 1,303.07 | 6.877 |
| LS0 | 8/8 | 2,350 | 3.200 | 4.889 | 1.365 | 0 | 3.468 |
| LS200 | 8/8 | 2,425 | 3.681 | 5.045 | 1.451 | 0 | 4.011 |
| LS400 | 8/8 | 2,525 | 3.430 | 5.254 | 1.093 | 0 | 3.706 |
| SGD2 | 0/8 | — | — | — | 1.134 | 0 | — |

Values are medians over passing trials, except window costs which use all trials. SGD2 never qualified by the deadline. For a conventional method, the window column covers the same interval of ordinary training.

Relative to the fastest successful conventional run on each seed, B1 used **35.4% less elapsed time and 42.1% less modeled work** by median paired ratio. Those controls had median time 3.148 s and median work 4.837 TFLOPs. Relative to full EDL, B1 saved 71.2% of elapsed time and 17.9% of modeled work by the same calculation. Ratios of pooled medians need not equal medians of paired ratios. The largest observed improvement in storage concerns the echo tensors. Median peak allocated CUDA memory for the whole process during a trial fell from 1,394.34 MiB to 107.36 MiB.

| Seed | LS400 updates | EHO updates | B1 updates | Savings retained | B1 ms/update | Fastest control | B1 delayed test |
|---|---:|---:|---:|---:|---:|---|---:|
| 21 | 2,900 | 1,650 | 1,700 | 96.0% | 1.102 | LS0 | 99.87% |
| 22 | 2,250 | 1,250 | 1,250 | 100.0% | 2.089 | LS0 | 99.65% |
| 23 | 2,550 | 1,400 | 1,350 | 104.3% | 2.445 | LS200 | 99.84% |
| 24 | 3,100 | 1,650 | 1,650 | 100.0% | 1.127 | LS400 | 99.55% |
| 25 | 2,450 | 1,300 | 1,200 | 108.7% | 1.150 | LS400 | 99.92% |
| 26 | 3,650 | 2,000 | 1,600 | 124.2% | 2.801 | LS200 | 99.97% |
| 27 | 2,250 | 1,250 | 1,200 | 105.0% | 1.504 | LS200 | 99.95% |
| 28 | 2,500 | 1,750 | 1,400 | 146.7% | 1.199 | LS0 | 99.44% |

B1 preserved a median 104.7% of full EDL's savings. It used fewer updates on five seeds, tied on two and needed 50 more on seed 21. All eight combined wins held through retention. F16 beat the fastest control on time and work on three seeds but preserved only 27.8% of update savings by median. It passed the combined test on zero seeds. These observations favor retaining information from the whole window over truncating to 16 steps. The comparison changes both temporal coverage and the approximation, so it cannot isolate the cause.

## Does the gain survive faster conventional training?

The primary study uses PyTorch autograd for conventional updates and an analytic backward pass for EDL. For a second comparison we used the same analytic SGD implementation for every conventional run and every plain phase of EDL, including smoothed tails. The two implementations have different floating-point operation order and can produce different learning trajectories.

| Matched analytic runs | Passed | Median updates | Seconds | Modeled TFLOPs | Window ms/update |
|---|---:|---:|---:|---:|---:|
| B1 | 7/8 | 1,350 | 1.098 | 2.815 | 1.204 |
| F16 | 8/8 | 2,375 | 2.290 | 4.978 | 2.014 |
| EHO | 8/8 | 1,425 | 6.376 | 3.443 | 25.146 |
| LS0 | 8/8 | 2,400 | 1.733 | 4.993 | 0.655 |
| LS200 | 8/8 | 2,400 | 2.478 | 4.993 | 1.092 |
| LS400 | 8/8 | 2,450 | 1.984 | 5.098 | 0.749 |
| SGD2 | 1/8 | 3,000 | 1.937 | 6.242 | 1.039 |

**B1 passed the combined test on 3/4 seeds in both cohorts**, including through retention. The seven successful B1 runs preserved a median 100% of full EDL's update savings, used 14.8% less modeled arithmetic than full EDL, and took 30.7% less time and 37.1% less modeled work than the fastest passing conventional method by median paired ratio. F16 retained 22.5% of the update savings and had no combined wins.

- **Seed 23** reached target in 1,350 B1 updates versus 2,150 for LS200. B1 still took 2.318 seconds versus 1.703. This seed illustrates substantial timing variability.
- **Seed 26** reached the validation streak only at update 3,300. Delayed test accuracy was 3,725/3,764 (98.96%), below the cutoff. This trial counts as a loss and is excluded from successful-pair ratios. The primary run on the same seed qualified in 1,600 updates. The reason for the divergence remains unresolved.

The evidence supports B1 on this full-batch modular task and GPU. It does not establish reliable gains across hardware, implementations or datasets. A useful next test is a fixed B1 protocol on new seeds with repeated interleaved timing, retaining failed runs and separating timing noise from changes in accuracy.

## What changed

[Experiment 2](07_layers.md) showed that removing whole layers lost useful learning signal. Here the shared embedding and both bias echoes follow the original recurrence exactly. Each example still receives its own discounted network. We change how the two weight matrices are represented during updates 201–400.

For one example in one affine layer, let $x_j$ be its input and $d_j$ the gradient with respect to the layer's preactivation at active step $j$. After $t$ active updates, the dense weight echo is

$$
U_t = -\frac{10}{N}\sum_{j=1}^{t}0.98^{t-j}d_j x_j^\top.
$$

**Recent history (F).** Keep the last $K$ pairs in a circular buffer. This is exact for the first $K$ updates. Each subsequent update discards the oldest pair.

**Block history (B).** Partition the 200 updates into consecutive groups of width $\lceil 200/K\rceil$. For each nonempty group $G$ use $w_j=0.98^{t-j}$ and maintain two vectors

$$
D_G=-\frac{10}{N}\sum_{j\in G} w_j d_j,
\qquad X_G=\frac{\sum_{j\in G} w_j x_j}{\sum_{j\in G} w_j}.
$$

The weight echo becomes $\hat U_t=\sum_G D_G X_G^\top$. In B1 a single pair of vectors per example per layer summarizes the whole window. The approximation drops the weighted covariance between past inputs and past gradients within each group. It is exact if the inputs within each group are identical. The experiment tests whether the approximation is useful, without assuming that covariance is small.

The forward correction uses $\sum_G D_G(X_G^\top x)$ and the backward correction uses $\sum_G X_G(D_G^\top d)$. Neither builds a per-example weight matrix. The code factors out a common power of 0.98 and updates only the current slot. This scaling is intended for the fixed 200-update interval. Extending it indefinitely would need rescaling.

## How the methods were selected

We kept [Experiment 2's protocol](07_layers.md#protocol) on addition modulo 97. The network sees 1,881 training pairs. The disjoint validation and test sets have 3,764 pairs each. Each trial starts from a paired initialization and data split. Plain SGD runs for 200 updates, EDL for 200, then SGD with label smoothing 0.3. Momentum carries across switches and the echo state is discarded after update 400. The three smoothing controls start smoothing immediately (LS0), after 200 (LS200) or after 400 (LS400) plain updates. SGD2 is plain SGD at learning rate 2 throughout.

Seed 0's matched LS400 control missed the validation target by the 4,000-update deadline. Its full grid is archived. Under the recorded amendment we moved to seed 1 for selection. Development used validation only. The times below include training to the third consecutive 99% validation check, taken every 50 updates. All candidates shown also passed validation 200 updates later.

| Seed 1 method | Updates | Window ms/update | Seconds | Modeled TFLOPs |
|---|---:|---:|---:|---:|
| LS400 | 2,700 | 1.168 | 3.524 | 5.618 |
| Full EDL | 1,800 | 25.106 | 7.536 | 4.224 |
| **B1** | 1,700 | 1.271 | 2.101 | 3.543 |
| B2 | 1,700 | 1.214 | 2.137 | 3.545 |
| B4 | 1,700 | 1.136 | 2.709 | 3.549 |
| B8 | 1,800 | 1.503 | 2.587 | 3.766 |
| B16 | 1,700 | 2.150 | 2.446 | 3.574 |
| F4 | 2,500 | 1.329 | 3.138 | 5.213 |
| F8 | 2,500 | 1.310 | 3.642 | 5.221 |
| **F16** | 2,350 | 2.074 | 3.788 | 4.926 |
| F32 | 2,700 | 3.126 | 4.022 | 5.687 |

B1 was the fastest qualifying block method by time to target. Its small timing lead over B2 is insufficient to rank the two confidently. No FIFO method retained 80% of full EDL's update savings. F16 retained the most among those under the timing limit, so it advanced as a diagnostic.

## Decision rule

The same configuration on the same seed must satisfy all of the following.

1. Reach three consecutive validation checks of at least 99% by update 4,000. After another 200 updates, validation and test must both reach 99%.
2. Average **under 6.63 ms** per update across the 200 active updates. This uses synchronized elapsed time from the end of update 200 through the end of update 400, including echo setup and periodic checks.
3. Retain at least 80% of the full EDL update saving, measured as $(n_{LS400}-n_M)/(n_{LS400}-n_{EHO})$. LS400, full EDL and the candidate must all pass with a positive denominator. Values above 100% mean the candidate saved more updates than full EDL.
4. Use no more modeled work to target than full EDL. For the combined result, also beat the fastest passing conventional method on elapsed time with no greater modeled work than that method.

The threshold for repeatability is three of four seeds in **each** cohort, 21–24 and 25–28. If an anchor fails, that seed cannot certify a combined win. We separately recompute time and work through retention. Selection used no confirmation seeds. Each schedule runs from scratch with method order rotated. The analytic check reuses the same seeds, so there are eight independent seed pairs across the two implementations.

## Numerical checks

The metadata records explicit FP64 reconstruction checks for both projections at eviction and block boundaries and through step 200. Maximum absolute error was below 2×10⁻¹⁴. With capacity for every update, both factor schemes agreed with the original dense trainer's parameters and momentum within 2.4×10⁻⁷ in the eight-step FP32 test. The analytic SGD step agreed with autograd within 6×10⁻⁸ for the short test covering both learning rates and label smoothing. These are local implementation checks. They do not guarantee identical long-run trajectories.

## Cost model

With $N$ training pairs, $V$ validation pairs, $P=180736$ dense weights, $n$ total updates and $k$ active updates, modeled operations equal

$$
P[6nN+2(N+V)\lfloor n/50\rfloor] + NkC.
$$

For conventional SGD $C=0$. Full EDL uses [the previous estimate](07_layers.md#what-the-computation-estimate-measures) $C=7P+6982$. For both factored methods the embedding adds $7\times256$. For each affine layer with input width $a$ and output width $b$ the two products in each direction cost $4K(a+b)$, including zero slots. The remaining operations are $2a+8b$ for FIFO or $5a+9b$ for blocks, covering the corrections, exact bias update and factor maintenance. The block average counts three operations per input component. The per-example echo storage is $4[865+1377K]$ bytes in FP32.

These figures estimate arithmetic, excluding ordinary optimizer vectors, loss, nonlinearities, memory traffic, scalar bookkeeping and the final test pass. They are neither hardware counters nor energy measurements. Timings are single warmed runs per seed and schedule on an RTX 5060 Laptop GPU using PyTorch 2.14.0+cu130 with highest FP32 matmul precision. They start with data and model already on the GPU. Training time includes buffer construction and validation. Runtime noise and hardware dependence limit the precision of speed comparisons.
