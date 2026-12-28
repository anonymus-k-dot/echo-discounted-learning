# Experiment 5 · Can one-block EDL speed up image classification?

28 December 2026 · [Plan 13](../plan.md) · [Trainer](../experiments/image_b1.py) · [Analysis](../experiments/analyze_image_b1.py) · [Run records and replay](04_code_and_results_guide.md#13-plan-13-one-block-mnist)

## Decision

**B1 preserved final accuracy on MNIST, but neither schedule consistently reduced training time and arithmetic.** Across 288 trials, all 96 B1 runs met their absolute validation and delayed test targets. Neither B1 schedule won the combined comparison on any seed or in any individual round against the fastest passing control. This differs from the [modular addition result](09_repeat.md).

| Images | B1 window | Time to target | Modeled work to target | Training work alone | Final test accuracy | Seed wins |
|---|---|---:|---:|---:|---:|---:|
| 1,000 | Early | +48.9% | +5.6% | +5.9% | 92.06% | 0/8 |
| 1,000 | Direct | +11.3% | +11.1% | +11.1% | 91.90% | 0/8 |
| 10,000 | Early | +19.3% | +0.14% | +0.20% | 97.31% | 0/8 |
| 10,000 | Direct | +87.2% | +55.2% | +55.3% | 97.29% | 0/8 |

Changes are medians of within-seed ratios against the fastest eligible conventional schedule. Positive means more cost. Training work alone removes the scheduled validation products. Final test accuracy is the median of seed medians over all epoch-50 scores. [Per-seed and per-round comparisons](../results/image_b1/v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_B1u41-160_201-400_SGD_LS0-8-20_e50_s2001-2008_r3_n1000-10000_bs50-500_lr03-10_v89-96.csv).

![MNIST time and work compared with the fastest control, and final accuracy compared with the most accurate control](../results/image_b1/v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_B1u41-160_201-400_SGD_LS0-8-20_e50_s2001-2008_r3_n1000-10000_bs50-500_lr03-10_v89-96.png)

## Why the advantage disappeared

**The original timing was often too late.** On 1,000 images, 21 of 24 direct runs reached the target before any example could benefit from its own echo. All eight seed medians tied the otherwise identical switch at epoch 20 in updates to target. Although every direct run cleared the absolute 89% check, only 3/24 stayed within the relative accuracy margin at both the delayed and final checkpoints against that round's fastest control.

**Moving earlier helped, but the update savings were small.** On 10,000 images, the cleanest comparison is early B1 versus LS8, which uses the identical loss schedule. B1 saved one epoch on three seeds and two epochs on one. It tied on the remaining four. It used 3.0% less modeled work by median paired ratio and took 15.2% longer. Against the fastest eligible control, it used less work on three of eight seeds and took longer on all eight. All 24 early runs at each size met both relative accuracy checks.

**The time penalty was larger than the arithmetic penalty.** On 10,000 images an early B1 update averaged 1.107 ms versus 0.741 ms for LS8 during the same window, including checks. The median paired ratio was 1.485. Over six active epochs, that overhead amounts to roughly 2.9 ordinary epochs at the matched rate. The model counts only 0.50% additional training arithmetic per active image. The implementation also gathers and rewrites per-image state, performs vector reductions and launches additional operations. The timing experiment does not isolate their individual costs.

**The choice of control changes the conclusion.** Against plain SGD on the larger task, early B1 won 8 of 12 comparable rounds. Against LS8 it won 0 of 24. A comparison with plain SGD alone would attribute part of the smoothing benefit to B1.

## Accuracy and cost by method

The first two numeric columns count trials. The remaining columns use medians across seed medians. Time and modeled work to target use eligible seeds. Epoch-50 values include all trials. The 1k and 10k timing campaigns ran sequentially and showed different timing variability. Use within-size comparisons.

| Images | Method | Passed | Deadline / retention failures | Epoch at target | Seconds | TFLOPs | Delayed test | Final test | Seconds to 50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1k | SGD | 24/24 | 0 / 0 | 10.5 | 0.392 | 0.174 | 90.08% | 90.28% | 1.914 |
| 1k | LS0 | 24/24 | 0 / 0 | 9 | 0.347 | 0.149 | 91.00% | 92.02% | 1.901 |
| 1k | LS8 | 24/24 | 0 / 0 | 10.5 | 0.384 | 0.174 | 91.07% | 92.03% | 1.916 |
| 1k | LS20 | 24/24 | 0 / 0 | 10.5 | 0.408 | 0.174 | 90.08% | 91.89% | 1.929 |
| 1k | B1 early | 24/24 | 0 / 0 | 9.5 | 0.504 | 0.158 | 91.14% | 92.06% | 2.071 |
| 1k | B1 direct | 24/24 | 0 / 0 | 10.5 | 0.385 | 0.174 | 90.00% | 91.90% | 2.159 |
| 10k | SGD | 12/24 | 9 / 3 | 29 | 0.428 | 1.319 | 96.21% | 96.20% | 0.735 |
| 10k | LS0 | 24/24 | 0 / 0 | 15 | 0.221 | 0.682 | 96.86% | 97.21% | 0.740 |
| 10k | LS8 | 24/24 | 0 / 0 | 14.5 | 0.216 | 0.659 | 96.87% | 97.27% | 0.738 |
| 10k | LS20 | 18/24 | 0 / 6 | 24.5 | 0.361 | 1.114 | 96.92% | 97.19% | 0.738 |
| 10k | B1 early | 24/24 | 0 / 0 | 13.5 | 0.242 | 0.615 | 96.93% | 97.31% | 0.781 |
| 10k | B1 direct | 24/24 | 0 / 0 | 24 | 0.429 | 1.093 | 96.94% | 97.29% | 0.811 |

On 10k, SGD was eligible on four seeds and LS20 on six. All other method and size combinations were eligible on all eight. Including the additional five epochs in elapsed time and work still gave no combined B1 wins against the fastest passing control. At epoch 50 both B1 windows were within 0.5 percentage points of the most accurate conventional control on every seed at both sizes. Early B1's final accuracy gap ranged from −0.08 to +0.14 percentage points across both sizes. These small differences do not establish superior accuracy.

At fixed 50 epochs, the early and direct schedules added 0.012% and 0.019% modeled work on 1k and 0.042% and 0.070% on 10k including validation. Early B1 took a median 9.0% and 6.8% longer respectively than the fastest fixed-budget control. Direct B1 took 14.1% and 10.5% longer.

### Higher validation thresholds

After observing early crossings, we checked additional thresholds using the recorded validation curves only. Entries show passes out of 24 and median seconds among passing runs. Different success sets limit the comparison. The test set was not rescored at these checkpoints.

| Images and target | Early B1 | Direct B1 | LS0 | LS8 |
|---|---:|---:|---:|---:|
| 1k at 90% | 24 · 0.626 | 24 · 1.199 | 24 · 0.423 | 24 · 0.499 |
| 1k at 91% | 21 · 0.858 | 15 · 1.286 | 21 · 0.695 | 21 · 0.705 |
| 10k at 97% | 18 · 0.467 | 18 · 0.604 | 15 · 0.525 | 15 · 0.424 |
| 10k at 97.5% | 0 · — | 0 · — | 0 · — | 0 · — |

The three extra 97% passes came entirely from seed 2003. Both B1 windows passed on six of eight seeds and LS8 passed on five. One split is too little evidence to claim better reliability.

### Would cheaper echo updates be enough?

On 10k, early B1 would have needed a median **0.752 ms per active update** to tie the fastest conventional seed medians, versus 1.107 ms observed and 0.741 ms for the identical interval of LS8. For each seed, subtract the median time spent outside updates 41–160 from the fastest eligible control's median time and divide by 120. This post-hoc estimate assumes unchanged update counts and other costs. On 1k the corresponding allowance was 1.342 ms versus 3.010 ms observed, with substantial variation in both timings.

Reducing elapsed time alone could not satisfy the combined rule on the observed learning curves. Early B1 used less modeled work on just three seeds at 10k and none at 1k. At 10k, five seeds tied the fastest control's update count and paid extra echo operations. The next test should first ask whether the correction can save more updates than the matched smoothing schedule across fresh splits. If it cannot, faster kernels alone cannot deliver both gains.

## What transferred from modular addition?

We kept the [one-block approximation](08_factors.md#what-changed), the discount of 0.25 and momentum of 0.9. Images introduce a different input layer and shuffled minibatches. The first layer reads the same fixed pixels every visit, so its rank-one weight history is exact under the attribution rule. Both later layers use a discounted mean of the example's past inputs. The [earlier MNIST diagnostic](05_compute.md#5-timed-checks-on-this-gpu) used the most recent input instead of this mean.

The model is a 784–512–512–10 ReLU MLP with no augmentation. Each seed selects 10,000 validation images from the MNIST training pool. From the remainder, sample either 100 or 1,000 images per class, and center every split with the selected training mean. Test scoring uses the official 10,000 test images. All schedules within a size and seed share initialization, splits and shuffled order. The two sizes reuse seed IDs and test data. The study evaluates one dataset and one architecture.

| Training images | Batch | Learning rate | Updates/epoch | Validation and delayed test target |
|---|---:|---:|---:|---:|
| 1,000 | 50 | 0.03 | 20 | 89% |
| 10,000 | 500 | 0.10 | 20 | 96% |

We used the previous 1k target and chose 96% for the larger sample before training. We held updates per epoch fixed to test the same exposure at both sizes. Batch size and learning rate change with sample size, so this is not an isolated dataset-size effect. Every schedule uses the same hand-coded SGD forward, backward and momentum update with decoupled weight decay 0.0005.

| Schedule | Training rule |
|---|---|
| SGD | Plain throughout |
| LS0 | Label smoothing 0.1 throughout |
| LS8 | Plain through epoch 8, then smoothing |
| LS20 | Plain through epoch 20, then smoothing |
| B1 early | Plain through epoch 2, B1 on updates 41–160, then smoothing |
| B1 direct | Plain through epoch 10, B1 on updates 201–400, then smoothing |

Both B1 schedules start with empty histories and carry all shared weights and momentum across the switches. LS8 and LS20 respectively isolate the contribution of early and direct B1. The first active epoch records each image once. Since each image occurs once per epoch, corrections can first change training in epoch 4 or 12 respectively.

## How we compared methods

Eight paired seeds (2001–2004 and 2005–2008) each run in three interleaved rounds with rotated schedule and seed order. The rounds repeat training from initialization. They measure timing variability without adding independent data splits. We keep every result. All trials run 50 epochs.

1. Check ordinary weights on validation data at each epoch end. The target time is the third consecutive qualifying check by epoch 45. Five epochs later require validation and test accuracy at or above the same target. Save the delayed model and score it after training. The epoch-50 test is a separate endpoint.
2. In each round choose the fastest passing control. B1 must reach target after its first possible correction, pass the delayed checks and use strictly less time and modeled arithmetic than that control. Both delayed and final test accuracy must be within 0.5 percentage points of the control or higher. This chosen tolerance is 50 images. It is an operational criterion, not a statistical equivalence test.
3. Count each seed once. A method needs at least two passing rounds. Compare its medians over those rounds with the fastest eligible control by median time. Require the same cost and accuracy tests plus at least two round wins. A schedule must win on at least three seeds in each four-seed cohort at each size. Missing comparisons count as non-wins.
4. For a separate final accuracy check, compare the median epoch-50 score across **all** three runs with the best control by median final score on that seed. This is a retrospective benchmark. Test scores never set the training schedule or stopping epoch.

## Minibatch recurrence and accounting

For a layer, let $a_j$ be an image's input and $d_j$ its preactivation gradient on a visit at active update $j$. At the start of update $t$ let $\rho=1-\eta\lambda$ and $w_j=\rho^{t-1-j}$, summing over that image's earlier visits in the window. With batch size $B$ and momentum $\mu$,

$$
C=-\frac{\eta}{B(1-\mu)}\sum_j w_j d_j,\qquad
A=\frac{\sum_j w_j a_j}{\sum_j w_j}.
$$

The approximate echo matrix is $CA^\top$ and the bias echo is $C$. The forward correction subtracts $\alpha C(A^\top a+1)$, and the input-gradient correction subtracts $\alpha A(C^\top d)$. Before the first visit the correction is zero. The code removes the common decay factor from the stored sums and restores it on use. Each image stores 2,059 FP32 values, including the common weight sum. This scaling is designed for short windows.

For $e$ epochs, $k$ active epochs and $N$ training images, the estimate through validation is

$$
F=e(3{,}209{,}216N + 1{,}337{,}344\times 10{,}000)+15{,}976kN.
$$

Fixed pixels require no backward input gradient. Each affine map with input width $d$ and output width $m$ adds $2d+5m$ echo operations for its forward dot, correction and history update. Later layers add approximately $2m+6d$ for backward correction and input averaging. Two more scalar operations maintain the common weight. This estimate excludes ordinary optimizer vectors, nonlinearities, loss, indexing, memory traffic and test scoring. Modeled TFLOPs are trillions of operations, not hardware counters.

Time starts after the model, batches and data are on the GPU. Synchronized wall time includes optimizer and target preparation, history allocation, training, validation and any earlier snapshot. It excludes warm-up and both test evaluations. Fixed-budget measurements can include the delayed model copy. The RTX 5060 Laptop GPU ran PyTorch 2.14.0+cu130 at highest FP32 matmul precision. Clocks and competing activity were uncontrolled, so timing differences include local runtime variation.

### Verification

The short FP64 recurrence test against per-example autograd with explicitly reconstructed outer products had a maximum absolute difference of 1.11×10⁻¹⁶ in parameters and momentum. It covers ordinary, active and smoothed steps with irregular gaps between image visits. The separate PyTorch operator check counted 160,460,800 matrix-product operations per batch of 50 and 1,604,608,000 per batch of 500 in each training mode. Each validation forward pass added 13,373,440,000. Those shape-derived counts plus the estimated B1 vector terms matched all 14,400 saved epoch rows. The operator check does not independently measure the vector terms.
