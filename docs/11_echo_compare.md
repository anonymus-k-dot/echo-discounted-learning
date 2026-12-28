# Experiment 6 · Does compressing the echo cost EDL its learning advantage?

28 December 2026 · [Plan 14](../plan.md) · [Trainer and probes](../experiments/compare_echoes.py) · [Analysis](../experiments/analyze_echoes.py) · [Evidence and replay](04_code_and_results_guide.md#14-plan-14-full-versus-one-block-echoes)

## Decision

**Removing one-block compression did not restore a learning advantage on MNIST.** Full and one-block EDL reached the primary target in the same epoch in all 64 pairs, including all 32 fresh pairs. In 14 pairs the target came before compression could matter. The remaining **50 informative pairs also tied**. Full EDL never qualified earlier than B1. The largest absolute final test difference was seven of 10,000 images (0.07 percentage points).

This rules against the missing outer-product history as the main explanation for [Experiment 5](10_image_b1.md) under the tested settings. It leaves open why the learning rule works much better on modular addition and whether a different optimizer, task or intervention would change that result.

![Paired correction errors, batch gradient errors and test accuracy differences](../results/echo_compare/v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_full-B1u41-160_201-400_SGD_LS0-8-20_e50_n1000-10000_bs50-500_lr03-10_v89-96_s2001-2008_3001-3008.png)

## Did full EDL learn sooner?

We ran 256 trajectories across 16 paired seeds, two training set sizes and eight schedules. The original panel used seeds 2001–2008. The fresh panel used 3001–3008. Each seed appears at both sizes and in both windows, so the 64 comparisons are not independent replications. Replaying each original method once reproduced the validation accuracy traces and endpoints of all 288 archived Experiment 5 runs. [Seed-level results and probe statistics](../results/echo_compare/v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_full-B1u41-160_201-400_SGD_LS0-8-20_e50_n1000-10000_bs50-500_lr03-10_v89-96_s2001-2008_3001-3008.csv).

| Images | Window | Median epoch, full and B1 | Median epoch, best control | Full earlier than B1, replay / fresh | Either EDL method earlier than best control, replay / fresh | Pairs where compression could matter |
|---|---|---:|---:|---:|---:|---:|
| 1k | Early | 11 | 9 | 0 / 0 | 0 / 0 | 16/16 |
| 1k | Direct | 11 | 9 | 0 / 0 | 0 / 0 | 2/16 |
| 10k | Early | 13.5 | 13.5 | 0 / 0 | 3 / 3 | 16/16 |
| 10k | Direct | 24 | 13.5 | 0 / 0 | 0 / 0 | 16/16 |

**The clearest test was the early window on 10k.** Both versions beat the earliest successful control by one epoch on the same six seeds and tied on the other ten. Both beat the identical epoch-8 smoothing switch on seven of sixteen seeds. There is a small, split-dependent learning benefit here. B1 already captures it. The direct 10k window was substantially later than the best conventional schedule for both versions.

All 128 EDL trajectories passed the delayed checks. The conventional controls all passed on 1k. On 10k, smoothing throughout and the epoch-8 switch passed on 16/16 seeds each, the epoch-20 switch on 13/16 and plain SGD on 6/16. Missing controls never counted as EDL wins. Against the matched epoch-20 switch on 10k, both EDL methods were earlier on five of thirteen comparable seeds.

## What changed in the learning signal?

The table shows medians across 16 seeds at identical weights and histories from the full-trained path. Values are relative errors in percent. Hidden refers to the second hidden layer, since the pixel layer has no compression error. Forward errors measure the correction alone, which can differ appreciably even when the total gradient stays close.

| Images | Window | Hidden forward | Output forward | Hidden backward | Output backward | Batch gradient | Echo-specific change | Cosine of echo-specific change |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1k | Early | 6.84% | 16.87% | 4.84% | 3.67% | 1.019% | 2.612% | 0.999661 |
| 1k | Direct | 0.31% | 0.49% | 0.85% | 0.81% | 0.255% | 0.340% | 0.999995 |
| 10k | Early | 1.78% | 1.39% | 1.87% | 1.41% | 0.253% | 0.911% | 0.999959 |
| 10k | Direct | 0.41% | 0.33% | 1.11% | 0.80% | 0.206% | 0.298% | 0.999996 |

Across the 64 full-trained paths, the median batch gradient discrepancy was **0.273%**. Repeating the comparison on the B1-trained paths gave **0.261%**. The probes cover 15,360 minibatches across both paths. The echo-specific change also remained closely aligned on the B1 paths, with a minimum pooled cosine above 0.9994. These are pooled measures within each trajectory, not bounds on individual images or batches.

The epoch-level target can hide smaller differences. Across the separately trained networks, the validation accuracy gap at any recorded epoch never exceeded 0.07 percentage points. From the first possible divergence through five epochs after switch-off, the mean validation accuracy gap per pair ranged from −0.0108 to +0.0056 percentage points. The corresponding mean cross-entropy gap ranged from −0.000043 to +0.000189. Delayed test gaps ranged from −0.03 to +0.04 percentage points. All gaps subtract B1 from full.

### Higher thresholds

We also checked the higher validation thresholds from Experiment 5. These secondary endpoints require the same streak and five-epoch validation retention, without rescoring the test set. No threshold produced a pass for just one representation.

| Images | Validation target | Window | Full earlier | Same epoch | B1 earlier | Neither passed |
|---|---:|---|---:|---:|---:|---:|
| 1k | 90% | Early | 1 | 15 | 0 | 0 |
| 1k | 90% | Direct | 0 | 16 | 0 | 0 |
| 1k | 91% | Early | 1 | 9 | 3 | 3 |
| 1k | 91% | Direct | 1 | 8 | 1 | 6 |
| 10k | 97% | Early | 3 | 7 | 1 | 5 |
| 10k | 97% | Direct | 1 | 6 | 2 | 7 |
| 10k | 97.5% | Each | 0 | 0 | 0 | 16 |

The largest individual shifts at higher thresholds were five epochs. Across the thresholds there were seven earlier completions for full and seven for B1. This sensitivity matters for individual runs but offers no consistent direction. The controls and validation cadence limit the conclusion to these MNIST schedules. An improvement of less than one epoch could escape the primary measure.

## What the experiment isolates

We changed how the two affine maps after the pixel layer represent an image's past influence. Full EDL retains each past input and gradient pair. B1 keeps one weighted mean input and one summed gradient. The first layer reads fixed pixels, so its factorization is exact. The bias echoes are also exact. Both methods keep the same immediate-attribution rule for SGD with momentum. Here “full” means no compression of the outer-product history under that rule. It does not mean retraining a leave-one-out network.

For a single image at active update $t$, let $a_j$ and $d_j$ be the layer input and preactivation gradient on earlier visits $j$. With $w_j=(1-\eta\lambda)^{t-1-j}$, $c=-\eta/[B(1-\mu)]$ and $\bar a=\sum_j w_j a_j/\sum_j w_j$,

$$
U_\mathrm{full}=c\sum_j w_j d_j a_j^\top,\qquad
U_\mathrm{B1}=c\left(\sum_j w_j d_j\right)\bar a^\top.
$$

The difference is the weighted cross-covariance term discarded by B1. Applying the full matrix to a vector only requires summing the per-visit projections. The implementation computes both forward and transpose products this way. It retains every visit and materializes no large dense per-image matrix. A small FP64 check against explicit dense matrices and per-example autograd gave maximum absolute parameter or momentum differences of 2.23×10⁻¹⁶ or less for full EDL and 1.12×10⁻¹⁶ or less for B1.

### Same inputs, two comparisons

1. **Training trajectories.** For each size and seed, clone the same initialization and replay identical minibatches. Each method updates its own weights, momentum and histories. The first visit has no history. With one prior visit the two formulas coincide, so the trainer uses identical arithmetic through the second visit. The audit checks identical validation counts and loss through that point. From the third visit onward the trajectories can diverge.
2. **Local error.** During each active minibatch from the third visit onward, evaluate full, B1 and ordinary gradients at the same current weights and with the same past visits. Only the live training rule updates parameters. Repeat the probes on both the full-trained and B1-trained paths. The paired forward corrections use the same local input and the paired backward corrections use the same local preactivation gradient, taken from the full evaluation. The end-to-end gradients instead propagate each rule's own activations and derivatives. No probe uses a validation or test gradient.

For each seed, relative error is $\sqrt{\sum_b\|v_{B1,b}-v_{full,b}\|^2/\sum_b\|v_{full,b}\|^2}$ across measured batches. The gradient combines every shared weight and bias before momentum. The echo-specific change is $g_\mathrm{EDL}-g_\mathrm{plain}$ at those weights. We compare its magnitude and direction separately because a large common SGD gradient can hide a discrepancy. Cosine uses summed dot products divided by the product of pooled norms. The probe work makes these runs unsuitable for timing claims.

## Learning protocol and decision

We reproduced the [Experiment 5 protocol](10_image_b1.md#what-transferred-from-modular-addition) without tuning. Each panel uses a 784–512–512–10 ReLU classifier, α = 0.25, momentum 0.9, decoupled decay 0.0005, 20 shuffled minibatches per epoch and 50 epochs. The 1k training subset uses batch 50 and learning rate 0.03. The 10k subset uses batch 500 and learning rate 0.10. Each split uses a separate 10,000-image validation set and the official MNIST test set.

Both EDL methods use plain SGD before the intervention, then smoothing 0.1 after it. Early means updates 41–160 and direct means 201–400. Their matched no-echo schedules begin smoothing after epochs 8 and 20 respectively. Other controls are plain SGD and smoothing throughout. “Best control” here means the earliest successful qualifying epoch, with ties resolved in the order LS0, LS8, LS20, SGD. We also check the margin against all ties.

We require three consecutive epoch-end validation checks at or above 89% on 1k or 96% on 10k by epoch 45. The third check defines the qualifying epoch. Validation and test must both reach the same target five epochs later. We also score the final epoch. Test data never select the checkpoint.

To attribute a recovered advantage to removing compression, full EDL must qualify at least one epoch earlier than both B1 and the best control, while staying within 0.5 percentage points or better on delayed and final test accuracy against both. All three must qualify. The full hit must come no earlier than epoch 5 or 13 respectively, when compression can first matter. The planned rule requires at least three wins per four-seed half in both the original and fresh panels. We separately track changes against B1 alone and the matched loss switch. Only one trajectory per method is needed to compare update counts under the fixed setup. Timing repeats from the previous study do not increase the independent sample count.
