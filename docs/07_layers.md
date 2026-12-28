# Experiment 2 · Which layers need EDL during updates 201–400?

28 December 2026 · [Plan 10](../plan.md) · [Trainer](../experiments/layer_grok.py) · [Paired analysis](../experiments/analyze_layers.py) · [Evidence and replay](04_code_and_results_guide.md#10-plan-10-layer-ablations)

## Decision

**Keep all three echoes if the goal is fewer updates. Use smoothed SGD throughout for the shortest median training time on this setup.** Full EDL took fewer updates than every successful subset on every seed. Compared with the fastest conventional method per seed, it used a median **31.9% less modeled arithmetic** and took **1.88× as long**. No mask preserved at least 80% of the update savings and won on time and arithmetic together on even one seed.

![Paired savings, time and arithmetic across the seven masks](../results/layers/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_grid_s13-20.png)

The first panel measures the fraction of full EDL's update savings relative to the identical switch without echoes. The other two compare each successful run with that seed's fastest successful conventional method. Dots are eligible seeds and diamonds are paired medians. The dashed lines mark 80% retention and conventional parity. The output-only run on seed 14 missed the delayed test check at 98.99%.

## What each layer contributes

| Echoes | Passed | Median updates | Seconds | Modeled TFLOPs | ms/update during 201–400 | Echo MiB | Savings retained | ≥80% on seeds 13–16 / 17–20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Embedding | 8/8 | 2,500 | 4.081 | 5.202 | 0.654 | 1.84 | 5.7% | 0 / 0 |
| Hidden | 8/8 | 2,450 | 7.114 | 5.444 | 17.770 | 944.17 | 4.2% | 0 / 0 |
| Output | 7/8 | 2,350 | 4.706 | 5.021 | 7.251 | 357.06 | 12.5% | 0 / 0 |
| Embedding + hidden | 8/8 | 2,150 | 6.660 | 4.820 | 17.839 | 946.01 | 34.6% | 0 / 0 |
| Embedding + output | 8/8 | 2,250 | 4.949 | 4.813 | 7.256 | 358.89 | 25.6% | 0 / 0 |
| Hidden + output | 8/8 | 1,750 | 7.507 | 4.119 | 25.031 | 1,301.23 | 75.7% | 1 / 1 |
| **All three** | **8/8** | **1,300** | **6.551** | **3.183** | **24.443** | **1,303.07** | **100%** | **4 / 4** |

The strongest pair was hidden plus output. It cleared 80% only on seeds 16 and 18. The pattern is consistent with a benefit from applying the corrections together. In particular, the embedding alone did little, yet removing it from full EDL cost a median **325 extra updates**. It saved only 1.84 MiB and full EDL was faster end to end in seven of eight pairs. Removing the hidden or output echo cost **875 or 850 extra updates** respectively. Each removal increased the update count on all eight seeds. These are medians of within-seed differences. They do not establish that every layer must be active at every step within the window.

## Conventional comparisons

| Control | Passed | Median updates | Seconds | Modeled TFLOPs | Seconds through retention |
|---|---:|---:|---:|---:|---:|
| Smoothed SGD throughout (LS0) | 8/8 | 2,425 | 3.532 | 5.045 | 3.895 |
| Start smoothing after 200 (LS200) | 8/8 | 2,550 | 4.146 | 5.306 | 4.458 |
| Start smoothing after 400 (LS400) | 8/8 | 2,550 | 4.027 | 5.306 | 4.371 |
| Plain SGD, learning rate 2 (SGD2) | 2/8 | 3,675 | 3.771 | 7.646 | 3.980 |

All target and retention medians use successful runs. Window cost uses every measured window. LS0 was fastest on seven seeds and LS200 on seed 18. Full EDL passed with 99.44–99.97% delayed test accuracy. Its median through retention was 6.880 seconds and 3.599 modeled TFLOPs. The combined decision was unchanged through retention.

The following counts require a time win and arithmetic parity or better, before imposing the update-savings requirement. Denominators count pairs with two successes. Four SGD2 runs missed the deadline and two failed retention.

| Echoes | vs LS0 | vs LS200 | vs LS400 | vs SGD2 | vs fastest at target | vs fastest through retention |
|---|---:|---:|---:|---:|---:|---:|
| Embedding | 1/8 | 4/8 | 3/8 | 1/2 | 1/8 | 2/8 |
| Output | 0/7 | 0/7 | 0/7 | 0/2 | 0/7 | 0/7 |
| Embedding + output | 0/8 | 1/8 | 0/8 | 0/2 | 0/8 | 0/8 |
| Each of H, EH, HO, EHO | 0/8 | 0/8 | 0/8 | 0/2 | 0/8 | 0/8 |

## What would make training faster?

The 200 full EDL updates alone took a median **4.89 s**, longer than the entire median LS0 run. On each seed, subtract time outside the active window from the fastest successful conventional time and divide by 200. That gives the maximum mean active time per update at parity, assuming unchanged learning and other costs.

| Seeds | Break-even ms per update, in seed order |
|---|---|
| 13–16 | 9.627, 9.131, 11.283, 10.872 |
| 17–20 | 6.274, 7.879, 9.779, 6.631 |

The pooled median allowance is 9.379 ms. To win on at least three seeds in **each** cohort with a common active cost, aim below **6.63 ms**. That is roughly a 3.7× reduction from 24.44 ms. This is an engineering target conditional on preserving the learning curve. A new implementation needs fresh end-to-end trials.

The next test should keep the cheap embedding echo and reduce the cost of both dense histories. One candidate is a bounded sum of recent per-example outer products for H and O. Measure the active time before a full training sweep and check the cost of reconstructing forward and backward corrections. Truncation changes the learning rule, so it needs the same accuracy and update-savings tests.

## Protocol

The [window experiment](06_windows.md) identified a useful interval. Here the interval stays fixed. On each seed we draw the same split and initialization for all eleven methods, independently train each from the start and rotate method order. We use full-batch addition modulo 97 with 1,881 training pairs, 3,764 validation pairs and 3,764 separate test pairs. We run the entire grid on [seeds 13–16](../results/layers/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_grid_s13-16.jsonl) and repeat unchanged on [seeds 17–20](../results/layers/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_grid_s17-20.jsonl).

- **E** is the shared 128-dimensional embedding. **H** maps the concatenated inputs to 512 ReLU units. **O** maps those units to 97 logits. Each affine group includes its bias. The mask controls echo storage, discounting and attribution. Every parameter receives the ordinary optimizer update in every condition.
- **Updates 1–200** use SGD with learning rate 1, momentum 0.9 and decoupled weight decay 0.02. **Updates 201–400** keep those settings and start the selected echoes at zero. **Update 401 onward** discards all echoes and uses label smoothing 0.3, learning rate 2 and decay 0.01. We preserve the model and momentum across both transitions.
- **LS400** disables all echoes with the same switch. **LS200** and **LS0** start smoothing after 200 and zero plain updates. **SGD2** uses learning rate 2 and decay 0.01 without smoothing throughout.
- **Qualification** requires three consecutive validation checks at or above 99% by update 4,000. Checks occur every 50 updates on ordinary weights. The first eligible check for a switched method is at the switch. We time the third success, then train 200 more updates and require both validation and test accuracy of at least 99%. A failed run stays in the pass count and contributes no successful time or ratio.

## What is switched off?

Let $M$ select the parameter groups whose echoes are active. Within the window, each example uses the following gradient and immediate attribution rule from the original SGD experiment.

$$
g_i = \nabla\ell_i(\theta - 0.25 M u_i),\qquad
u_i \leftarrow 0.98 u_i - \frac{10}{N} M g_i .
$$

The shared optimizer accumulates $v\leftarrow0.9v+\sum_i g_i/N$ and updates $\theta\leftarrow0.98\theta-v$. The factor 10 in the attribution heuristic is $1/(1-0.9)$. This does not reconstruct a separate exact momentum history for each example.

An unselected layer still sees gradients from the corrected network. For example, selecting O changes the logits and the gradient flowing through H and E. For a selected affine layer, both the forward product and the backward input gradient use the discounted weight. For equal operands the embedding lookup combines both contributions to the same row.

## What counts as keeping the advantage?

For each seed with successful trials and a positive denominator, compute

$$
R_M = \frac{n_{\mathrm{LS400}}-n_M}{n_{\mathrm{LS400}}-n_{\mathrm{EHO}}}.
$$

Here $n$ is the update of the third qualifying check. Zero means no gain over the identical loss switch. One means the full EDL gain. A negative value means the mask took longer in updates than the matched switch. The chosen threshold is $R_M \geq 0.8$.

The speed comparison uses the fastest **successful** conventional control on that seed and the arithmetic of that same control. A joint win requires strictly lower elapsed time and no more modeled work. We require both preservation and a joint win on the same seed on at least three of four seeds in **each** cohort. The fastest control per seed is a demanding retrospective benchmark. We also compare against each fixed control. At the later checkpoint we reselect the fastest control by time through retention. These are descriptive tests on a small sample.

## What the computation estimate measures

We count dense products plus incremental echo arithmetic. With $P=256\times512+512\times97$, $N$ training pairs, $V$ validation pairs, $n$ updates and $k$ active updates,

$$
F_M=P[6nN+2(N+V)\lfloor n/50\rfloor]+kN\sum_{g\in M} C_g.
$$

For an affine group with input width $a$ and output width $b$, $C_g=7ab+6b+2a$. Forward and backward echo contractions cost $4ab$. Decaying the echo and adding an outer product cost $3ab$. The remaining terms cover bias and vector corrections, including scaling the gradient once. For the embedding, $C_E=7\times256$ covers the tied-row correction and echo recurrence. As in [Plan 8](05_compute.md), this estimate omits the ordinary optimizer, loss, nonlinearities, memory traffic and final test pass. It cannot establish total device instructions or energy use.

The timer starts after data and model placement on the RTX 5060 Laptop GPU. It includes optimizer buffers, echo allocation, training and synchronized train/validation checks. Warm-up and the final test forward pass are excluded. The active implementation uses an analytic full-batch backward pass. Conventional updates use PyTorch autograd. Timings include these implementation effects. A single timing per method and seed leaves variability from GPU clocks and competing load. Compare within this sweep. The older trainer in Experiment 1 used chunks and extra synchronizations.

## Numerical checks

The [small-model check](../results/layers/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_grid_check_p7_d8_h12_s42.json) compares parameters, nonzero carried momentum and selected echo tensors against per-example autograd for all eight masks, including repeated operands. Full EDL also runs against the original chunked trainer. The three-update preflight had maximum absolute error 3.82×10⁻⁶ or less.

An initial five-update FP32 check exceeded the absolute tolerance of 2×10⁻⁵. The extended replay records both absolute error and error divided by one plus the absolute reference value. Over five updates the largest FP32 absolute error was 7.63×10⁻⁵ and the largest scaled error was 7.61×10⁻⁶. Repeating from identical initial values in FP64 reduced maximum absolute error to 3.98×10⁻¹³. This supports floating-point sensitivity in the small comparison. It does not imply bitwise equivalence over a full training trajectory.
