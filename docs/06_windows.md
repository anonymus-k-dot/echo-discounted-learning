# How long does modular addition need EDL?

28 December 2026 · [Experiment plan](../plan.md) · [Training](../experiments/window_grok.py) · [Analysis](../experiments/analyze_windows.py) · [Replay commands](04_code_and_results_guide.md#9-plan-9-modular-edl-windows)

## Decision

For this model, **use plain SGD through update 200, full EDL on updates 201–400, then smoothed SGD** if the goal is to shorten continuous EDL while keeping much of its learning advantage. All eight runs passed. At switch-off validation accuracy was at most 1.15%. The test accuracies measured after the retention interval ranged from 99.36% to 99.92%. With the same 200 active updates, delaying improved time and modeled arithmetic together on six of eight seeds and reduced update count on seven.

**For minimum elapsed time, conventional training still wins.** Plain SGD for 200 updates followed directly by smoothed SGD passed on all eight seeds and took a median 3.84 seconds to target. It beat the delayed EDL schedule on time in every pair. No EDL window achieved the planned joint win against smoothed SGD throughout.

| Schedule | Passed | Median updates | Seconds | Modeled TFLOPs | Seconds through retention | TFLOPs through retention |
|---|---:|---:|---:|---:|---:|---:|
| Continuous EDL | 8/8 | 800 | 21.34 | 3.57 | 26.62 | 4.46 |
| EDL 1–200 then LS | 8/8 | 1,800 | 7.70 | 4.22 | 7.96 | 4.64 |
| **EDL 201–400 then LS** | **8/8** | **1,450** | **6.96** | **3.49** | **7.22** | **3.91** |
| Plain SGD 1–200 then LS | 8/8 | 2,575 | 3.84 | 5.36 | 4.14 | 5.77 |
| Plain SGD 1–400 then LS | 7/8 | 2,750 | 3.87 | 5.72 | 4.17 | 6.14 |
| LS throughout | 7/8 | 2,450 | 3.37 | 5.10 | 3.67 | 5.51 |

LS denotes SGD with label smoothing. The pooled medians above describe successful runs only. The original comparisons and the new replication are separated below. Across the seven pairs where LS throughout succeeded, delaying EDL retained a median **55.6% of the continuous method's update savings**, used 27.4% less modeled arithmetic than LS and took 2.30× as long. Against continuous EDL, the delayed window was faster in 8/8 pairs but reduced arithmetic in only 5/8 at target. The advantage in arithmetic is sensitive to whether the extra 200 updates are included.

### Independent timing check, seeds 9–12

[Plan 9c replays](../results/windows/v1_add97_f20_a25_lr1_wd02_m9_ls30lr2wd01_delayed_s9-12.jsonl) tested the delayed 200-update schedule as the primary comparison, before trying to interpret shorter exposures. All finite windows below start after 200 plain updates. Each switches to LS immediately after EDL. Controls use plain SGD until the same switch. Times and modeled arithmetic are medians among successful runs.

| Active updates | Passed | Updates at target | Seconds | TFLOPs | Seconds through retention | TFLOPs through retention | Joint wins vs continuous at target / later |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 4/4 | 2,300 | 4.860 | 4.904 | 5.131 | 5.320 | 0 / 0 |
| 100 | 4/4 | 1,800 | 5.137 | 3.983 | 5.421 | 4.399 | 0 / 2 |
| 150 | 3/4 | 1,850 | 6.130 | 4.206 | 6.377 | 4.622 | 0 / 1 |
| **200** | **4/4** | **1,450** | **6.964** | **3.493** | **7.223** | **3.909** | **2 / 3** |
| Continuous EDL | 4/4 | 750 | 20.551 | 3.345 | 26.059 | 4.237 | — |
| LS throughout | 4/4 | 2,250 | 3.275 | 4.681 | 3.570 | 5.097 | 0 / 0 |

The delayed 200-update window reached the target at steps 1,450, 1,450, 1,150 and 1,600. Starting the same 200 updates immediately took 1,300, 1,900, 1,350 and 1,800. The timing effect replicated on three of four seeds. The joint win against continuous EDL **failed to replicate at target** (2/4) and passed through the later check (3/4). All four delayed runs used fewer steps than LS throughout, but none beat its time. On seed 9 the 150-update window reached validation target yet failed the test check at 98.70%. A smooth duration threshold cannot be inferred. The 50-, 100-, 150- and 200-update delayed windows retained respectively 4%, 29%, 30% and 54% of continuous EDL's step advantage by median matched fraction. Controls switching after 250, 300, 350 and 400 plain updates passed on 4, 4, 3 and 3 seeds. Only the shortest delayed window won both metrics on even one pair against its matched control.

### Why the time advantage stops there

The interval from update 200 through 400 includes echo setup, the 200 EDL updates and four evaluation checkpoints. It alone took 5.22–5.60 seconds across seeds 5–12. Holding the rest of the run fixed, the break-even time per active update is (LS time to target − time outside the window) / 200. The measured median was 26.77 ms per update. The median allowance on the seven comparable seeds was **6.74 ms**, ranging from 2.84 to 11.38 ms. A roughly fourfold reduction in this phase is a useful engineering target at unchanged learning behavior. It cannot guarantee a win on every seed.

The next experiment should keep the timing fixed and measure whether restricting echoes to a subset of layers preserves the update savings. The measured budget gives that experiment a concrete time target. There is no evidence here that 200 updates is a global optimum across starts, model sizes or training fractions.

## First replay, seeds 5–8

**The timing of 200 EDL updates mattered.** Starting after 200 ordinary updates beat starting immediately in total updates on all four seeds. Both schedules ended with SGD and label smoothing (LS). The delayed intervention was a comparison specified alongside the development winner. The development winner itself was 200 EDL updates **from initialization**, which failed the joint arithmetic and time criterion against continuous EDL.

![Screen and first replay](../results/windows/v1_add97_f20_a25_lr1_wd02_m9_ls30lr2wd01_comparison.png)

At update 200, the delayed runs already classified all training pairs correctly and none of the validation pairs correctly. At switch-off, update 400, they got only 43, 0, 0 and 9 validation pairs right out of 3,764. All four later exceeded the target. This puts the useful intervention inside the period of memorization. Waiting for high validation accuracy before turning EDL off would have kept it running longer than necessary here. These trajectories alone cannot identify which features changed.

| Seed | Continuous EDL | EDL 1–200 | EDL 201–400 | SGD 1–400 then LS | LS throughout | Test after EDL 201–400 and LS |
|---|---:|---:|---:|---:|---:|---:|
| 5 | 800 | 2,000 | 1,350 | 2,750 | 2,350 | 99.92% |
| 6 | 800 | 2,050 | 1,800 | 3,850 | 2,600 | 99.39% |
| 7 | 850 | 1,800 | 1,500 | 2,800 | 2,450 | 99.36% |
| 8 | 700 | 1,650 | 1,150 | 2,450 | missed | 99.84% |

Values are updates at the third qualifying validation check. The last column is the held-out test after 200 additional training updates. LS throughout missed by 4,000 updates on seed 8. The control switching from plain SGD to LS at 400 succeeded on every seed. Relative to that matched control the delayed intervention used a median **52% fewer updates** and **43% less modeled arithmetic**, yet took **1.76× as long** by paired ratios. This comparison isolates the EDL exposure while holding the timing of the loss and learning-rate change fixed.

### Duration and cost

Every finite EDL window in this table finishes with LS. “Target” is the third qualifying check. “Later” includes the next 200 training updates. Values are medians among successful runs. Gaps represent missed targets.

| EDL updates | Passed | Updates at target | Seconds at target | TFLOPs at target | Seconds later | TFLOPs later | Joint wins vs continuous, target / later |
|---|---:|---:|---:|---:|---:|---:|---:|
| Continuous | 4/4 | 800 | 21.337 | 3.568 | 26.620 | 4.460 | — |
| 1–50¹ | 4/4 | 2,200 | 4.485 | 4.696 | 4.793 | 5.112 | 0 / 0 |
| 1–100¹ | 4/4 | 2,150 | 6.278 | 4.711 | 6.631 | 5.127 | 0 / 0 |
| 1–150 | 4/4 | 1,950 | 6.344 | 4.414 | 6.599 | 4.830 | 0 / 1 |
| 1–200 | 4/4 | 1,900 | 7.772 | 4.429 | 8.069 | 4.845 | 0 / 1 |
| **201–400** | **4/4** | **1,425** | **7.310** | **3.441** | **7.566** | **3.857** | **3 / 3** |
| 1–500¹ | 4/4 | 1,075 | 14.405 | 3.427 | 14.678 | 3.843 | 3 / 4 |
| LS throughout | 3/4 | 2,450 | 3.370 | 5.097 | 3.673 | 5.514 | 0 / 0 |
| Plain SGD 1–200 then LS | 4/4 | 2,425 | 3.181 | 5.045 | 3.507 | 5.462 | 0 / 0 |
| Plain SGD 1–400 then LS¹ | 4/4 | 2,775 | 4.251 | 5.774 | 4.514 | 6.190 | 0 / 0 |

¹ Plan 9b exploratory follow-up using the same seeds. It also tested matched no-echo switches after 50, 100, 150 and 500 plain updates. All succeeded on all four seeds, with median times of 3.503, 3.613, 3.689 and 4.014 seconds respectively. No window beat its matched control on both metrics on any successful pair.

The 50-update start was the fastest EDL schedule measured here. It retained only 16% of the continuous method's step advantage over LS by median paired fraction. The delayed 200 and early 500 schedules retained 59% and 81% respectively among the three seeds where LS succeeded. **The shortest time, the fewest updates and the least arithmetic favor different schedules.**

Plain SGD alone and the three rechecked windows ending with unsmoothed SGD (1–400, 501–850 and 501–900) each missed on all four seeds. The finding depends on the finishing recipe.

## Protocol and accounting

[Plan 9](../plan.md) uses modular addition, p = 97, the tied ReLU MLP with 128-dimensional embeddings and 512 hidden units, and 20% training data. This fraction had a substantial historical step advantage and a reachable LS baseline. Each seed supplies 1,881 training pairs, 3,764 validation pairs and 3,764 test pairs. Validation and test split the shuffled complement in half. Updates start at one. Each processes the full training set.

An optional plain SGD lead-in precedes [full EDL](../src/loo_toy.py) with α = 0.25, lr 1, decay 0.02 and momentum 0.9. Empty echo buffers make the first active update collect history. At exit, release the echo buffers and carry the weights and momentum forward. The last phase uses either the original plain SGD recipe or the historical LS recipe (smoothing 0.3, lr 2, decay 0.01). Both decay weights by 0.98 per step. The smoothed switch also doubles the learning rate. Matched controls use the same switch with plain SGD during the intervention.

Evaluate the ordinary model every 50 updates. Require at least 3,727 correct validation predictions out of 3,764 on three consecutive checks, counting from switch-off for a finite window. The third check defines time to target. Continue training for 200 updates and require ≥99% validation accuracy again. During replays require ≥99% test accuracy at that delayed checkpoint too. The test set does not drive stopping. This checks short-term retention only.

### Development screen

[Seed 0](../results/windows/v1_add97_f20_a25_lr1_wd02_m9_ls30lr2wd01_screen_s0.jsonl) uses shared prefixes, so its times are excluded from comparisons. These are the third qualifying checks for each smoothed finish. A dash means no qualification by 1,600 updates. The retention interval can extend beyond that budget.

| Plain lead-in | 50 EDL | 100 | 200 | 300 | 400 | 500 | 600 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | — | 1,300 | 1,250 | 1,100 | 900 | 800 |
| 200 | — | — | 1,550 | 1,300 | 1,200 | 950 | 900 |
| 500 | — | — | — | 1,300 | 1,150 | 1,100 | 1,200 |

Plain SGD finishes failed in all 21 cells. After 600 EDL updates from initialization, validation was 99.10%. After 50 further plain SGD steps it was 96.12%. The corresponding smoothed finish reached the sustained target by update 800.

Continuous EDL qualified at 700 updates and LS at 2,150. The local plan's selection rule chose 200 initial EDL updates then LS, the shortest successful duration and earliest crossing at that duration. The best plain finish by endpoint validation, 500 ordinary updates then 400 EDL, was retained as a failure diagnostic. The screen cutoff is shorter than LS needed. The experiment cannot establish a global minimum duration.

### Replay and resource accounting

[Seeds 5–8](../results/windows/v1_add97_f20_a25_lr1_wd02_m9_ls30lr2wd01_confirm_s5-8.jsonl) use fresh runs from initialization with rotated method order. Conventional and finite-window runs get 4,000 updates to qualify. Continuous EDL gets 1,600. [Plan 9b](../results/windows/v1_add97_f20_a25_lr1_wd02_m9_ls30lr2wd01_extra_s5-8.jsonl) adds short and long starts and the remaining matched switches after seeing development and part of the main replay. The local plan and results are being delivered together. Git history alone cannot establish their order.

Timing uses synchronized wall time on an RTX 5060 Laptop GPU, PyTorch 2.14.0+cu130, FP32, data and initial model on device. It includes optimizer buffers, echo initialization, updates and periodic train and validation checks. One-time warm-up and the final test forward pass are excluded. Each seed and schedule was timed once. GPU clocks, temperature and competing load were uncontrolled. The original EDL trainer includes device synchronizations per chunk. These are local implementation timings.

For $n$ updates, $k$ active EDL updates, $N$ training examples, $V$ validation examples and $P=512(256+97)$ dense weights, the [Plan 8 arithmetic model](05_compute.md) gives

$$
F = P\left[N(6n+7k)+2(N+V)\lfloor n/50\rfloor\right].
$$

The first term counts dense training products, echo contractions and updates. The second counts ordinary evaluation products. We omit embeddings, biases, nonlinearities, loss, optimizer vector operations and memory traffic. TFLOPs here are trillions of modeled operations, not throughput or hardware counters. A shorter window reduces how long the 1.37 GB full-echo state is live. Its peak size stays the same.

Both methods must succeed, then the window must take less elapsed time and fewer modeled operations on at least three of four paired seeds for a joint win against a comparator. The retained fraction of the original update advantage is $(n_{LS}-n_{window})/(n_{LS}-n_{continuous})$ on each successful pair with positive denominator. Medians of paired ratios can differ from ratios of medians.
