# Experiment 4 · Does one-block EDL consistently save time and computation?

28 December 2026 · [Plan 12](../plan.md) · [Training](../experiments/repeat_grok.py) · [Analysis](../experiments/analyze_repeats.py) · [Evidence and replay](04_code_and_results_guide.md#12-plan-12-repeated-timing)

## Decision

**Yes, on this modular addition task.** One-block EDL (B1) passed the consistency rule on all eight fresh seeds, four in each cohort. Against the fastest eligible conventional schedule per seed, it saved a median **34.7% of training time** and **42.7% of modeled arithmetic**. B1 passed the delayed accuracy check in all 40 runs. Delayed test accuracy ranged from 99.07% to 99.95%.

| Endpoint | Joint wins by seed | Joint wins by round | Median time saved | Median modeled work saved |
|---|---:|---:|---:|---:|
| Third consecutive qualifying check | 8/8 | 39/40 | 34.7% | 42.7% |
| After 200 further updates | 8/8 | 38/40 | 31.2% | 39.3% |

The advantage comes from **needing fewer updates**. Against each round's fastest passing control, B1 took a median 13.0% more time per update averaged over the whole run, including checks. Yet even against the control requiring the fewest updates that round, B1 saved at least 200 updates in every comparison. Its 200 active updates averaged 1.23 ms per update by median across runs, ranging from 1.15 to 5.67 ms. All 40 window averages cleared the prior 6.63 ms target.

![Round and seed comparisons of time and modeled arithmetic](../results/repeat/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_analytic_B1_LS0-200-400_SGD2_s1001-1008_r5.png)

## How stable was the advantage?

The table uses per-seed medians of passing runs. The time ranges show all five B1 trials. The fastest qualifying conventional control can differ between the seed and its individual rounds. See the [paired results](../results/repeat/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_analytic_B1_LS0-200-400_SGD2_s1001-1008_r5.csv) for the selected controls, ratios and outcomes for both endpoints.

| Seed | B1 updates | Control updates | B1 seconds | B1 range (s) | Fastest control | Control seconds | B1 TFLOPs | Control TFLOPs | Round wins |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| 1001 | 1,600 | 2,850 | 1.349 | 1.154–4.481 | LS200 | 2.077 | 3.335 | 5.930 | 4/5 |
| 1002 | 1,350 | 2,600 | 1.071 | 1.009–1.137 | LS400 | 1.878 | 2.815 | 5.410 | 5/5 |
| 1003 | 1,550 | 2,750 | 1.189 | 1.144–1.457 | LS200 | 1.915 | 3.231 | 5.722 | 5/5 |
| 1004 | 1,100 | 1,900 | 0.901 | 0.868–0.941 | LS200 | 1.372 | 2.295 | 3.953 | 5/5 |
| 1005 | 1,400 | 1,850 | 1.103 | 1.069–1.395 | LS0 | 1.320 | 2.919 | 3.849 | 5/5 |
| 1006 | 1,100 | 2,550 | 0.902 | 0.837–1.143 | LS400 | 1.869 | 2.295 | 5.306 | 5/5 |
| 1007 | 1,950 | 2,450 | 1.650 | 1.372–2.708 | LS0 | 1.970 | 4.063 | 5.097 | 5/5 |
| 1008 | 1,250 | 2,050 | 0.996 | 0.978–1.246 | LS0 | 1.410 | 2.607 | 4.265 | 5/5 |
| **Median** | **1,375** | **2,500** | **1.087** | | | **1.874** | **2.867** | **5.201** | |

Time savings by seed ranged from 16.3% to 51.7%. B1 used less modeled work than even the least-work eligible conventional method on every seed, by a median 41.2%. That method differed from the fastest on seed 1004. The arithmetic win also held against the least-work successful control in all 40 individual rounds.

**The timing losses matter.** In round five on seed 1001, B1 reached the target in 1,600 updates versus 2,800 for LS400, but took 4.481 seconds versus 2.278. Including retention added a second timing loss on seed 1005 in round five (2.690 versus 2.127 seconds for LS200). The source of the timing variation is unresolved. All observations were retained, including a 20.54-second failed LS400 run on seed 1007 in round four.

## Coverage of conventional runs

| Method | Passed | Missed deadline | Failed retention | Eligible seeds | B1 time and work wins on comparable rounds |
|---|---:|---:|---:|---:|---:|
| B1 | 40/40 | 0 | 0 | 8 | — |
| LS0 | 39/40 | 1 | 0 | 8 | 38/39 |
| LS200 | 37/40 | 1 | 2 | 8 | 37/37 |
| LS400 | 34/40 | 5 | 1 | 7 | 33/34 |
| SGD2 | 1/40 | 38 | 1 | 0 | 1/1 |

The sparse SGD2 successes do not support a timing conclusion for that method alone. Every round had a successful conventional comparator. The result is specific to this model, dataset split protocol, baseline set and GPU. The repeated timings improve the local estimate. They do not demonstrate transfer to images or larger models.

## Replication protocol

We fixed the one-block method (B1) selected in [Experiment 3](08_factors.md). We used eight fresh seeds in two cohorts, 1001–1004 and 1005–1008. Each seed fixes a model initialization and split for all five schedules. Each of five rounds trains every schedule from scratch. We rotate seed order between rounds and method order within each seed. Each method occupies each of the five timing positions once per seed. No hyperparameters change across rounds. The eight seeds are the units of replication. The 40 paired rounds measure repeatability within and across seeds.

The task is full-batch addition modulo 97 with 1,881 training pairs (20%), 3,764 validation pairs and a separate 3,764 test pairs. A shared 128-dimensional embedding feeds a 512-unit ReLU layer and 97 logits. All methods use momentum 0.9 and the analytic SGD implementation from Experiment 3. Plain updates use learning rate 1 and decoupled decay 0.02. Smoothed updates use learning rate 2, decay 0.01 and label smoothing 0.3.

| Schedule | Updates 1–200 | Updates 201–400 | From 401 |
|---|---|---|---|
| B1 | Plain | One-block EDL with α = 0.25 | Smoothed |
| LS0 | Smoothed | Smoothed | Smoothed |
| LS200 | Plain | Smoothed | Smoothed |
| LS400 | Plain | Plain | Smoothed |
| SGD2 | Plain at learning rate 2 and decay 0.01 | Same | Same |

B1 uses exact embedding and bias histories with one pair of decay-weighted vectors per example per affine layer. [The approximation](08_factors.md#what-changed) summarizes the whole interval. It starts empty at update 201 and is released after update 400. Model weights and momentum carry across transitions. LS400 isolates the effect of the intervention at the identical loss switch.

All schedules use the same qualification test. Ordinary model weights must reach at least 99% validation accuracy at three consecutive 50-update checks by update 4,000. For switched methods the switch checkpoint is the first eligible check. We time the third success. After 200 additional updates both validation and test must reach at least 99%. Passing the delayed checks is required even for the primary time comparison. We separately evaluate time and work through that later checkpoint.

## How we count a win

1. For each seed, a method needs at least four successful trials out of five. Calculate median elapsed time and median modeled arithmetic separately over that method's passing trials. The control with the shortest eligible median time supplies **both** comparison values.
2. In each round, compare B1 with the fastest conventional method that passed that round. This can differ from the seed's median winner. A round win requires strictly lower time and strictly less modeled arithmetic. Failed B1 trials and missing comparisons count as non-wins.
3. A seed win requires B1 eligibility, both medians strictly lower and at least three round wins. Consistency requires at least three seed wins in **each** cohort. For the later endpoint, recompute both the median winner and each round's winner using the longer elapsed times.

We also check against the lowest median work among the eligible controls, even when a different control is fastest. Paired percentage savings use one ratio per eligible seed, then the median of those ratios. This can differ from dividing two overall medians. A run that misses the deadline has no observed successful time.

## What is measured

All five schedules share the same warmed RTX 5060 Laptop GPU, PyTorch 2.14.0+cu130 and highest FP32 matmul precision. Synchronized elapsed time includes optimizer buffers, target preparation, echo setup, updates, training and validation checks. Model and data placement, warm-up and the final test forward pass are outside the timer. A fresh run repeats optimization, so variation in elapsed time includes changes in update count. GPU scheduling, power state and floating-point reduction order were uncontrolled.

The [Experiment 3 cost model](08_factors.md#cost-model) counts matrix products, scheduled evaluation products and extra B1 vector operations. For $n$ total updates, $k$ active B1 updates, $N$ training pairs and $V$ validation pairs the count is

$$
F = 180736 [6nN + 2(N+V)\lfloor n/50\rfloor] + kN(5508+11113).
$$

For conventional runs $k=0$. B1's extra cost per active example is 5,508 operations in factored matrix products and 11,113 in embedding, bias and factor maintenance and corrections. TFLOPs here are trillions of modeled floating-point operations. The model excludes ordinary optimizer vector operations, nonlinearities, loss, memory traffic, scalar bookkeeping and the final test pass. It does not measure GPU instructions or energy.

### Operator cross-check

After timing finished, an [untimed PyTorch check](../results/repeat/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_analytic_B1_LS0-200-400_SGD2_s1001-1008_r5_operators_s1001.json) counted the shapes of the dispatched matrix products for ordinary, smoothed and active updates and a train/validation check. Ordinary and smoothed updates each cost 2,039,786,496 dense operations. B1 cost 2,050,147,044, including 10,360,548 batched matrix operations. Each scheduled evaluation added 2,040,509,440. Using those counts reproduced the dense component of **all 11,415 saved checkpoints**. The separate 20,903,553 B1 vector operations per active update remain a formula estimate. Together these imply about 6.25 billion extra operations over the entire window, roughly three ordinary updates.
