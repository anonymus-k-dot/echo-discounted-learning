# Does example-specific history improve modular generalization?

1 January 2027 · [Plan 27](../plan.md) · [Reproduction](04_code_and_results_guide.md#26-plan-27-final-comparison-and-manuscript) · [Manuscript](../paper/edl.md)

## Design

This study tests a full-history algorithm and separately tests a short compressed intervention. An early update count, an elapsed-time improvement and successful retention are different findings. We set the rules in the local plan before training and embedded that text in the JSONL header. This record does not provide an independent timestamp.

### Partition and pairing

The problem is addition modulo 97. The older ordered-pair split could expose a training pair's reverse during evaluation. Each off-diagonal pair now travels with its reverse. We randomly partition the diagonals separately. There are 1,881 training pairs, 3,764 validation pairs and 3,764 test pairs. The same CPU seed initializes a fresh shared-embedding model for each split. Each arm receives a deep copy and the same data. The method order rotates by five slots between seeds. We use the historical 128-dimensional embedding, 512 ReLUs, 97 outputs and full-batch SGD with momentum 0.9. All arms have a multiplicative parameter decay of 0.98 per update.

### Gradient implementations

Let g_i denote a single-example gradient evaluated at the point specified by the arm. The model update uses the arithmetic mean of the applied gradients. Unless smoothing is active the learning rate is 1 and decoupled decay is 0.02. All state starts at zero. The two embedding contributions for repeated operands are combined before reading a sample perturbation or measuring its norm.

| Arm in logs | Evaluation point or gradient rule |
|---|---|
| SGD | Shared weights, hard targets. |
| full | Add p_i before evaluation, then set p_i to 0.98 p_i + (10 α / 1,881) g_i. Continuous. |
| SAM | Add radius times the normalized current batch gradient. |
| individual | 1-SAM. Add radius times each normalized current sample gradient. |
| fresh | Add c times the ordinary current sample gradient. |
| previous | Add c times the preceding shifted gradient of that example. |
| shared | Add radius times the unit direction of a shared history. After each step multiply the history by 0.98 and add the mean shifted gradient. |
| EMA | Add gain times a zero-initialized EMA of ordinary batch gradients to the gradient supplied to momentum. EMA decay 0.98. |
| LS | Uniform label smoothing, learning rate 2, decay 0.01. |
| LS400 | Ordinary SGD through update 400, then LS with smoothing 0.3. |
| B1 | LS400 with one-block EDL at α = 0.25 during updates 201–400. |
| exact400 | LS400 with full-history EDL at α = 0.25 during the same window. |

Normalization uses a denominator floor of 1e-12. The fresh, previous and 1-SAM implementations use rank-one products per layer. The bias shift is included and backpropagation uses the shifted weights. The shared and EMA controls adapt prior ideas to the common optimizer. They are not replications of an entire private training or AdamW recipe.

### Scoring

Each tunable arm receives three settings and two development seeds. The score first maximizes retained successes, then minimizes total target steps with a 4,050 penalty for a miss, then maximizes final validation accuracy. A numerical failure scores zero accuracy. Residual ties take the first setting. Development never scores test data. The exact grids are in Table 1 of the manuscript. Fixed controls and windows have one setting. The warm-up includes an unscored B1 development-style run at seed 777.

The target is the third consecutive check with at least 99% validation accuracy by update 4,000. Checks are 50 updates apart. Success requires validation and, on confirmation, test accuracy of at least 99% after 200 further updates. Fit is the first observed training accuracy at least 99%. Qualification, retention, finite misses and numerical failures stay distinct. The test pass occurs only after a confirmation hit and never controls the stopping time.

Full EDL earns a material win if it succeeds and the other arm fails, or if both succeed and the other needs at least 1.10 times its updates. The strong result requires 7/8 against each of SAM, 1-SAM, fresh, previous and shared. B1 needs seven joint wins over LS400, with both successful and B1 using less elapsed time and modeled work. The summary gives paired savings as 100 times one minus the within-seed ratio. Percentile intervals use 20,000 bootstrap resamples of the common successful seeds with replacement, seed 2700. No interval is computed with fewer than two pairs. The decision rules are descriptive. Conditional estimates omit misses and cannot be generalized to all seeds.

### Cost model

Synchronized GPU time starts after data placement, model copy, target creation and initial shared momentum allocation. It includes specialized optimizer state creation, updates, Python overhead and scheduled train and validation checks. The time to the third hit excludes the retention interval and final test. Full-run peak allocated memory includes the resident starting model, copied model, split tensors, shared buffers and method state. It excludes reserved but unused allocator space and the final test. GPU software thermal throttling was observed during development. Power and temperature were uncontrolled. Treat single-run timing as local evidence.

For N = 1,881, V = 3,764, D = 256 × 512 + 512 × 97 and t updates, the matrix work baseline is D[6Nt + 2(N+V) floor(t/50)]. A multiply-add counts twice. Add the following per active update.

| Method | Extra operations |
|---|---|
| Full or exact window | 7ND for two batched history reads and the decayed outer-product update |
| SAM | 6ND for a second complete gradient |
| Fresh and 1-SAM | 4ND for a current forward and backward pass without aggregate weight gradients, plus 5,508N for rank-one products |
| Previous | 5,508N for rank-one products after the first update |
| B1 | 5,508N for rank-one products in the active window |

This model excludes ordinary optimizer vector operations, normalization, nonlinear functions, most history bookkeeping, embedding scatter, memory traffic, and the final test. It differs from the older B1 model that includes extra vector operations. The comparisons do not measure energy or all GPU instructions.

## Results


### Development and locked choices

Only full EDL at α = 0.25 crossed the validation threshold during development. It qualified at updates 1,850 and 1,750 respectively. The second run fell to 98.96% on the delayed check and counted as a failure. Every other tuned method was selected by final validation accuracy after ties on success and penalized steps. Several optima are at the edge of the tested grid. None of those choices certifies a globally optimal competitor.

| Method | Choice | Seed 27001 final validation | Seed 27002 final validation |
|---|---:|---:|---:|
| Full EDL | .25 | 99.44% | 98.96% |
| SAM | 2 | 0.69% | 5.31% |
| 1-SAM | .05 | 17.38% | 4.54% |
| Shared | 2 | 0.50% | 5.79% |
| Previous | .04 | 11.66% | 73.70% |
| Fresh | .01 | 22.34% | 12.91% |
| EMA | 2 | 0.32% | 0.16% |
| Smoothed SGD | .2 | 91.18% | 76.12% |

### Reporting note

After development, while confirmation was running, we added two descriptive summaries for cases without common successful pairs. Wilson 95% intervals describe per-method success fractions across eight seeds. The first 1,000 updates provide a common checkpoint for validation accuracy, elapsed time and modeled arithmetic where available. No scores are carried forward or imputed. These summaries do not enter selection or the two original decisions.


### Confirmation

**Both decision criteria failed.** Full EDL achieved 3/8 material wins against each of the five specified controls. B1 had zero joint wins over LS400. No comparator reached the validation target, so the conditional paired savings and bootstrap intervals are undefined. All 96 confirmation runs remained finite. Three full EDL runs retained the target. The descriptive Wilson interval is 13.68–69.43% for full EDL versus 0–32.44% for each other method. These intervals do not test paired differences.

| Seed | Full EDL qualification | Final validation | Delayed test | Outcome |
|---|---:|---:|---:|---|
| 27101 | 2,300 | 99.55% | 99.23% | Retained |
| 27102 | 3,300 | 99.02% | 98.86% | Failed test |
| 27103 | 1,900 | 99.23% | 98.78% | Failed test |
| 27104 | — | 98.22% | — | Miss |
| 27105 | 3,100 | 99.20% | 99.07% | Retained |
| 27106 | — | 96.39% | — | Miss |
| 27107 | 2,500 | 99.04% | 99.55% | Retained |
| 27108 | — | 98.49% | — | Miss |

![Validation percentages at 1,000 updates and at stopping](../paper/grouped.png)

The last two digits of the seed label each column. Orange outlines mark retained successes. All runs reached 1,000 updates. At that checkpoint full EDL led every other arm on every seed. Its median validation accuracy was 59.92%. The best other median, the exact window, was 1.86%. This descriptive gap cannot be converted to an equal-quality speedup. Median time through 1,000 updates was 24.69 seconds for full EDL and 1.08 seconds for SGD. Median peak allocation was 1,393.7 MiB versus 89.9 MiB. Among the three retained runs only, full EDL took a median 2,500 updates, 61.68 seconds and 11.15 trillion modeled operations to qualify.

B1 reduced median peak allocation to 111.5 MiB. Its median endpoint validation accuracy was 76.70%, versus 80.33% for the exact window and 23.62% for the switch alone. All three stopped at 4,000 updates. Restoring dense history for the same short window did not recover the continuous result. The full method and short schedules also differ in final loss and learning rate.

### Interpretation and stopping point

The tested continuous history produced earlier high validation accuracy on the grouped partition. It did not reliably meet the retained target. The grids were small, magnitudes were tuned rather than matched at every step, and the last-gradient and shared controls change more than one property of the perturbation. These data do not establish that persistent state is necessary. The split change is also confounded with seeds and other protocol choices across studies. Do not attribute the difference from earlier ordered-pair experiments solely to reversed-pair overlap.

The campaign stops here. The draft separates accuracy per update, resource cost, and retained success. No new variant, additional tuning or adjusted threshold was used. The manuscript uses 1-SAM, SAM, DP-SAT-Momentum and Grokfast as related work. The unresolved GCAM primary source remains outside any priority claim.

[Raw logs, all-run CSV and scored JSON](../results/final/) · [Manuscript Table 2](../paper/edl.md) · [PDF](../output/pdf/edl.pdf)
