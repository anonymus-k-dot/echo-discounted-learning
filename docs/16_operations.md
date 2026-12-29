# Experiment 11 · Does EDL's advantage extend beyond modular addition?

29 December 2026 · [Plan 19](../plan.md) · [Training](../experiments/operation_replication.py) · [Analysis](../experiments/analyze_operations.py) · [Data and replay](04_code_and_results_guide.md#19-plan-19-modular-operation-replication)

## Finding

**Full-history EDL passed all six settings.** On every seed for multiplication, subtraction and sum of squares at both training fractions, it reached sustained 99% validation accuracy earlier than plain SGD and smoothed SGD. It also retained 99% on both validation and test 200 updates later. The gain in optimizer updates therefore extends beyond addition within this model and task family.

**One-block EDL passed five of six settings.** It beat its own no-echo schedule in all 24 comparisons. Against smoothed SGD it won 22 and tied twice. Both ties occurred on the sum of squares with 30% training, leaving two wins where three were required. There were no numerical failures across the 120 runs.

![Individual hits and misses for each operation and training fraction](../results/operations/v1_mul-sub-x2y2_p97_f20-30_m9_full-a25_B1u201-400_LS400_SGD_LS0_lr1wd02_lr2wd01ls30_v50_t6000_d200_s1-4.png)

## Updates to sustained 99%

Each entry is the median among hits. Parentheses give the hit count wherever fewer than four seeds hit. A dash means no hits by update 6,000.

| Training | Operation | Full EDL | One-block EDL | Smoothed SGD | Switch at 400 | Plain SGD |
|---|---|---:|---:|---:|---:|---:|
| 20% | Multiplication | **700** | 1,550 | 2,000 | 2,350 | 2,500 (2/4) |
| 20% | Subtraction | **700** | 1,325 | 2,425 | 2,475 | — |
| 20% | Sum of squares | **725** | 825 | 1,250 | 1,475 | — |
| 30% | Multiplication | **500** | **500** | 775 | 825 | 900 |
| 30% | Subtraction | **475** | 500 | 750 | 850 | 1,025 |
| 30% | Sum of squares | **400** | 450 | 500 | 600 | 1,250 (2/4) |

All four methods other than plain SGD reached and retained the target on every run. Plain SGD had 12 hits and 11 retentions out of 24. Its second 20% multiplication seed lost retention. One-block EDL tied smoothed SGD at 450 and 500 updates on seeds 2 and 4 respectively for 30% sum of squares.

### Savings relative to smoothed SGD

Each percentage is the median of four within-seed savings divided by that seed's smoothed SGD hit time. Test accuracies are medians at each method's own delayed checkpoint. All methods in this table hit on the same four seeds.

| Training | Operation | Full EDL saved | One-block saved | Full delayed test | One-block delayed test | Smoothed SGD delayed test |
|---|---|---:|---:|---:|---:|---:|
| 20% | Multiplication | 64.99% | 22.06% | 99.95% | 99.40% | 99.79% |
| 20% | Subtraction | 72.04% | 46.55% | 99.97% | 99.85% | 99.60% |
| 20% | Sum of squares | 43.06% | 37.68% | 99.64% | 99.79% | 99.63% |
| 30% | Multiplication | 35.42% | 35.42% | 100.00% | 100.00% | 100.00% |
| 30% | Subtraction | 36.61% | 33.33% | 100.00% | 100.00% | 100.00% |
| 30% | Sum of squares | 20.00% | 5.00% | 99.95% | 100.00% | 100.00% |

The strongest full-history advantage was at 20% training. Full EDL and B1 differ in both history representation and schedule. This comparison cannot attribute the gap to history compression alone. Full EDL stores and updates large per-example matrices. The separate [addition timing result](09_repeat.md) concerns B1 and cannot be carried over to these operations.

### What the split can establish

The test contains unseen ordered inputs. Some inputs have close relatives in training. In multiplication, swapping the operands preserves the target. In subtraction the swap negates it. The median share of test pairs with the swapped input in training was 19.74% at 20% training and 29.52% at 30%.

For the sum of squares, swapping operands and changing either sign preserve the target. The median share with at least one such training equivalent was **78.33%** at 20% training and **91.63%** at 30%. The saved counts still imply strong performance on the remaining test pairs. Even assigning every delayed test error to those pairs, full EDL's worst lower bound across the four seeds was 97.61% at 20% training and 97.96% at 30%, rounded down. These bounds follow from subtracting total errors from the number of unmatched pairs. They do not measure when the model first learned that subset or show how it solved the task.

An informative follow-up would keep whole symmetry groups on one side of the split and track accuracy on unfamiliar groups during training. The present result supports transfer among modular tasks using the same MLP. It leaves transfer to new architectures and domains open.

## What was replicated

The [original development runs](03_echo_discounted_learning.md#81-other-operations) used only seed 0. We repeated the three targets on seeds 1–4, with 20% and 30% of the 9,409 ordered inputs for training. Every target is reduced modulo 97.

| Task | Target | Code |
|---|---|---|
| Multiplication | $ab$ | `mul` |
| Subtraction | $a-b$ | `sub` |
| Sum of squares | $a^2+b^2$ | `x2y2` |

For a given seed, the three tasks share their initialization and input order. The smaller training subset is a prefix of the larger one. The model is the same shared 128-dimensional embedding, 512-unit ReLU hidden layer and 97-class output. All arms use full-batch SGD with momentum 0.9. No hyperparameters were tuned on the replication runs.

| Method | Training schedule | Role |
|---|---|---|
| Full EDL | Continuous full-history EDL with discount 0.25, learning rate 1 and weight decay 0.02 | Primary replication |
| Plain SGD | Rate 2, decay 0.01 | Original conventional comparator |
| Smoothed SGD | Rate 2, decay 0.01, label smoothing 0.3 throughout | Original smoothed comparator |
| Switch at 400 | Plain rate 1, decay 0.02 through update 400, then smoothed SGD | Matched schedule for one-block EDL |
| One-block EDL (B1) | Same switch, with one-block discount 0.25 active only on updates 201–400 | Secondary transfer test |

### Decision rules

- **Hit.** Split the remaining pairs into disjoint validation and test halves, giving validation the extra item when necessary. At 20% the train, validation and test counts are 1,881, 3,764 and 3,764. At 30% they are 2,822, 3,294 and 3,293. Check every 50 completed updates. The first streak of three consecutive validation checks at or above 99% sets the hit at the third check. The last allowed hit is update 6,000.
- **Retention.** Continue exactly 200 updates after a hit. Both validation and test must then reach 99%. A run without a hit stops at 6,000. The test counts never set the stopping point or affect training. The comparison measures updates to generalization and short-term retention. It does not measure wall time, compute efficiency or long-run final accuracy.
- **Decision.** In each task and training fraction separately, full EDL must hit strictly earlier than both original comparators on the same seed and pass retention. B1 must also beat the switch-only comparator. At least three of four joint wins are required for each method. A finite miss loses to a retained hit. Ties and numerical failures cannot earn a win. A comparator that hits and later loses retention keeps its observed hit time for this comparison.
- **Comparability.** The original code checked all unseen pairs every 200 logged steps for EDL and 100 for the baselines, with its first update logged as step zero. It used 6,000 and 30,000 nominal steps respectively. We changed the scoring protocol and used a common hit deadline. The saved `first_unseen` field provides a descriptive comparison to the old first-crossing metric at the new cadence. A miss here leaves later behavior unknown.
- **Scope.** This tests transfer of settings chosen on addition. We kept the conventional schedules fixed across targets. The four seeds were previously used on addition. The six conditions are related experiments, so conclusions are reported per setting.
