# Experiment 14 — Do adaptive echo limits help at the same total magnitude?

2026-12-29 · [Plan 22](../plan.md#plan-22--experiment-14-local-limits-versus-matched-global-discount-2026-12-29) · [Reproduction](04_code_and_results_guide.md#22-plan-22-adaptive-echo-limits)

**Local limits redistributed the correction substantially, but showed no advantage over a matched global discount.** Both methods kept perfect training accuracy on four fresh seeds at both limits. Only one seed reached sustained 99% validation accuracy with any method. On that seed the matched global discount reached the target one check earlier than the adaptive rule.

## Paired results

For a miss the table gives validation accuracy at the 30,000-update deadline. For a hit it gives the qualifying update. All three hits scored 100% on both validation and test 500 updates later. No test data was scored for misses.

| Seed | Layer limits | Matched global | Frozen control |
|---|---:|---:|---:|
| 8301 | Miss · 0.58% | Miss · 0.79% | Miss · 0.82% |
| 8302 | Miss · 21.49% | Miss · 22.71% | Miss · 20.13% |
| 8303 | Miss · 11.26% | Miss · 12.81% | Miss · 14.75% |
| 8304 | 13,600 | 13,500 | 13,700 |

The adaptive rule had **0/4 joint learning wins** and **0/4 stability wins at each limit**. All nine misses stayed finite. With only one common hit, we cannot estimate a reliable speed difference or conclude that the methods are equivalent. No seed exhibited the early numerical failure seen with unrestricted α = 0.25 in [Experiment 13](18_instability.md).

![Magnitude distribution and validation curves on the four fresh seeds](../results/limits/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_match1e-4_local-global-frozen_c1e-05_stress3e-05_v100_t30000_d500_s8301-4.png)

The top panel gives medians across seeds of each site's median relative correction over the 199 nonzero updates. The vertical ranges span seed medians. The scale is logarithmic. The lower panels show validation accuracy with dots at qualifying checks. The curves overlap closely.

## Did the intervention change anything?

Yes. In the main window, local limits reduced the nominal discount at 5,564 of 5,572 noninitial site-updates. Every site's median direct correction was about 10 parts per million of its local output. Under the global discount that quantity ranged from 0.30 for position embeddings to 27.31 for FC2, the strongest early trigger in Experiment 13.

| Site | Median share of squared correction with local limits | With matched global |
|---|---:|---:|
| FC2 | 10.87% | 80.49% |
| Readout | 48.94% | 13.57% |
| FC1 | 32.38% | 5.92% |
| Attention QKV | 6.93% | 0.009% |

Shares divide each site's summed squared correction norm by the total over the window and take the median across seeds. The table shows the four largest sites under local limits. [All site measurements](../results/limits/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_match1e-4_local-global-frozen_c1e-05_stress3e-05_v100_t30000_d500_s8301-4_sites.csv).

Across 800 paired updates at the selected cap and 800 at the larger stress cap, the maximum relative mismatch in total direct correction was **0.00025%** and **0.00089%** respectively, rounded up. The maximum after float32 subtraction was below 0.0021% across both panels. All were below the planned 0.01% tolerance. Each arm maintained 2,822/2,822 correct at every window update. Even with most of the global correction concentrated in FC2, the global path stayed stable here. Neither cap exposed a stability boundary on these fresh seeds.

## Cost

Median window times were 12.40 seconds for local limits and 14.64 seconds for the matched global control. The latter evaluated 1,596 forwards for 800 accepted updates while fitting its scalar. Its timing excludes producing the target norms on the adaptive path. A fixed discount would not incur that fitting cost.

On the only common hit, observed training time through delayed evaluation was 54.33 seconds for local limits, 56.22 seconds for matched global and 42.54 seconds for frozen. Timings charge the shared warmup to each arm and exclude model creation and state cloning. The separate stress runs are excluded. Both EDL arms stored 2.21 GiB of history and allocated about 3.15 GB peak above setup during the window. The frozen path allocated about 0.11 GB above setup. These are single timings on an RTX 5060 Laptop GPU. Total FLOPs and repeated timing variability were not measured. [Per-run scores and costs](../results/limits/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_match1e-4_local-global-frozen_c1e-05_stress3e-05_v100_t30000_d500_s8301-4_runs.csv).

## Protocol

We reused [Experiment 12](17_transformer.md)'s one-layer transformer on modular addition at 30% training data. This keeps the setting where [Experiment 13](18_instability.md) traced early failure to several sites, especially the feed-forward output (FC2). Each seed defines an initialization and split of 2,822 training, 3,294 validation and 3,293 test pairs. All three arms start from the same 1,000-update warmup, including weights, momentum and frozen second moments. No warmup history enters either EDL arm.

**Adaptive limits.** For updates 1,001–1,200, let B be a site's ordinary output evaluated on the current incoming activations, and U its unscaled echo on those same inputs. The site returns B − αU, using

```text
α = min(0.25, cap × ||B||₂ / max(||U||₂, 10⁻³⁰))
```

The cap is common to the seven sites. The resulting discount varies by site and update. It is held fixed during backpropagation. The norm pools all examples, positions and channels, including all projected QKV positions. Individual examples can exceed the average limit. Sites keep their original per-example history updates, including frozen preconditioning.

**Matched global discount.** On each update we save the adaptive path's target, the square root of the sum of squared norms of the seven applied corrections. The comparator has its own model state and histories. It uses one scalar for all sites, refitting it by the ratio of target to observed norm and reevaluating the forward pass because changes upstream affect downstream inputs. Only the accepted pass is differentiated. We required exact zero at initialization and relative mismatch at most 0.01% at every nonzero update, with up to eight forward passes. We also recorded the norm of B minus the rounded float32 output. This comparison matches direct activation corrections. It leaves gradient norms, parameter changes and downstream effects free to differ.

**Frozen control.** The same optimizer continues without echoes. Both EDL arms discard their histories after update 1,200 and use the identical frozen training rule thereafter. The global comparator needs the adaptive targets. It is an experimental control with access to a separate run.

### Selection and stopping

We selected the first descending limit for which both methods maintained at least 99% training accuracy at every window update and again 500 updates later on development seed 0. Validation and test scores did not select the cap. The next larger limit was reserved for a separate stability check on the evaluation seeds. When the adaptive path drops below 99%, its targets end. A global run that stays above 99% only to that point counts as a partial comparison.

| Limit as a fraction of local output | First adaptive drop after freeze | Matched global outcome |
|---:|---:|---|
| 0.001 | 3 | Dropped at 3 |
| 0.0003 | 3 | Above 99% through 3, then stopped |
| 0.0001 | 4 | Above 99% through 4, then stopped |
| 0.00003 | 6 | Above 99% through 6, then stopped |
| 0.00001 | None | Both perfect at 1,200 and 1,700 |

On seeds 8301–8304 the stability criterion required an intact adaptive window and a failed matched global window on at least three seeds at the same cap. For learning, we required three consecutive validation checks at 99% or higher, sampled every 100 updates through 30,000. The hit is the third check. A retained hit also requires 99% on both validation and test 500 updates later. The test split is queried only at that delayed check. An adaptive learning win required earlier retained success than both controls on the same three or more seeds. A finite deadline miss loses to a retained hit. Ties, unstable runs and invalid matches cannot earn a paired win.

[Development screen](../results/limits/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_match1e-4_caps1-3e-3to-6_d500_s0.json) · [Paired trajectories](../results/limits/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_match1e-4_local-global-frozen_c1e-05_stress3e-05_v100_t30000_d500_s8301-4.jsonl) · [Magnitude checks](../results/limits/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_match1e-4_local-global-frozen_c1e-05_stress3e-05_v100_t30000_d500_s8301-4_match.csv)

## Separate reference check

After the first three adaptive misses, we used seed 8004 because it had the earliest frozen success in Experiment 12. This post-hoc check reproduced the archived frozen learning curve, qualifying step and test count exactly. Local limits, global discount and frozen training all hit at 6,200 and scored 3,292/3,293 on delayed test. This checks the pipeline on a known success. The seed is excluded from every primary count, chart and CSV. [Reference replay](../results/limits/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_match1e-4_local-global-frozen_c1e-05_v100_t30000_d500_reference_s8004.json).

## What remains open

The local cap changed where the correction went. Both allocations stayed stable on the fresh seeds, and neither improved the success rate over frozen training. A next experiment could vary total correction size on development seeds until one method loses training accuracy, then test the preselected range on fresh seeds. That would measure how much correction each rule tolerates before asking whether a larger stable correction improves held-out learning.
