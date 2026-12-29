# Experiment 13 — Which transformer layers trigger instability?

2026-12-29 · [Plans 21–21c](../plan.md#plan-21--experiment-13-which-transformer-echoes-trigger-instability-2026-12-29) · [Reproduction](04_code_and_results_guide.md#21-plan-21-transformer-instability)

**The feed-forward output projection (FC2) was the strongest early trigger.** Its echo alone caused nonfinite training loss within ten updates on seven of eight seeds. The eighth finished with 30 of 2,822 training examples correct. Every run with all echoes except FC2 also failed. Several parts of the network can independently destabilize training.

Attention showed a different effect. When the full model first dropped below 99% training accuracy, copying just its combined query, key and value (QKV) weights into the same-step control reproduced a drop below 99% on all eight seeds. The QKV echo alone produced early numerical failure on only three. A layer can be highly sensitive to updates driven by echoes elsewhere.

![Direct output change, individual echo failures and weight swaps by seed](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1010_a25_all128_s8001-4_edges_s8101-4_full0025-unit.png)

The first and last eight-column panels use seeds 8001–8004 and 8101–8104. The four-column panel uses 8201–8204. A passed solo run stayed finite and at or above 99% training accuracy throughout its window. A passed swap kept the hybrid at or above 99% at the single measured update.

## Which echoes can start a failure?

We reused [Experiment 12](17_transformer.md)'s one-layer transformer and modulo-97 addition task with 30% training data. All paths started with the same weights and moments within a seed after 1,000 warmup updates. The diagonal preconditioner stayed frozen. Histories started at zero. Turning off a site's echo removes that site's per-example correction while the optimizer continues updating every parameter. The two feed-forward sites include their biases.

For each of the four original seeds we ran all 128 subsets of the seven sites at α = 0.25. Four fresh seeds repeated the full and empty masks, seven solo runs and seven single removals. We counted the first nonfinite discounted loss before an update or ordinary training loss, weight or momentum after it. A finite accuracy collapse was recorded separately. A replicated early trigger had to fail alone within ten updates on at least three of four seeds in **each** panel.

| Echo site | First direct output change | Solo failures, original | Solo failures, fresh | Failures added in 256 pairs | Single weight swaps below 99% |
|---|---:|---:|---:|---:|---:|
| Token embedding | 0.0076% | 2/4 | 3/4 | 77 | 7/8 |
| Position embedding | 0.0006% | 0/4 | 0/4 | 5 | 6/8 |
| Attention QKV | 0.0007% | 1/4 | 2/4 | 37 | 8/8 |
| Attention output | 0.0050% | 0/4 | 0/4 | 5 | 4/8 |
| Feed-forward input (FC1) | 0.0087% | 0/4 | 0/4 | 33 | 6/8 |
| **Feed-forward output (FC2)** | **0.0522%** | **4/4** | **3/4** | **105** | **7/8** |
| Readout | 0.0111% | 0/4 | 0/4 | 13 | 4/8 |

Only FC2 met the early trigger criterion. Full EDL lost 99% accuracy on updates 1,003–1,005 and became nonfinite on 1,005–1,006. All 56 single-removal runs also failed. The empty mask, full EDL at 0.0025 and the control using unit scaling for echo histories kept perfect accuracy throughout the ten updates on all eight seeds.

**How to read the paired counts.** Each site has 64 possible subsets of the other six sites per original seed. Adding FC2 to the same subset turned 105 finite outcomes into failures. Across the four original seeds, 256/256 masks with FC2 and 151/256 without it failed. No addition prevented a numerical failure within ten updates. The 512 runs share four warmups and are highly dependent. They cannot be counted as 512 independent replications.

[Layer summary](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1010_a25_all128_s8001-4_edges_s8101-4_full0025-unit_layers.csv) · [All short runs](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1010_a25_all128_s8001-4_edges_s8101-4_full0025-unit_runs.csv) · [Raw trajectories](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1010_a25_all128_s8001-4_edges_s8101-4_full0025-unit.jsonl)

## Where does amplification appear?

1. **Frozen gradient scaling.** The first per-example gradient receives an elementwise factor from the inverse square root of the frozen second moment. FC1 had the largest effective factor on every seed, a median of 11.44 million, compared with 6.93 million for FC2. These are ratios of gradient norms after and before scaling, before the learning rate. Removing scaling from the history only avoided early failure, but also greatly reduced the correction magnitude. That control cannot separate the effect of direction from size.
2. **Direct output change.** FC2 had the largest initial relative correction on every seed. We computed the norm of the difference between discounted and ordinary module outputs divided by the ordinary output norm, using the same incoming activations. The table reports medians at update 1,002, the first forward pass with nonzero history. FC2 rose to a median 0.213% on the forward pass immediately preceding the first accuracy drop. These ratios isolate the local correction, excluding changes inherited from earlier layers. QKV includes all projected positions, including the two unused queries.
3. **Weight changes.** At the first accuracy drop, QKV had the largest norm of the preconditioned gradient difference between the two training paths on seven seeds. Median relative weight distances from the control were 35.7% for token embeddings, 30.1% for QKV and 18.3% for FC2. These distances include the accumulated effects of earlier updates.

The [weight swap replay](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1010_a25_splice128_drop99_s8001-4_8101-4.json) checked all 128 weight combinations at the first drop on each seed, with ordinary evaluation and no further training. Single transplants of token, position, QKV and FC2 weights each crossed the threshold on at least three seeds in each panel. Reverting a single site in the damaged model restored the target in **0/56** cases. A swap shows that the weights suffice to hurt accuracy in that hybrid. It does not tell us which echo originally changed those weights or guarantee future divergence.

## Which failures take longer?

After inspecting the short runs, we used four untouched seeds to follow each solo echo through the full 200-update window. The table counts updates since the freeze. Both the frozen control and full EDL at 0.0025 kept perfect training accuracy throughout.

| Active echoes at 0.25 | Seed 8201 | 8202 | 8203 | 8204 |
|---|---:|---:|---:|---:|
| All | 6 | 6 | 6 | 6 |
| FC2 | 10 | 9 | 8 | 8 |
| Token | 9 | 10 | 12 | 12 |
| QKV | 11 | 10 | 12 | 14 |
| FC1 | 14 | 14 | 11 | 12 |
| Readout | 23 | 25 | 26 | 45 |
| Position | Passed | Passed | Passed | Passed |
| Attention output | Passed | Passed | Passed | Passed |
| Position + attention output + readout | 20 | 21 | 21 | 26 |
| Position + attention output, post-hoc | 126 | Passed | Passed | Passed |

Five sites independently failed on all four longer runs. The largest set that had retained 99% on all original seeds for ten steps failed within 26 steps on all new seeds. Testing just the two surviving sites together on the same four seeds produced one delayed failure, so their joint safety remains uncertain.

The smallest sets by inclusion that failed across all original seeds were FC2, token + QKV, token + position + FC1, token + attention output + FC1, and token + FC1 + readout. All five failed within ten steps on every longer-run seed. Token + QKV failed in 6–7 steps, earlier than either site alone on every one of those seeds. Each combination includes a site that eventually failed alone.

[Full-window scores including the post-hoc pair](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_solo-0-5-10-19-25-74-81-127_full0025_s8201-4.csv) · [Raw paths](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_solo-0-5-19-25-74-81-127_full0025_s8201-4.jsonl) · [Pair](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_pair10_s8201-4.jsonl)

## Implication for EDL

Disabling FC2 alone is insufficient. A useful next test would limit the local correction relative to each layer's output, then compare it with a global discount matched for total correction size. Use fresh seeds and require both stability and a sustained generalization advantage against the frozen control. This experiment measured training stability only. It leaves generalization, efficiency and transfer to other architectures open.
