# Experiment 8 · Which part of EDL drives the learning advantage?

28 December 2026 · [Plans 16 and 16a](../plan.md) · [Trainer](../experiments/component_ablation.py) · [Analysis](../experiments/analyze_components.py) · [Data and replay](04_code_and_results_guide.md#16-plan-16-correction-components)

## Finding

**On modular addition the perpendicular correction was sufficient to recover the learning advantage.** Removing the parallel part preserved or improved performance. Keeping only the parallel part led to collapse. On early 10k MNIST, B1 saved a median of one epoch relative to the matched conventional schedule. Neither component alone reliably reproduced those image savings.

We ran 192 trajectories in 48 matched groups of four. The same eight seeds appear across the four image settings and the first addition panel. A second group of eight fresh seeds covers addition only.

![Modular addition scoring curves and individual target crossings](../results/components/v1_C-B1-P-Q_global_a25_m9_add97f20_u201-400_t4000_valhalf_s5001-5016.png)

## The modular result

The table gives the number of scoring hits, the number still passing on both delayed splits and the median update among hits. Each panel contains eight seeds. The final column includes every seed in both panels, including misses.

| Method | First panel hits / retained | Median step | Replication hits / retained | Median step | Median final test |
|---|---:|---:|---:|---:|---:|
| Conventional | 6 / 5 | 2,425 | 8 / 8 | 2,850 | 99.76% |
| B1 | 7 / 7 | 1,250 | 8 / 8 | 1,700 | 99.85% |
| Parallel only | 0 / 0 | — | 0 / 0 | — | 0.88% |
| Perpendicular only | 8 / 8 | 1,200 | 8 / 8 | 1,400 | 99.83% |

- **First panel was inconclusive by the primary rule.** B1 missed the 99% streak on seed 5001. Conventional training missed on 5002 and 5008. Perpendicular-only recovered the gain on all five eligible pairs, one pair short of the minimum sample required for a decision. The scoring cutoff is sharp. On seed 5001 B1 peaked at 1,863 of 1,882 correct, one example short of a qualifying check.
- **Replication passed.** All eight pairs qualified. Perpendicular-only recovered at least 80% of the gain and met both accuracy margins in all eight. Parallel-only recovered it in none. The median paired savings against conventional training were 1,425 updates for perpendicular-only and 1,150 for B1. Paired differences and differences between panel medians need not coincide.
- **Head to head.** Among the 15 common hits, perpendicular-only was earlier than B1 on 11 seeds and tied on four. It also hit on the one B1 miss. Across all 16 seeds its final test gap versus B1 ranged from −0.452 to +0.319 percentage points. The absence of parallel-only hits makes the four-arm interaction in updates unidentifiable on addition.

### Check against selection by the 99% cutoff

At update 1,000, median scoring accuracy for conventional / B1 / parallel / perpendicular was 0% / 94.00% / 0.88% / 97.90% in the first panel and 0% / 68.65% / 0.96% / 88.92% in replication. These comparisons include all runs.

| Secondary scoring target | Panel | Conventional median | B1 median | Parallel median | Perpendicular median | Perpendicular recoveries |
|---|---|---:|---:|---:|---:|---:|
| 90% | First | 2,275 | 1,075 | — | 950 | 8/8 |
| 90% | Replication | 2,375 | 1,300 | — | 1,125 | 8/8 |
| 95% | First | 2,350 | 1,150 | — | 1,025 | 8/8 |
| 95% | Replication | 2,525 | 1,375 | — | 1,250 | 8/8 |

### Why a better immediate loss misled us

[Experiment 7](12_alignment.md) measured one correction at a time on the B1 path. Its parallel component accounted for most of the immediate alignment benefit on addition. Repeating that component alone changed the weights and therefore all future gradients. By update 400 the first panel's parallel-only median scoring loss was 4.583, lower than B1's 5.282. Yet its median **training** accuracy had fallen to 1.73%, while perpendicular-only preserved 100% at the median. A model losing its confident wrong predictions can reduce loss on unseen examples without learning the rule.

The median parallel-only multiplier on the incoming ordinary gradient was 0.111 in the first panel and 0.105 in replication, taking medians first within each trajectory. It was negative on a median 53 and 50 of 199 nonzero proposals, respectively. Suppression and reversal are plausible contributors to collapse. We did not separately manipulate these effects. The result rules out this particular signed rescaling as a sufficient explanation. Other scalar schedules remain untested.

## MNIST

All 128 image trajectories retained their absolute scoring and test targets. Counts below show earlier / tied / later versus the matched conventional schedule. Savings are median paired updates in the order B1 / parallel / perpendicular. Each epoch contains 20 updates.

| Images and window | B1 | Parallel | Perpendicular | Savings | Parallel / perpendicular recoveries |
|---|---:|---:|---:|---:|---:|
| 1k early | 4 / 4 / 0 | 1 / 3 / 4 | 4 / 4 / 0 | 10 / −10 / 10 | 1 of 4 / 2 of 4 |
| 1k direct | 0 / 7 / 1 | 0 / 5 / 3 | 0 / 7 / 1 | 0 / 0 / 0 | No qualifying pairs |
| 10k early | 6 / 2 / 0 | 5 / 3 / 0 | 4 / 4 / 0 | 20 / 20 / 10 | 4 of 6 / 3 of 6 |
| 10k direct | 2 / 4 / 2 | 1 / 6 / 1 | 2 / 5 / 1 | 0 / 0 / 0 | 0 of 2 / 2 of 2 |

Only early 10k met the six-pair prerequisite. Even there, neither component reached the required five recoveries. Median final test accuracies were 97.17% conventional, 97.20% B1, 97.20% parallel and 97.185% perpendicular. The median interaction, joint savings minus the sum of isolated savings, was 10 updates for 1k early and zero in the other three settings. These coarse checkpoints and mixed effects do not establish synergy.

**Implication for efficiency.** The perpendicular-only experiment still computes both gradients and maintains B1 history. Its lower update count gives a reason to benchmark an efficient implementation, with time and work measured against the fastest eligible controls. A useful next mechanism control is to match the size of the perpendicular perturbation with a random orthogonal vector. That would test whether the echo supplies a specific useful direction or whether perturbation alone explains the effect.

## How the intervention works

At a given weight vector and training batch let $g$ be the ordinary gradient, $e$ the one-block EDL proposal and $d=e-g$ the echo correction. Across **all** parameters, including embeddings and biases, compute

$$
\beta=\frac{g^\top d}{g^\top g},\qquad
P=\beta g,\qquad Q=d-P.
$$

When $g=0$ we take $P=0$. Otherwise $g^\top Q=0$ up to floating-point rounding. Each trajectory uses one rule throughout the intervention.

| Arm | Gradient entering momentum | What changes |
|---|---|---|
| Conventional | $g$ | No echo |
| One-block EDL (B1) | $g+P+Q$ | Both components |
| Parallel only | $(1+\beta)g$ | Signed scaling of the ordinary gradient |
| Perpendicular only | $g+Q$ | Preserves the projection onto $g$ while adding an orthogonal vector |

Q can increase the gradient norm as well as change its direction. The orthogonality constraint applies to the current gradient before momentum and weight decay. The resulting optimizer displacement need not be orthogonal to any earlier update. No coefficient is clipped. A value below −1 reverses the current gradient input to momentum.

**How history is handled matters.** On each ablated path we compute ordinary and B1 proposals at identical current weights, batch and incoming velocity. We difference the proposed velocities to obtain $d$ and subtract the incoming momentum contribution from the ordinary velocity to obtain $g$. We replace the proposed optimizer state and step with the chosen component. Each model independently updates its own per-example B1 history once using its own B1 proposal. This keeps the proposal rule fixed while isolating the aggregate update. The history in the two ablations therefore records proposed per-example influence. It does not exactly attribute the projected displacement back to each example. Neither intervention reads a validation gradient or copies later states from the complete B1 run.

## Protocol

- The main panel uses seeds 5001–5008 for addition and four MNIST conditions. A second addition panel uses seeds 5009–5016. We added it after observing the first three addition outcomes, before running any of those eight new seeds. The panels have separate decisions. MNIST reuses the same seeds across settings.
- Each group shares initialization, data, order, plain prefix and incoming momentum. All arms use α = 0.25 for any echo calculation and momentum 0.9. Ordinary training and the smoothed tail are identical in schedule. The control is the matched loss switch from [Experiment 7](12_alignment.md). It isolates the contribution of the echoes.
- Addition uses an embedding MLP trained on 20% of ordered input pairs modulo 97 in full batches. Intervention updates 201–400 use learning rate 1 and decay 0.02. Afterwards the learning rate is 2, decay 0.01 and label smoothing 0.3 through update 4,000.
- MNIST uses a 784–512–512–10 MLP, 20 shuffled batches per epoch and 50 epochs. For 1k and 10k images the batch sizes are 50 and 500, learning rates 0.03 and 0.10. Decay is 0.0005. Early means updates 41–160, direct means 201–400. Smoothing is 0.1 after switch-off.
- We score on the same portion of each fresh split as Experiment 7, the second half of validation. There are 1,882 scoring and 3,764 test pairs for addition, 5,000 scoring and 10,000 test images for MNIST. Three successive checks at 99% on addition, 89% on 1k or 96% on 10k define a hit. Checks occur every 50 or 20 updates respectively. Retention requires both scoring and test accuracy at target 200 updates or five epochs later. Each model is also tested at the fixed horizon. Test results never choose the hit.
- For the primary test, both B1 and conventional must hit, with B1 earlier and retained. At least six of eight such pairs are required. A component must recover at least 80% of the B1 saving on at least 75% of those pairs. Each recovery must retain the target on both delayed splits and stay within 0.5 percentage points or better of B1 on delayed and final test accuracy. A missing component hit fails recovery. Missing conventional or B1 hits are reported separately. No time is assigned to misses.
- The secondary 90% and 95% addition checks use the same scoring curves, three checks, delayed scoring retention and final accuracy margin, without new test measurements at those earlier thresholds. We added these checks after the initial misses. The primary 99% rule is unchanged.
- [CPU tests](../experiments/test_components.py) compare the ablated updates against independent autograd gradients and native proposals over repeated visits in both trainers. The CUDA run uses deterministic accumulation. The analysis checks shared prefixes, delayed observations, finite checkpoints, the projection residual and whether the first visit produced zero correction. Two CUDA jobs overlapped during replication. No time, memory or arithmetic savings are inferred from these runs.
