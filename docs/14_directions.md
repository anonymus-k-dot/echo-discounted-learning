# Experiment 9 · Does EDL find a useful direction?

29 December 2026 · [Plan 17](../plan.md#plan-17--experiment-9-does-the-direction-matter-2026-12-29) · [Training](../experiments/direction_controls.py) · [Analysis](../experiments/analyze_directions.py) · [Data and replay](04_code_and_results_guide.md#17-plan-17-direction-controls)

## Modular addition

**The direction mattered on this task.** Perpendicular-only EDL passed the joint rule on **16 of 16 fresh seeds**, above the required 12. It reached sustained 99% earlier than conventional training, a random perpendicular correction of the same length and a conventional gradient scaled to the same total length. It retained 99% on both delayed splits and met all three final accuracy margins every time.

![Median scoring curves and cumulative 99% crossings on modular addition](../results/directions/v1_C-B1-Q-R-M_global_a25_m9_add97f20_u201-400_t4000_s6001-6016_mnist1k-10k_u41-160_201-400_e50_s6001-6008_valhalf.png)

| Method | Hits / retained out of 16 | Median updates to hit | Median scoring accuracy at 1,000 | Median final test |
|---|---:|---:|---:|---:|
| Conventional | 16 / 15 | 2,650 | 0.00% | 99.83% |
| One-block EDL | 16 / 14 | 1,350 | 90.99% | 99.97% |
| Perpendicular-only EDL | 16 / 16 | **1,225** | **98.33%** | 99.97% |
| Random perpendicular | 14 / 14 | 2,600 | 0.00% | 99.92% |
| Matched conventional gradient | 15 / 15 | 2,500 | 0.00% | 99.81% |

Update medians use hits only. Both accuracy columns include all seeds. The median of the within-seed update savings can differ from the difference of the two medians.

| Comparator | Common hits | Perpendicular-only earlier / tied / later | Median paired updates saved | Median paired fraction saved |
|---|---:|---:|---:|---:|
| Conventional | 16 | 16 / 0 / 0 | 1,525 | 55.57% |
| One-block EDL | 16 | 12 / 2 / 2 | 150 | 10.53% |
| Random perpendicular | 14 | 14 / 0 / 0 | 1,350 | 52.36% |
| Matched conventional gradient | 15 | 15 / 0 / 0 | 1,200 | 51.06% |

- **Misses and retention.** The random control missed on 6010 and 6013. The matched gradient missed on 6010. Conventional training first hit at the horizon on 6014, too late to check retention. One-block EDL passed delayed scoring but fell below 99% on delayed test for 6011 and 6014. Perpendicular-only EDL was slower than one-block EDL on 6005 and 6006 and tied it on 6009 and 6016.
- **Sensitivity.** All arms reached both lower milestones on all seeds. Perpendicular-only EDL still won jointly on 16/16 at both 90% and 95%. Its median paired savings against random perpendicular were 1,275 and 1,325 updates respectively. Against the matched gradient they were 1,100 and 1,175. The advantage does not depend on the few 99% misses.

## MNIST

**No image setting met the six-win threshold.** All 160 image trajectories hit their scoring target. The median paired saving for perpendicular-only EDL was zero updates against every other method in each setting. Checks are one epoch apart, so smaller differences in crossing time are unresolved.

| Images and window | Conventional | One-block | Perpendicular | Random | Matched | Joint wins |
|---|---:|---:|---:|---:|---:|---:|
| 1k early | 230 | 220 | 200 | 230 | 230 | 3/8 |
| 1k direct | 230 | 230 | 230 | 230 | 230 | 0/8 |
| 10k early | 280 | 270 | 270 | 280 | 280 | 3/8 |
| 10k direct | 480 | 480 | 480 | 480 | 480 | 1/8 |

The five method columns give median updates to the scoring target. On 1k early, for example, perpendicular-only was earlier than conventional on three seeds and tied on five. The 30-update difference between their medians overstates the typical paired effect.

| Median final test | Conventional | One-block | Perpendicular | Random | Matched |
|---|---:|---:|---:|---:|---:|
| 1k early | 91.810% | 91.850% | 91.840% | 91.810% | 91.810% |
| 1k direct | 91.645% | 91.645% | 91.650% | 91.685% | 91.635% |
| 10k early | 97.195% | 97.280% | 97.290% | 97.215% | 97.205% |
| 10k direct | 97.170% | 97.225% | 97.210% | 97.165% | 97.220% |

All early-window runs retained the target. On 1k direct, four seeds had already hit by the end of the first pass through the window, before any nonzero correction. The other four also tied across methods. Only perpendicular-only missed retention, on 6001 and 6002. On 10k direct all methods missed retention on 6005, and random also missed on 6008.

## Interpretation and checks

The addition result rules out two simple explanations for the full gain in this setup. Neither independent random perpendicular noise of equal length nor replaying the total gradient length along the ordinary gradient reproduced it. The controls leave several explanations open. For example, EDL may concentrate the correction in particular layers or keep pushing in related directions over many batches. An independent global Gaussian does not preserve either property.

The intervention itself had different relative sizes across tasks. The median ratio of perpendicular correction length to ordinary gradient length was 1.99 on addition, 0.28 and 0.64 on 1k early and direct, and 0.22 and 0.86 on 10k early and direct. These are medians across seeds of within-seed medians over nonzero corrections. The task comparison cannot separate correction strength from data, architecture or schedule effects.

All 240 trajectories finished with finite checkpoints. The [analysis](../experiments/analyze_directions.py) verified common prefixes and zero corrections on first visits. Maximum relative errors in matching the random correction and conventional gradient lengths were below $1.66\times10^{-7}$ and $2.10\times10^{-7}$ respectively. The largest absolute cosine with the local ordinary gradient was below $4.25\times10^{-7}$ for the EDL perpendicular component and $1.57\times10^{-9}$ for the random component. The scaled gradient cosine stayed within $3.58\times10^{-7}$ of one.

## What was matched

[Experiment 8](13_components.md) showed that the part of the echo correction perpendicular to the ordinary gradient was sufficient for early generalization on modular addition. Adding a perpendicular vector also increases the gradient length. Two controls separate the effect of adding a random vector from the effect of changing only the length.

Write $g$ for an arm's own ordinary gradient, $e$ for the one-block proposal at the same weights and $d=e-g$. Project globally over every parameter, including the tied embedding and biases. On the perpendicular-only trajectory compute

$$
q=d-\frac{g^\top d}{g^\top g}g,\qquad a_t=\|q\|_2,\qquad b_t=\|g+q\|_2.
$$

The two controls replay scalars from the **same seed, batch and update**. Each follows its own weights and momentum after the shared prefix. For random noise draw a fresh standard Gaussian vector at every step, project out its component along the random arm's current gradient and normalize the residual to a unit vector $u_t$.

| Method | Input to momentum during the intervention | Purpose |
|---|---|---|
| Conventional | $g$ | Matched training and loss schedule |
| One-block EDL (B1) | $e$ | Original EDL reference |
| Perpendicular-only EDL (Q) | $g+q$ | Test the directional component |
| Random perpendicular (R) | $g+a_t u_t$ | Match the added correction length |
| Matched conventional gradient (M) | $b_t g/\|g\|_2$ | Match the full corrected gradient length and keep the ordinary direction |

The distinction matters once the trajectories separate. R's total gradient length can differ from Q's because their ordinary gradients differ. M's scalar can increase or decrease its own gradient. Momentum and weight decay act after the intervention, so actual parameter displacements can differ. R and M use no echo history of their own. They require the reference run to supply their scalar sequences. No validation or test labels enter these sequences.

As in Experiment 8, the Q arm advances its own B1 proposal history once per step, then replaces the aggregate velocity and weights with those implied by the projected correction. It does not redistribute the projection among examples. Computing both proposals costs extra work. These comparisons measure learning in optimizer updates.

## Protocol

- **Pairing.** Fresh seeds 6001–6016 for addition. The four MNIST settings share seeds 6001–6008 and the standard test set. Each group shares initial weights, data, order, plain prefix and incoming velocity. Momentum is 0.9 and echo discount is 0.25. Random draws use a separate CUDA generator seeded with 1,000,000 plus the run seed. Each seed has one random trajectory per setting.
- **Addition.** Train a shared-embedding MLP on 1,881 ordered pairs modulo 97 in full batches. The window covers updates 201–400 at learning rate 1 and weight decay 0.02. All methods switch to learning rate 2, decay 0.01 and smoothing 0.3 through update 4,000. Score on 1,882 pairs and test on 3,764 disjoint pairs.
- **MNIST.** Use the same 784–512–512–10 network and balanced training subsets as [Experiment 8](13_components.md#protocol). Each of 50 epochs has 20 batches. Learning rates are 0.03 on 1k images and 0.10 on 10k, with decay 0.0005. The early window covers updates 41–160 and the direct window 201–400. Smoothing becomes 0.1 after the window. Score on 5,000 images and test on 10,000.
- **Hit and retention.** A hit occurs on the third consecutive scoring check at or above target. Check every 50 updates on addition at 99% and every 20 on MNIST at 89% for 1k or 96% for 10k. Retention requires both scoring and test accuracy at target 200 updates later on addition or 100 later on MNIST. Test accuracy is also recorded at the fixed horizon.
- **Decision.** Q must hit strictly earlier than conventional training, R and M on the same seed. It must retain the target and finish no more than 0.5 percentage points below each of those controls on test accuracy. B1 is a separate reference. A finite miss loses to a retained hit. Ties and numerical failures cannot earn a win. Require 12 of 16 joint wins on addition. Apply the 6 of 8 rule descriptively in each MNIST setting. This is a prespecified consistency threshold, not a statistical significance test.
- **Sensitivity.** At 90% and 95% on addition use the same scoring curves, streak rule, delayed scoring and final test margin. No new test checkpoints are selected at those thresholds.
