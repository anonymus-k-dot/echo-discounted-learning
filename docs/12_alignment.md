# Experiment 7 · When does EDL improve the direction of learning?

28 December 2026 · [Plan 15](../plan.md) · [Training](../experiments/gradient_alignment.py) · [Analysis](../experiments/analyze_alignment.py) · [Evidence and replay](04_code_and_results_guide.md#15-plan-15-validation-gradient-alignment)

## Finding

**EDL helped most where fitting the training set was working against generalization.** At update 200, every modular addition model classified every training pair correctly and every example in the separate scoring split incorrectly. The ordinary training gradient was strongly opposed to the validation gradient. Discounting each example's own past influence weakened this conflict. On MNIST the ordinary minibatch gradient was already useful on average. EDL often improved the very next loss, yet turned the gradient slightly away from the validation direction.

This supports the planned immediate-loss hypothesis in these settings. It also suggests a more specific test. Could changing the strength of the ordinary gradient explain much of the benefit, or do the example-specific changes in direction matter over many steps?

![Gradient alignment, the progression of the correction and independent accuracy](../results/alignment/v1_B1-paired_a25_m9_add97f20_u201-400_t4000_mnist1k-10k_u41-160_201-400_e50_valhalf_s4001-4008.png)

## What changed at the same weights?

Each row summarizes eight fresh seeds. Each entry is a median of within-seed means across updates with nonzero history. The three cosines compare ordinary gradient $g$, correction $d$ and corrected gradient $g+d$ separately with the same independent validation gradient $h$. A positive value means that subtracting a small multiple of that vector lowers held-out cross-entropy to first order. The last column counts seeds where adding the correction improved the cosine of the whole gradient.

| Setting | Plain | Correction | Corrected | Paired change | Improved |
|---|---:|---:|---:|---:|---:|
| Addition | −0.614 | +0.369 | −0.274 | +0.340 | 8/8 |
| MNIST 1k early | +0.305 | +0.160 | +0.290 | −0.022 | 0/8 |
| MNIST 1k direct | +0.102 | +0.057 | +0.082 | −0.020 | 0/8 |
| MNIST 10k early | +0.416 | +0.129 | +0.386 | −0.028 | 0/8 |
| MNIST 10k direct | +0.256 | +0.127 | +0.200 | −0.057 | 0/8 |

**On addition the corrected gradient still had negative mean cosine.** The correction counteracted some of the conflict. A comparison of complete proposed optimizer steps also includes momentum, weight decay and finite-step curvature. It answers a different question from the cosine of the instantaneous gradient.

| Setting | Mean ratio of correction to plain norm | Predicted extra loss reduction | Measured extra loss reduction | Steps helped |
|---|---:|---:|---:|---:|
| Addition | 1.130 | 0.024837 | 0.024977 | 92.2% |
| 1k early | 0.499 | 0.000452 | 0.000356 | 77.5% |
| 1k direct | 2.040 | 0.000111 | 0.000085 | 61.9% |
| 10k early | 0.297 | 0.000173 | 0.000097 | 68.5% |
| 10k direct | 1.548 | 0.000392 | 0.000301 | 78.6% |

The primary rule passed. All eight addition seeds had positive mean correction cosine and positive mean realized gain, exceeding the required seven. Both addition medians exceeded each of the four image medians. All image seeds were also positive on these two metrics. **Positive local gain alone cannot identify a task that trains faster.** Absolute loss changes depend on step size, batch size, loss scale and class count. Compare directions alongside actual learning curves.

For example, on early 10k the ordinary alternative reduced probe loss by 0.001207 per update and EDL by 0.001310, despite slightly worse directional alignment. On addition the ordinary alternative increased it by 0.014874 and EDL decreased it by 0.009257. These are separately aggregated medians. The alternative starts anew from the live EDL model at every update. Summing such comparisons would not give the effect of a full training run.

## How the effect developed

The table splits eligible updates into consecutive quarters. The first active visit has no history. For addition the four intervals are updates 202–250, 251–300, 301–350 and 351–400. MNIST begins contributing at update 61 or 221 because an entire epoch passes before any image returns.

| Correction cosine | First | Second | Third | Last |
|---|---:|---:|---:|---:|
| Addition | 0.253 | 0.608 | 0.519 | 0.104 |
| 1k early | 0.153 | 0.152 | 0.147 | 0.152 |
| 1k direct | 0.035 | 0.046 | 0.037 | 0.070 |
| 10k early | 0.102 | 0.114 | 0.146 | 0.141 |
| 10k direct | 0.088 | 0.112 | 0.143 | 0.147 |

The conflict on addition was present before EDL began. To check that the comparison did not simply reflect noisier image minibatches, we also computed ordinary **full-training** gradients at checkpoints on both trajectories. The entries below give B1 / control alignment with the probe gradient. “Later” is one window length after switch-off. At switch-off the gradient shown is the ordinary one at the resulting weights.

| Setting | Just before | Switch-off | Later | End |
|---|---:|---:|---:|---:|
| Addition | −0.477 / −0.477 | −0.432 / −0.486 | +0.006 / −0.519 | +0.611 / +0.590 |
| 1k early | +0.972 / +0.972 | +0.590 / +0.492 | +0.806 / +0.799 | +0.835 / +0.822 |
| 1k direct | +0.214 / +0.214 | +0.367 / −0.172 | +0.808 / +0.818 | +0.826 / +0.818 |
| 10k early | +0.891 / +0.891 | +0.718 / +0.643 | +0.952 / +0.946 | +0.960 / +0.956 |
| 10k direct | +0.501 / +0.501 | +0.453 / +0.075 | +0.955 / +0.948 | +0.960 / +0.956 |

At update 1,000, long after echoes ended, ordinary training and validation gradients on addition aligned at +0.457 on the EDL path versus −0.337 on the control. The image comparison is more nuanced. Even where EDL slightly weakened instantaneous direction, its trajectory could end the window with better full-training alignment. The 1k direct control even entered a period of conflict late in training, after many runs had reached the target.

## Did independent accuracy follow?

This comparison uses two separately trained paths. The control has the same optimizer, loss switch, initialization and batch order, with echoes disabled. Targets require three successive checks on the scoring split. Gains are paired medians. A positive gain favors EDL.

| Setting | Target | Earlier / tied / later / neither | Median updates saved on common hits | Accuracy gain at switch-off (pp) | Final gain (pp) |
|---|---:|---:|---:|---:|---:|
| Addition | 99% | 8 / 0 / 0 / 0 | 1,200 | +0.133 | +0.027 |
| 1k early | 89% | 2 / 6 / 0 / 0 | 0 | +0.18 | −0.01 |
| 1k direct | 89% | 0 / 7 / 1 / 0 | 0 | −0.30 | −0.01 |
| 10k early | 96% | 3 / 4 / 1 / 0 | 0 | +0.26 | +0.04 |
| 10k direct | 96% | 4 / 3 / 1 / 0 | 10 | −0.06 | +0.10 |

The 10-update median is the midpoint of a tie and a 20-update saving. The image checks resolve whole epochs only.

On addition, seven controls reached target. Seed 4002 remained below the sustained criterion at the 4,000-update limit and is counted as an EDL-only success, with no invented time to target. On the seven common passes EDL saved 950–1,300 updates. At switch-off the scoring loss was already 1.899 lower even though median scoring accuracy was still only 0.133%. The accuracy benefit developed after the intervention. The four image settings share eight seeds and two windows per size. These are repeated conditions, not 32 independent replications.

## Direction versus size · exploratory

After seeing the first addition run we added a decomposition. Write the correction as a component along the plain gradient and a perpendicular residual. Their respective contributions to correction cosine are $\cos(d,g)\cos(g,h)$ and $\cos(d,h)-\cos(d,g)\cos(g,h)$.

| Setting | Along plain gradient | Perpendicular |
|---|---:|---:|
| Addition | +0.331 | +0.038 |
| 1k early | +0.192 | −0.036 |
| 1k direct | +0.076 | −0.016 |
| 10k early | +0.223 | −0.093 |
| 10k direct | +0.154 | −0.031 |

Most of the local alignment gain on addition came from pushing back along the ordinary gradient. The perpendicular component also helped on all eight addition seeds. On images the component along the ordinary gradient helped, while the perpendicular component detracted in the median. This explains how an extra step along an already useful direction can reduce loss even as its overall direction becomes less efficient. These projections do not establish which component causes later acceleration.

To reconstruct the projection, let $r=\|d\|/\|g\|$ and let $c_g,c_d,c_e$ denote the three recorded cosines with $h$. Then $\|g+d\|/\|g\|=(c_g+r c_d)/c_e$ and the law of cosines gives $\cos(d,g)=[((c_g+r c_d)/c_e)^2-1-r^2]/(2r)$. We omitted three 1k direct updates with $r|c_e|<10^{-4}$ from this decomposition alone to avoid unstable division. The primary results include them.

## Protocol and limits

- Eight fresh seeds 4001–4008, five settings, 40 pairs. We reused [Experiment 4](09_repeat.md) and [Experiment 5](10_image_b1.md) with B1, α = 0.25 and momentum 0.9. Addition uses 20% of pairs modulo 97, full batches, updates 201–400 and a smoothed tail through update 4,000. MNIST uses 20 shuffled batches per epoch and 50 epochs. Early means updates 41–160, direct means 201–400. Smoothing begins immediately after the intervention in both arms.
- Within each seed, the existing shuffled validation set was divided equally into a fixed gradient probe and a disjoint scoring split, each with 1,882 pairs or 5,000 images. The test sets were never scored. No probe enters training or determines the schedule. Validation gradients use unsmoothed cross-entropy at ordinary, shared weights. The split is fixed across updates, so repeated gradients are dependent.
- At each of 6,720 active updates we duplicated the live weights and incoming velocity, applied plain SGD to the copy and B1 to the live model. With identical incoming velocity $v$, $g=v_{\rm plain}-0.9v$ and $d=v_{\rm B1}-v_{\rm plain}$. The predicted advantage is $\eta h^\top d$. The measured advantage is the plain next loss minus the B1 next loss on the same probe examples. CUDA deterministic accumulation kept both branches identical on the first visit. There were 6,072 nonzero corrections. Outside the window there is no correction direction to measure. Checkpoints every 50 or 20 updates cover the full run, including initialization.
- The addition task uses a finite table with a complementary split and shared embeddings. MNIST differs in architecture, batch regime, learning rate and data. The study shows a local effect and a matching pattern in learning curves. It cannot isolate which task property creates the conflict or establish a general rule for images. These instrumented runs do not measure training speed or replace the original accuracy retention tests.
- **Next experiment.** Compare B1 against a scalar adjustment of the plain gradient and a perpendicular-only correction, with identical optimizer and loss schedules. Derive choices using training gradients alone. Check on fresh seeds whether the directional component is needed for the delayed gain before designing a cheaper training rule.
