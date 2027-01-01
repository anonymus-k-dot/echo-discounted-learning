# 03 — Echo-discounted learning (EDL): what was found

EDL is the final form of the mechanism called LOOP in docs 01–02. This document states it, the evidence for it, and its limits.

- §1–§7 were written on 2026-10-22.
- §8 (generality results) and §9 (corrections, and results that were recorded but not yet reported) were added on 2026-11-28. They were compiled from the saved files in `results/`; nothing was re-run.

## 1. The principle

In multi-epoch training, the gradient of example i is computed by a network whose parameters already contain i's own past influence (its "echo"). Once i has been fitted by i-specific changes, its loss is small and its learning signal fades, though nothing that predicts i from the *other* examples has been learned.

EDL computes each example's learning signal at the point where a fraction α of its own echo is removed:

  g̃_i = ∇ℓ_i(θ − α·u_i),   u_i ← (1 − ηλ)·u_i − (η/(1−μ))·g̃_i/B   (for i in the batch)

- u_i is the exact first-order cumulative displacement of θ caused by i's gradients, under SGD with heavy-ball momentum μ and decoupled weight decay λ.
- The step itself is ordinary: θ follows SGD on mean_i g̃_i.

**Credit is reassigned, not rescaled.** An example teaches the network only what the rest of the network does not already explain about it. It never teaches by confirming its own memorization.

## 2. Theory

**Exact kernel-regime dynamics.** With linearized f, squared loss, gradient flow and kernel K, let z̃ be the predictions at the discounted points and D = diag(K). Then

  dz̃/dt = −η (K − αD)(z̃ − y),   ż = −η K (z̃ − y).

EDL is therefore gradient descent whose tangent kernel has its **diagonal (self-influence) reduced by α**.

**Spectral reading.** Take the normalized kernel C = D^{-1/2} K D^{-1/2}.
- A mode with eigenvalue λ is learned at rate ∝ (λ − α).
- Self-dominated modes (example-specific, small λ) are slowed or reversed.
- Shared structure (large λ) is barely affected.

**Stability.** K − αD ⪰ 0 ⟺ α ≤ λ_min(C), with a margin from weight decay.
- Measured: λ_min(C) ≈ 0.40–0.45 during memorization (`results/a1/`).
- Observed: α ≤ 0.35 stable, α ≥ 0.5 unstable (doc 01 §7.4).
- λ_min drops to about 0.015 once the network generalizes, which explains the slow late windup at fixed α.

**Interpretation that matches the probes.** α is the fraction of the naive path-integrated self-contribution that is *really* example-specific. At α ≈ 0.25 the discounted point is "test-like":
- under ordinary SGD, accuracy at θ − 0.25·u_i equals true test accuracy at the transition (0.68 vs 0.683, step 1000);
- at α = 1 it is badly pessimistic (0.09 when test = 1.0), because the rest of training would have compensated (§7.3 of doc 01).

EDL's update is then approximately the gradient of a *held-out* loss, computed from training data alone.

## 3. Main result (pre-registered, fresh seeds; doc 02)

Setup: modular addition (p = 97); ReLU MLP with a shared embedding; full batch. EDL is frozen at α = 0.25, lr 1.0, wd 0.02, with 6k steps. The baselines were selected on the development seed from 30+ configurations and get 30k steps.

| Train fraction | Metric | EDL | SGD + label smoothing (strongest baseline) | Plain SGD | AdamW | Identity control |
|---|---|---|---|---|---|---|
| 30% | steps to test ≥ 99% | **400** (4/4 seeds) | 500–700 | 700–1,100 | 8,600 (dev) | — |
| 20% | steps to test ≥ 99% | **600–800** | 2,000–2,700 | ∞ on 3/4 seeds | ∞ (dev) | final 0.73–0.97 |
| 15% | steps to test ≥ 90% | **2,000–2,200** | ≥ 12,600 (∞ on 3/4) | ∞ | ∞ | — |
| 15% | final test | **0.922–0.973** | 0.685–0.932 (5× steps) | 0.00–0.03 | 0.00 | **0.000** |
| 10% | — | fails (dev) | — | fails | fails | — |

All six pre-registered criteria pass on 4/4 seeds.

## 4. Mechanism evidence

1. **Identity.** Subtracting a *random other* example's echo of the same size gives no gain. At 30% train (dev) it reaches 99% at 1,700 steps, against 1,600 for SGD. At 15% it gives 0.000 on all seeds. The gain needs the example's own contribution.
2. **Parameter space, not logits.** The function-space approximation keeps per-example logit offsets that integrate the discounted residual, with a constant self-kernel. It is weaker: best 800 steps at 30% vs 400, and at most 0.73 at 15% vs 0.94–0.97. So removing the echo from the *parameters*, i.e. from the features and embedding rows at which the gradient is computed, matters. EDL is not "integral target control".
3. **Not a non-vanishing residual.** Label smoothing also keeps the residual alive. It explains part of the data-efficiency gain over plain SGD but is 3–6× slower than EDL. Combining the two gives no synergy (0.90–0.94 at 15% vs EDL's 0.98).
4. **The update points at the test loss earlier.** Oracle probe, analysis only (cosine between the step's mean gradient and the test-loss gradient, 15% train):
   - plain SGD: −0.65 throughout (it actively hurts test loss once memorized);
   - label smoothing: turns positive at about step 5,600;
   - EDL: turns positive at about step 1,600 and settles near +0.4.
5. **Stability boundary predicted by the spectrum.** See §2.

## 5. Where EDL fails or does not apply (all measured)

| Setting | Outcome | Reading |
|---|---|---|
| Adam / AdamW | diverges (loss 1e16) | Linear attribution of Adam's normalized step inflates echoes, because Adam's preconditioner comes from the *mean* gradient, whose components cancel across examples. EDL needs an optimizer that is linear in the gradient. |
| MNIST, 1k examples, clean (factored MLP) | no gain (0.900 vs 0.900); unstable at α ≥ 0.25 late in training | Generalization does not lag memorization here, so there is no gap for the held-out signal to close. |
| MNIST, 1k examples, 40% label noise | **harmful**: final 0.46–0.51 vs 0.65 (best epoch slightly higher) | Predicted by §2: labels the others cannot explain have a persistent discounted residual, so EDL keeps pushing them into memory (windup). |
| 10% train, modular addition | fails, like every baseline | — |
| Untied first layer (factored implementation) | works at α = 0.1 (99% at 700); unstable at 0.25. Plain SGD in the same factored trainer did not reach 99% within 3k steps. In the exact trainer, plain SGD reached 99% at 1,100 (corrected 2026-11-28; §8.2, §9) | The stability bound depends on the parameterization; α must follow λ_min (§8.2). Whether the α = 0.25 failure comes from the factored approximation is untested. |

## 6. Novelty assessment (searches 2026-10-22; see doc 00 §5)

> **Update, 2026-12-30.** The historical assessment below is superseded by the [literature review](21_novelty.md) and [search record](21_search_record.md). Individual weight perturbations, temporal reuse of perturbed gradients, fractional removal and orthogonal decomposition all have precedents. See §1 of the review for the exact descent–ascent interpretation and §4 for the scope of the kernel result.

- **Training-data attribution** (influence functions, TracIn, TRAK, SOURCE, influence imprints) stores or estimates per-example contributions *after* training, for analysis. None uses them to move the point where a training gradient is evaluated.
- **MAT** (Bayat et al., ICLR 2025) uses predictions from separately trained held-out models to shift logits. EDL uses no extra model and changes the gradient's evaluation point.
- **AND-mask and GAF** filter gradients by agreement. **SAGA** stores per-example gradients for variance reduction. **SAM** and random weight perturbation evaluate gradients at adversarial or random points. EDL evaluates at a deterministic, example-specific "un-learned" point.
- **Grokking accelerators** (weight decay, Grokfast, ⊥Grad, egalitarian GD / Muon-style, GrokAlign, NeuralGrok) act on the aggregate gradient or the weights. None is example-specific.
- In kernel terms, EDL learns with kernel K − αD (a *negative* diagonal adjustment). Ridge regularization adds a diagonal; jackknife and PRESS use leave-one-out residuals only for model selection.

**No prior method found does what EDL does.** This is evidence from searching, not proof.

## 7. Honest scope

EDL is a new credit-assignment rule with a clear theory and a reproducible, controlled gain in one important regime: memorization that precedes generalization (grokking). It has not been shown to help ordinary supervised learning. It is harmful with label noise, and it needs a linear optimizer.

---

## 8. Generality results (added 2026-11-28)

Sections 8.1–8.7 cover runs made on 2026-10-22, after the confirmatory test, and stopped partway through. **Those runs use development seed 0 only.** Thresholds count the first logged checkpoint at or above the threshold. Status of each item: `plan.md`, Plan 5.

### 8.1 Other operations

The original development table below is preserved. See [§8.19](#819-modular-operation-replication-2026-12-29) for the four-seed replication with matched evaluation cadence and a separate retention test.

Same model and EDL settings as §3 (α = 0.25, lr 1.0, wd 0.02). Steps to test ≥ 99%:

| Operation | Train fraction | EDL | SGD + LS (lr 2.0, wd 0.01, ls 0.3) | Plain SGD (lr 2.0, wd 0.01) |
|---|---|---|---|---|
| a − b | 30% | 400 | 600 | 700 |
| a − b | 20% | 600 | 2,200 | never (final 0.955) |
| a · b | 30% | 600 | 700 | 800 |
| a · b | 20% | 600 | 2,200 | 3,300 |
| a² + b² | 30% | 400 | 400 | 800 |
| a² + b² | 20% | 600 | 1,200 | never (final 0.973) |

Files: `results/e1/sgd_loo_{sub,mul,x2y2}_*_gen.json`, `results/base_gen.jsonl`, `results/e1_gen.log`.

### 8.2 The α threshold across architectures, and the untied MLP

`experiments/a2_lambda_init.py` measured λ_min(C₀) of the normalized per-example loss-gradient Gram matrix at initialization (`results/a2/lambda_init.json`):

| Model | λ_min(C₀) | 0.6·λ_min | Observed |
|---|---|---|---|
| Tied MLP (main task), 30% train | 0.409 | 0.245 | α = 0.25 works; 0.5 unstable |
| Tied MLP, 20% / 15% train | 0.443 / 0.480 | 0.27 / 0.29 | α = 0.25 works |
| Untied-embedding MLP | 0.411 | 0.246 | factored trainer: α = 0.1 works, α = 0.25 fails |
| MNIST MLP 784-512-512-10, 1k examples | 0.043 | 0.026 | α ≥ 0.25 degraded late; α = 0.1 gave no gain (§8.3) |
| One-layer transformer, d = 128 / 64 | −1.5e-6 / −7.0e-6 (numerically zero) | — | No EDL in the original campaign. See §8.20 for d = 128. |

**Hypothesis, not established:** "α ≈ 0.6·λ_min(C₀)" as a tuning-free rule.
- It fits the tied MLP and is consistent with the MNIST null result.
- It fails for the untied MLP in the factored trainer.

**Untied MLP, factored trainer** (`experiments/e3_loop_mlp_modular.py`, one-hot inputs, 30% train, lr 1.0, wd 0.02; `results/e3/`):

| Run | Steps to 99% test | Final test |
|---|---|---|
| EDL α = 0.02 (2k steps) | never | 0.918 |
| EDL α = 0.1 (2k steps) | 700 | 1.000 |
| EDL α = 0.25 (3k steps) | never | 0.012 |
| Plain SGD, lr 1.0 (3k steps) | never (90% at 1,000) | 0.977 |
| Plain SGD, lr 0.03 / 0.1 / 0.3 (3k steps) | never | 0.000 |

**Untied MLP, exact trainer** (`experiments/e5_edl_echo.py --arch untied`, 3k steps; `results/e5/untied_*_exact.json`):

| Run | Steps to 99% test | Final test |
|---|---|---|
| EDL α = 0.1 | 700 | 0.9995 |
| Plain SGD (α = 0) | 1,100 | 0.996 |
| **EDL α = 0.25** | **killed when work stopped; no result** | — |

The missing exact α = 0.25 run is the one that would show whether the factored failure came from the approximation or from the theory (`plan.md`, open item 1).

### 8.3 MNIST, 1,000 training examples

Factored trainer, MLP 784-512-512-10, SGD lr 0.03, wd 5e-4, batch 128, 200 epochs (`results/e2/*_pilot.json`). Final test accuracy, with the best epoch in parentheses:

| Labels | Ordinary SGD | EDL α = 0.10 | EDL α = 0.25 | EDL α = 0.50 | Identity control α = 0.25 |
|---|---|---|---|---|---|
| Clean | 0.900 (0.900) | 0.900 (0.901) | 0.840 (0.900) | 0.749 (0.909) | 0.898 |
| 40% symmetric noise | 0.647 (0.812) | 0.459 (0.820) | 0.508 (0.829) | — | — |

- There was no gain on clean labels.
- With noisy labels, EDL's final accuracy is worse.
- The windup reading in §5 is post hoc. The general windup analysis (`docs/01` §3b) predates these runs, but no MNIST-specific prediction was registered.

### 8.4 MNIST with large initialization (a regime where generalization is reported to lag)

1k examples, MLP 3×200, initialization ×4, SGD lr 1e-3, wd 0.1, batch 200, 8k steps (`results/e6/`, `results/e6_dev.jsonl`):

| Method | Final test |
|---|---|
| Ordinary SGD | 0.897 |
| EDL α = 0.05 / 0.10 / 0.20 | 0.898 / 0.899 / 0.900 |
| Identity control (α = 0.1) | 0.897 |
| SGD + LS 0.1 | 0.904 |

There was no gain. Under SGD this setup lagged only mildly: test accuracy rose from 0.871 at step 1,000 to 0.897 at step 8,000.

### 8.5 Adaptive α = κ·λ_min(C_t)

κ = 0.5; `results/e1/*_adapt.json`. α started near 0.20–0.22 and collapsed to 0.01–0.02 once generalization began.

| Train fraction | Adaptive α: steps to 99% | Fixed α = 0.25 (dev seed): steps to 99% |
|---|---|---|
| 30% | 600 | 400 |
| 20% | 2,800 (90% at step 800) | 600 |

The planned κ = 0.75 runs and the κ = 0.5 run at 15% were never executed.

### 8.6 Transformers

The October campaign measured baselines only on a one-layer, LayerNorm-free transformer with d = 128 at 30% train (`experiments/base_grok_arch.py`).

| Optimizer | Outcome | File |
|---|---|---|
| Plain SGD, 13 settings (lr 0.1–10, wd 0.003–0.1, 10k steps) | never fits the training set (test about 0.008) | `results/base_tf_frac0.3.jsonl`, `results/base_tf_frac0.3_b.jsonl` |
| AdamW (lr 1e-3, wd 1, 30k steps) | 99% test at step 20,600 | `results/base_tf_frac0.3_b.jsonl` |
| Adam warmed up, then preconditioner frozen at step 1,000 (linear in the gradient, so compatible with exact attribution) | 99% test at step 23,000 | `results/base_tf_fadam.jsonl` |
| Same, frozen at step 100 or 300 | fails | `results/base_tf_fadam.jsonl` |
| d = 64 baselines | killed; file empty | `results/base_tf64.jsonl` |

**Update 2026-12-29.** [§8.20](#820-transformer-transfer-2026-12-29) tests a bounded EDL window after freezing the preconditioner at step 1,000. Choosing α from λ_min(C₀) remains unresolved because the estimate is near zero (§8.2).

### 8.7 Implementation notes from this phase

- `src/loo_generic.py` (e4, `torch.func` / vmap) was abandoned as too slow: 50 steps took 127 s (`results/e4/`).
- It was replaced by `src/echo_layers.py` (e5). In the session, that trainer matched `src/loo_toy.py` to about 1e-9 over three steps, but this was not saved to a file (`docs/04` §6).

---

### 8.8 Image training cost diagnostic (2026-12-27)

On four paired MNIST training/validation splits, factored EDL with a reduced SGD correction took a median 0.554 s to reach 89% validation accuracy for three consecutive checks. SGD took 0.330 s and SGD with smoothing took 0.409 s. All three needed a median 30 epochs. Only smoothing reached sustained 90% on every split. This diagnostic used held-out training-pool data, so its figures are separate from §8.3 test accuracy. See [the analysis](05_compute.md) and [raw measurements](../results/compute_v1_mnist_w512x2_b128_lr0.03_wd0.0005_m0.9_a0.1_s1-4_e200.json).

---

### 8.9 Timed modular EDL windows (2026-12-28)

On 20% modular addition, full EDL on updates 201–400 between ordinary SGD and smoothed SGD passed the sustained validation and delayed test checks on eight seeds. Median time to target was 6.96 s against 21.34 s for continuous EDL and 3.84 s for plain SGD through update 200 followed directly by smoothing. The window used less modeled arithmetic than continuous EDL at target in 5/8 pairs. The original joint win against continuous EDL missed the replication threshold on seeds 9–12 at target. No window met the joint rule against smoothing throughout. [Full results and limitations](06_windows.md) · [Run records](../results/windows/).

### 8.10 Layer ablations in the delayed window (2026-12-28)

On fresh paired seeds 13–20, keeping all three echoes on updates 201–400 gave the fewest updates on every seed. Hidden plus output retained a median 75.7% of the update savings relative to the matching loss switch. It cleared the 80% threshold on only two seeds. Full EDL reached target in a median 1,300 updates and 6.551 s versus 2,425 updates and 3.532 s for smoothed SGD throughout. Relative to the fastest successful conventional control on each seed, full EDL used a median 31.9% less modeled arithmetic and took 1.88× as long. No mask met all three criteria on any seed. [Experiment 2](07_layers.md) · [Run records](../results/layers/).

---

### 8.11 Bounded factored histories (2026-12-28)

On 20% modular addition, a single decay-weighted block per example and affine layer during updates 201–400 reduced echo storage from 1,303.07 to 16.09 MiB. Median window cost was 1.352 ms per update. The method retained at least 80% of full EDL's update savings, used no more modeled work than full EDL and beat the fastest successful conventional control on time and work on all eight fresh seeds. Replaying those seeds with matched analytic SGD gave six combined wins, one timing loss and one delayed test failure. Keeping only the most recent 16 outer products failed the learning criterion. [Experiment 3](08_factors.md) · [Run records](../results/factors/).

---

### 8.12 Repeated B1 timing on fresh seeds (2026-12-28)

On eight additional modular addition seeds, B1 met the combined consistency rule on all eight seeds against four analytic SGD schedules. Over five interleaved rounds per seed it passed the accuracy checks in 40/40 runs and used less time and modeled arithmetic than the fastest passing conventional method in 39/40 comparisons. Median paired savings by seed were 34.7% in time and 42.7% in modeled work. Including the extra 200 retention updates gave 38/40 wins. Elapsed time varied substantially within some seeds. [Experiment 4](09_repeat.md) · [Run records](../results/repeat/).

---

### 8.13 One-block EDL on MNIST (2026-12-28)

Across 288 MNIST runs, early and direct B1 both kept final accuracy within 0.5 percentage points of the best conventional control on all eight seeds at both sample sizes. Neither achieved a joint time, work and accuracy win against the fastest passing control in any round. Early B1 took a median 48.9% longer on 1k and 19.3% longer on 10k by paired ratio. On 10k it used 3.0% less modeled work than the identical epoch-8 smoothing switch, but 0.14% more than the fastest eligible conventional schedule. The modular result did not transfer under these settings. [Experiment 5](10_image_b1.md) · [Run records](../results/image_b1/).

---

### 8.14 Full versus one-block MNIST echoes (2026-12-28)

Full and one-block EDL reached the same qualifying epoch in all 64 paired MNIST comparisons across eight original and eight new seeds, including the 50 pairs where compression could affect qualification. The median relative batch gradient error at common weights on the full-trained path was 0.273%. Final test accuracy differed by at most 0.07 percentage points. Both methods beat the earliest successful conventional schedule by one epoch on the same six of sixteen early 10k splits. Preserving every outer product did not recover a consistent learning advantage. [Experiment 6](11_echo_compare.md) · [Run records](../results/echo_compare/).

---

### 8.15 Alignment with unseen examples (2026-12-28)

Across eight fresh seeds, the ordinary gradient during the modular addition intervention had median mean cosine −0.614 with a disjoint validation gradient. Adding the echo correction brought this to −0.274. On all four MNIST schedules the ordinary gradient already had positive mean alignment and the correction slightly weakened it. Actual next-step validation loss favored B1 on average in every setting. The separate scoring split showed 1,200 updates saved by median on the seven common addition passes, with one more B1-only pass. The four image medians ranged from zero to half an epoch. The comparison uses matched no-echo controls. It does not isolate the cause of the task difference or measure runtime. [Experiment 7](12_alignment.md) · [Results](../results/alignment/).

### 8.16 Correction components (2026-12-28)

The perpendicular component alone reproduced B1's modular addition benefit in the eight-seed replication. The first panel had only five qualifying pairs and missed the required six. Perpendicular-only retained 99% on all 16 seeds, while the signed parallel scaling alone never reached 90%. This distinguishes the trajectory effect from the immediate alignment benefit in §8.15. On early 10k MNIST, parallel-only and perpendicular-only recovered the smaller B1 gain on four and three of six eligible pairs respectively. Neither met the five-pair criterion. The ablations use both gradients and do not establish a computational saving. [Experiment 8](13_components.md) · [Results](../results/components/).

### 8.17 Direction controls (2026-12-29)

Perpendicular-only EDL reached and retained 99% on all 16 fresh modular addition seeds. It beat conventional training, a random perpendicular correction of the same length and an ordinary gradient scaled to the same total length on every seed. Median paired savings on common hits were 1,525, 1,350 and 1,200 updates respectively. The perpendicular arm was earlier than one-block EDL on 12 seeds, tied on two and later on two. None of four MNIST settings passed the six-of-eight rule. These global, pre-momentum comparisons support a useful direction on modular addition. Layer allocation, temporal persistence and the cost of forming both proposals remain open. [Experiment 9](14_directions.md) · [Results](../results/directions/).

### 8.18 Layer direction and temporal structure (2026-12-29)

Perpendicular-only EDL reached and retained 99% on 16/16 fresh addition seeds in a median 1,275 updates. The initial within-layer fixed remapping failed its temporal tolerance. A follow-up corrected the output correlations and passed all geometry checks, yet recovered the gain on 0/13 eligible pairs. Scrambling only the hidden residual cost a median 1,725 updates among common hits, compared with 300 for embedding and 150 for output. The hidden intervention changed more of the correction and also hurt training accuracy. Temporal consistency under random remapping was insufficient, and its necessity for the actual EDL direction remains open. [Experiment 10](15_structure.md) · [Results](../results/structure/).

### 8.19 Modular operation replication (2026-12-29)

Full-history EDL reached sustained 99% earlier than plain and smoothed SGD and retained the target on both delayed splits in 24/24 paired cases. At 20% training its median paired update savings over smoothed SGD were 64.99% for multiplication, 72.04% for subtraction and 43.06% for sum of squares. At 30% they were 35.42%, 36.61% and 20.00%. One-block EDL passed five of six settings, with two ties against smoothed SGD on 30% sum of squares. Random ordered-pair splits allow symmetry-related inputs on opposite sides, especially for sum of squares. This extends the result to related tasks on the same architecture. Time and computation remain unmeasured on these operations. [Experiment 11](16_operations.md) · [Results](../results/operations/).

### 8.20 Transformer transfer (2026-12-29)

On 30% modular addition with the §8.6 transformer, discounting each example's own history during updates 1,001–1,200 at α = 0.25 caused numerical failure on 4/4 seeds. The original trainer reproduced nonfinite loss within six EDL updates. At α = 0.0025, selected on seed 0 for training stability, EDL and frozen preconditioning alone both reached and retained 99% on the same 3/4 seeds. EDL was 200 updates earlier, 600 later and tied on those pairs. It beat both frozen and AdamW on 0/4 seeds. History storage was 2.21 GiB and all four timed runs took longer than frozen. The optimizer also changed from the MLP study, so this result leaves the cause of the transfer failure open. [Experiment 12](17_transformer.md) · [Results](../results/transformer/).

### 8.21 Transformer instability (2026-12-29)

At α = 0.25, the feed-forward output had the largest direct correction relative to local output on all eight seeds. Its echo alone caused numerical failure within ten updates on 7/8. No single removal rescued training. At the first accuracy drop, swapping just the EDL query, key and value weights into the same-step control took it below 99% on 8/8. Over 200 updates on four new seeds, token, QKV, both feed-forward projections and readout each failed alone on 4/4. Position and attention output survived separately, but together failed on one seed. These measurements isolate where training breaks down. The question of how to retain useful generalization gains remains open. [Experiment 13](18_instability.md) · [Results](../results/instability/).

### 8.22 Adaptive echo limits (2026-12-29)

On the same transformer, limiting direct corrections to 0.001% of each site's output reduced FC2's median share of squared correction from 80.49% under the matched global discount to 10.87%. The total correction matched within 0.01% on every update. Both methods kept perfect training accuracy on all four fresh seeds through the window at this limit and at three times the limit. Only seed 8304 reached and retained 99%, at 13,500 updates for matched global, 13,600 for local limits and 13,700 for frozen. Neither a stability advantage nor a consistent learning advantage emerged. [Experiment 14](19_limits.md) · [Results](../results/limits/).

### 8.23 Gradient forecasts (2026-12-30)

Before enabling B1, six features of ordinary per-example training gradients predicted a retained 20% update saving or a win against a deadline miss with 81.4% balanced accuracy across 96 evaluation pairs. A setting-only lookup scored 91.7%. On the two operations held out of calibration, geometry scored 64.4%, below the 70% criterion. Within identical settings, geometry ordered only 10/46 discordant seed pairs correctly. Reversing the ranking on fresh seeds also failed (12/30). The training snapshot separated broad settings but did not reliably predict which seed would benefit. [Experiment 15](20_forecast.md) · [Results](../results/forecast/).

---

### 8.24 Grouped modular addition (2027-01-01)

[Final comparison](24_comparison.md). Keeping operand reversals together, full EDL qualified on five of eight confirmation seeds and retained 99% validation and test on three. No other method qualified. Both planned criteria failed. Earlier B1 timing savings apply to the original split and comparison set. See the [manuscript](../paper/edl.md) for the grouped results and resource costs.

## 9. Corrections and previously unreported results (added 2026-11-28)

### 9.1 Corrections

| # | What the docs said | What the saved artifacts show | Action |
|---|---|---|---|
| 1 | Speed-ups "1.5×" (30%), "3–4×" (20%), "≥ 6×" to 90% (15%) (README, `docs/02` Results) | Per-seed ratios of label-smoothing steps to EDL steps: 1.75, 1.75, 1.25, 1.5× at 30%; 4.5, 3.0, 3.5, 2.5× at 20%; at 15%, > 15, > 13.6 and > 15× on three seeds (label smoothing never reached 90% in 30k steps) and **5.7×** on seed 4. "≥ 6×" is therefore wrong for one seed. | README corrected; post-hoc note added to `docs/02` |
| 2 | "24 plain-SGD configs" at 15% (`docs/02` Amendment A) | 15 distinct (lr, wd) configs (16 runs) at 15%, and 15 distinct configs at 10%. Where "24" came from is not recorded. The conclusion is unchanged: none exceeded 0.016 test. | Note added to `docs/02` |
| 3 | Untied MLP: "SGD never within 3k" (§5) | True only for the factored trainer. With the exact trainer, plain SGD reached 99% at 1,100. | §5 corrected |
| 4 | §5 cited "§8.2" | §8 did not exist | §8 written |
| 5 | Seed-0 baseline table in `docs/02` has TBD rows | Superseded by Amendment A's frozen selections; never filled | Note added to `docs/02` |
| 6 | Docstrings of `src/loo_toy.py` and `src/loop_mlp.py` describe Adam attribution; `experiments/base_grok.py` lists only three methods | Results use the SGD path; `base_grok.py` also has `muon`, `floop` and `--opt sgd` | Documented in `docs/04` §2 and §7; code not changed |
| 7 | α = 0.5 "reaches 0.91 test, then … collapses to about 0.25" (`docs/01` §7.4) | Peak 0.981, final 0.289 at 3k steps (`results/e1/sgd_loo_frac0.3_wd0.01_a0.5_s0.json`). The conclusion (unstable) is unchanged. | Noted here; the dated log in `docs/01` is left as written |

### 9.2 Results in `results/` that were not reported in any doc

1. **The AdamW identity control did not diverge.** At α = 1 it reached train 0.990 and test 0.360 by step 12,000 (`results/e1/adam_rand_frac0.3_wd1.0_a1.0_s0.json`), while own-echo EDL diverged (§5). The blow-up was specific to the example's *own* echo. That is consistent with, though not proof of, positive feedback through it.
2. **Full α sweep** (SGD, lr 1.0, wd 0.01, 30% train, seed 0; `results/e1/sgd_*_frac0.3_wd0.01_a*_s0.json`, `results/e1_sgd_alpha.log`, `results/e1_sgd_frac0.3.log`):

   | α | 0 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.50 | 1.00 |
   |---|---|---|---|---|---|---|---|---|---|
   | Steps to 99% test | 1,600 | 1,000 | 700 | 600 | 600 | 600 | 800 | never (peak 0.98, final 0.289) | never (final 0.008) |

3. **Attribution invariant.** The relative error of θ ≈ decay(θ₀) + Σ u_i is 1.7% at step 800, 0.68% at 1,600 and 0.25% at 2,400 (`results/e1/sgd_std_frac0.3_wd0.01_a1.0_s0.json`). At step 0 it is 9.0. That is expected: immediate attribution books the whole momentum tail, 1/(1−μ) = 10× the first step, before it is applied.
4. **EDL lr/wd grid at 30%** (α = 0.25, seed 0). The best configuration (lr 2.0, wd 0.01) reached 99% at step 300, and 6 of 9 configurations reached it within 600 steps.
   - Caveat: the older filenames omit lr, so runs overwrote each other. Only 3 configurations survive as `*_grid.json`; the rest are unlabeled lines in `results/e1_sgd_loopgrid.log` (`docs/04` §7).
   - At 20% and 15% train, the lr 2.0 configuration was unstable (final 0.401 and 0.068). This is why lr 1.0, wd 0.02 was frozen.
5. **Logging asymmetry in the confirmatory test.** EDL logged every 200 steps and the baselines every 100. This can only delay EDL's detected threshold crossings.
6. **Wall-clock time** (shared GPU). EDL took 134–568 s for 6k steps (about 22–95 ms per step); the baselines took 24–401 s for 30k steps (about 0.8–13 ms per step). All speed-ups in this document are in optimizer steps, not time or FLOPs.

### 9.3 Not recorded anywhere

- The novelty search queries and results from 2026-10-22 (§6). Only their conclusion is recorded.
- Why the work was stopped during the generality phase.

### 9.4 Publication corrections (2026-12-30)

For §§1–2, the momentum echo is a decayed gradient history with an immediate momentum multiplier. It is not the exact realized displacement at the current step or a retrained leave-one-out model. The scalar fixed-feature squared-loss calculation gives a positive-semidefinite boundary. Strict decay of all residual modes needs positive definiteness and, for discrete updates, a suitable step size. The loss-gradient Gram measured in the MLP is a diagnostic. The [updated derivation](21_novelty.md) explains these distinctions. For §§6–7, the evidence supports a specific update and empirical study. General priority for a new credit-assignment principle remains unestablished.
