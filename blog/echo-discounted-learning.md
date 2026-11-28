# Removing the Network's Own Echo

### A partially completed experiment in self-influence-discounted credit assignment: what it sped up, where it broke, and what was never tested

---

> **Status of this work (read first)**
>
> **Established**
> - The tests were pre-registered, ran on four fresh seeds, and covered one task family (modular addition), one architecture (a small MLP) and one optimizer (full-batch SGD with momentum).
> - Evaluating each training example's gradient at the parameters *minus a fraction of that example's own accumulated influence* reached a given test accuracy in fewer optimizer steps than the strongest tuned baseline found (SGD + label smoothing).
> - Subtracting a *different* example's influence did not produce the effect.
>
> **Not established**
> - Any benefit in wall-clock time or compute. The method's steps are much more expensive, and no compute-matched comparison was run.
> - Any benefit beyond modular arithmetic.
> - Compatibility with Adam.
> - Any benefit on MNIST: there was none, and with label noise it was harmful.
>
> **Unfinished**
> - The transformer test.
> - An exact-implementation stability test.
> - Seed replication of the generality checks.
> - Adaptive-α runs.

> **Two scope notes**
>
> **This is not a backpropagation-free algorithm.** The method computes ordinary backpropagated gradients; it changes *where* (at which parameter vector) each example's gradient is evaluated. The repository documented here contains no backprop-free learning rule. A sibling directory on the same machine holds separate, earlier experiments whose document titles describe gradient-free rules. They are not covered by this post, and their results were not inspected for it.
>
> **How the work was done.** The code, logs and notes were produced in an autonomous AI coding-agent session (Claude Code), working from a goal statement supplied by the author. Every number below comes from saved artifacts in the repository unless it is marked *session-only*, meaning it appears only in that session's terminal transcript. *(Authors: edit this disclosure as appropriate for your venue.)*

---

## TL;DR

- **Motivation.** During multi-epoch training, an example the network has memorized stops producing a useful learning signal. The parameters already contain that example's own past influence, its "echo", so its loss looks small even when nothing has been learned that would predict it from the *other* examples.
- **Mechanism.** Keep, for each training example *i*, an exact running record **u_i** of how far its own gradients have moved the parameters. Compute that example's gradient at **θ − α·u_i**, not at θ. The update itself is ordinary SGD. The working name evolved from *LOOP* to *echo-discounted learning (EDL)*.
- **Theory, in a linearized model** (a simplification the experiments do not satisfy). The predictions at the discounted points evolve as `dz̃/dt = −η(K − αD)(z̃ − y)`, where D is the diagonal of the neural tangent kernel K. The method is gradient descent with the kernel's self-influence diagonal reduced by α. It is stable only if α ≤ λ_min(D^{-1/2} K D^{-1/2}).
- **What happened.**
  - The first formulation (α = 1, with AdamW) **diverged**. Its built-in "leave-one-out meter" **failed** its own pre-registered test.
  - Switching to SGD with α ≈ 0.25 produced a large speed-up on grokking, with a sharp instability above α ≈ 0.35–0.5. That boundary is consistent with the measured kernel spectrum (λ_min ≈ 0.41).
  - A pre-registered confirmatory test on 4 fresh seeds **passed all six criteria**. Measured in steps to threshold against SGD + label smoothing, EDL was:

    | Train fraction | Speed-up (steps to threshold) |
    |---|---|
    | 30% | 1.25–1.75× to 99% test |
    | 20% | 2.5–4.5× to 99% test |
    | 15% | 5.7× to 90% test on one seed; the baseline never reached it within 30,000 steps on the other three |

- **What did not work, or was not done.**
  - **Adam:** incompatible with the bookkeeping.
  - **MNIST:** no gain clean; worse final accuracy with 40% label noise.
  - **Transformers:** untested. Plain SGD could not even fit the training set.
  - **Compute:** no compute-matched comparison.
  - **Generality checks:** only one seed.

---

## 1. Motivation: the goal and the bar it set

The project started from a deliberately ambitious goal statement. Paraphrased from the session record, it asked for:
- a genuinely new technique that changes how neural networks learn — how knowledge is acquired, how credit is assigned, or how representations evolve;
- not merely a new optimizer or hyperparameter schedule;
- derived from an identified limitation;
- tested against strong baselines;
- with honest reporting of failures and no fabricated novelty.

The first written output (`docs/00_prior_art_and_limitations.md`) set four bars for any candidate:
1. derived from a stated limitation;
2. not equivalent to a published method;
3. beats tuned baselines with seeds and controls;
4. failure modes reported.

### 1.1 Mapping what already exists

The same document maps existing learning principles into families:
- gradient descent and preconditioning;
- curvature methods;
- robust aggregation of per-example gradients (e.g. the AND-mask [8] and gradient agreement filtering [9]);
- gradient-alignment meta-objectives;
- backprop alternatives (e.g. Forward-Forward [20] and NoProp [21]);
- memorization-aware training (e.g. MAT [7]);
- grokking accelerators (e.g. Grokfast [4], ⊥Grad [5]);
- training-data attribution (influence functions [10], TracIn [11], TRAK [12], SOURCE [13]).

### 1.2 A negative result worth keeping: most "first-principles" ideas collapsed

Before the mechanism in this post, the notes record several attempts to derive a new rule, and why each reduced to known work. These are informal derivations, written in the notes and not independently checked. Three examples:

- **Single-example updates generalize through the kernel.** Any update built only from example *i*'s gradient, with any preconditioner P, changes the prediction at another input x′ by `−η J(x′) P J(x_i)ᵀ ∇ℓ_i`. Such rules therefore differ only in P, which puts them in the preconditioning family.
- **"Maximize transfer between examples" is gradient alignment**, i.e. the implicit objective of Reptile, MER and Fish.
- **"Validate past updates on new data" is IDBD / hypergradient descent.**

The recorded conclusion: within "one differentiable network, gradient signals, i.i.d. data, first or second order", principled derivations kept landing on known methods. A new rule would need extra *state* that changes *what* the learning signal is, not just how it is scaled. That observation steered the work toward per-example state.

## 2. The limitation: a network that hears its own echo

**Hypothesis (from `docs/00` §4).** In multi-epoch training, example *i*'s gradient at θ_t is computed by a network whose parameters already include the cumulative effect of *i*'s own past gradients. Once *i* has been fit by *i*-specific changes, its residual is near zero and it stops shaping the representation, whether or not the network has learned anything that predicts *i* from other data. Grokking [1, 2] is the cleanest place to see this: training accuracy reaches 100% long before test accuracy moves.

### 2.1 The testbed

All pairs (a, b) with a, b ∈ {0, …, 96} are labelled (a + b) mod 97, giving 9,409 pairs. A random fraction is used for training and the rest for testing (`src/data.py: modular`). The model (`src/models.py: ModMLP`) is:
- a shared 97 × 128 embedding, initialized N(0, 1);
- the two embeddings concatenated;
- Linear(256 → 512) and ReLU;
- Linear(512 → 97).

That is about 194k parameters. Training is full batch, so one optimizer step equals one pass over the training set.

Calibration with AdamW (lr 1e-3, weight decay 1), from `results/base_grok_frac0.3.jsonl` and `results/diag_grok_sweep.txt`:

| Train fraction | Weight decay | Train acc ≥ 99% at step | Test acc ≥ 99% at step |
|---|---|---|---|
| 30% | 1.0 | 100 | **11,200** |
| 30% | 3.0 | 100 | 8,600 |
| 30% | 0.3 / 0.1 / 0 | ≤ 250 | never (within 20k–50k) |
| 20% | 1.0 | 250 | 42,250 |
| 15%, 10% | 1.0 | 250 | never (within 50k) |

*Table 1. Classic grokking in the testbed. The network memorizes within a few hundred steps; generalization arrives thousands of steps later, or never at low data fractions.*

### 2.2 A diagnostic: does memorization live in the readout or in the features?

`experiments/diag_grok_readout.py` trained the AdamW baseline and, at each checkpoint, fit closed-form ridge readouts on the frozen hidden features. Recorded in `results/diag_grok_readout_seed0.json`, λ = 1e-3 column:

| Step | Train acc | Test acc (network) | (B) Ridge refit on all training features → test acc | (C) Ridge fit on half of the training pairs → acc on the *other half of training pairs* |
|---|---|---|---|---|
| 1,000 | 1.000 | 0.000 | 0.002 | 0.625 |
| 3,000 | 1.000 | 0.000 | 0.007 | 0.849 |
| 5,000 | 1.000 | 0.002 | 0.051 | 0.937 |
| 8,000 | 1.000 | 0.267 | 0.461 | 0.993 |
| 12,000 | 1.000 | 0.999 | 0.977 | 0.993 |

*Table 2 (Figure 1 data; no rendered plot exists in the repository).*

**Observed.** During the plateau, a readout fitted on half the training pairs "generalizes" to the other half (63–94%), while every readout fails on true test pairs.

**Interpretation.** The hidden features of *training* pairs already encode their labels in a shared code. The memorization lives in the features, not only in the readout, so readout-level cross-validation is fooled by it. Any honest internal signal has to remove an example's influence from the *whole network*. This diagnostic is what motivated the mechanism.

## 3. The mechanism

### 3.1 Exact per-example bookkeeping

The optimizer is full-batch SGD with heavy-ball momentum μ = 0.9 and decoupled weight decay λ:

  θ ← (1 − ηλ)·θ − η·m,  m ← μ·m + ḡ.

For every training example *i*, the trainer stores u_i, the displacement of θ attributed to *i*'s own gradients. It credits each gradient's eventual effect, η/(1−μ), immediately:

  u_i ← (1 − ηλ)·u_i − (η/(1−μ))·g̃_i / N.

So θ_t ≈ decay(θ_0) + Σ_i u_i. The saved logs record how well this invariant holds (`invariant_error`, `results/e1/sgd_std_frac0.3_wd0.01_a1.0_s0.json`): the relative error is 1.7% at step 800, 0.68% at step 1,600 and 0.25% at step 2,400. At step 0 it is 9.0. That is expected: immediate attribution books the whole momentum tail, 1/(1−μ) = 10× the first step, before it has been applied.

### 3.2 The rule

Each example's gradient is evaluated at its own discounted point:

  **g̃_i = ∇ℓ_i(θ − α·u_i)**,  ḡ = mean_i g̃_i,

and θ takes an ordinary SGD step on ḡ. With α = 1, the original "LOOP" idea, θ − u_i would be a first-order estimate of the network trained without *i*. With 0 < α < 1, which is what actually worked, the rule is "learn from *i* as if a fraction α of your own past influence on it were absent".

### 3.3 The control that decides whether the idea matters

In the **identity control**, example *i* is evaluated at θ − α·u_{π(i)}, where π is a fixed random permutation. The perturbation has the same size and statistics, but it is the wrong example's echo. If the control works as well as EDL, the effect is "noise injection", not "removing the example's own echo".

Code excerpt: the forward pass at the discounted point in the exact toy trainer (`src/loo_toy.py`, lines 64–74):

```python
        else:
            src, al = self._src(idx, which), self.alpha
            ue = self.U["emb"][src]
            sm = self.same[idx].unsqueeze(1)
            ea = ea - al * (ue[:, 0] + sm * ue[:, 1])
            eb = eb - al * (ue[:, 1] + sm * ue[:, 0])
            e = torch.cat([ea, eb], 1)
            hp = e @ W1.T + B1 - al * (torch.einsum("chk,ck->ch", self.U["w1"][src], e) + self.U["b1"][src])
            hh = F.relu(hp)
            z = hh @ W2.T + B2 - al * (torch.einsum("cph,ch->cp", self.U["w2"][src], hh) + self.U["b2"][src])
            cache = (src, e, hp, hh)
```

The echo update, from the same file (lines 126–137):

```python
            gain = self.lr / (1 - self.mu) if self.opt == "sgd" else self.lr
            dec, c = 1 - self.lr * self.wd, gain / self.N
            for idx, dz, hh, d1, e, dea, deb in pending:
                x, sl = self.x[idx], slice(int(idx[0]), int(idx[-1]) + 1)
                self.U["w2"][sl].mul_(dec).addcmul_((-c * dz).unsqueeze(2) * pre["w2"], hh.unsqueeze(1))
                self.U["b2"][sl].mul_(dec).add_(-c * dz * pre["b2"])
                self.U["w1"][sl].mul_(dec).addcmul_((-c * d1).unsqueeze(2) * pre["w1"], e.unsqueeze(1))
                self.U["b1"][sl].mul_(dec).add_(-c * d1 * pre["b1"])
                ...
```

## 4. What the math says (in a simplified model)

The following derivation is recorded in `docs/01` §3 and §7.5 and `docs/03` §2. It holds in a **linearized** model:
- f(x; θ) = f₀(x) + J(x)(θ − θ₀) with a fixed Jacobian;
- squared loss;
- gradient flow;
- no momentum or weight decay.

The experiments use cross-entropy, finite steps, momentum, weight decay and feature learning, so it is a guide, not a proof.

Let K_ij = J_i J_jᵀ be the neural tangent kernel [14] on the training set, D = diag(K), z the training predictions and z̃ the predictions at the discounted points. Because θ − θ₀ = Σ_j u_j and du_j/dt = −η J_jᵀ(z̃_j − y_j):

  dz̃_i/dt = J_i(Σ_j u̇_j − α u̇_i) = −η [(K − αD)(z̃ − y)]_i,  ż = −η K (z̃ − y).

**Consequences.**
- **The kernel's self-influence diagonal is reduced.** Ordinary gradient descent uses K; EDL uses K − αD.
- **Spectral reading.** With the normalized kernel C = D^{-1/2} K D^{-1/2}, the transformed dynamics learn each eigendirection at a rate proportional to (λ − α). Self-dominated directions (small λ) are slowed or reversed; shared structure (large λ) is barely affected.
- **Stability condition.** K − αD = D^{1/2}(C − αI)D^{1/2} is positive semidefinite iff **α ≤ λ_min(C)**. Above that, error components grow: this is windup. The derivation predicts that weight decay acts as anti-windup.
- **Why α = 1 should fail.** K − D has zero trace, so it is indefinite whenever K is not diagonal. That makes α = 1 unstable in this model.

The pre-run notes (`docs/01` §3b) already predicted this α = 1 instability and argued for weight decay as anti-windup. The general α ≤ λ_min(C) condition for 0 < α < 1 was derived only after the α = 1 runs failed (§7.1).

## 5. Implementation notes

**Exact analytic trainer** (`src/loo_toy.py`).
- Each example's echo is stored exactly: about 194k floats × 2,822 training examples ≈ 2.2 GB on the GPU. Example *i* touches only embedding rows a_i and b_i, so its embedding echo is 2 × 128.
- The forward and backward passes at the discounted points are hand-written, batched per example.
- *Session-only:* a gradient check against autograd at a random discounted point gave maximum errors of 1.8e-7 (logits), 3.6e-7 (output-layer gradient) and 6.0e-8 (hidden-layer gradient).
- *Session-only:* a full-batch step cost about 35 ms on the RTX 5060 Laptop GPU used (8 GB; PyTorch 2.14).

**Why Adam broke the bookkeeping** (observed in §7.1; the explanation is an interpretation from `docs/01` §7.1).
- Adam divides by a running magnitude of the *mean* gradient. Per-example gradients are large and largely cancel each other.
- Attributing Adam's normalized step linearly to each example therefore inflates every u_i, so θ − u_i lands far from θ.
- All later runs use SGD with momentum, where the per-example attribution is exact.

**Scalable factored version for dense MLPs** (`src/loop_mlp.py`). A linear layer's per-example gradient is rank one (δ_i a_iᵀ), so the echo can be stored as two vectors per layer, and the discounted forward costs one extra matmul:

```python
                ab = self.x[src] if self.abar[k] is None else self.abar[k][src]
                PW, Pb = P[2 * k], P[2 * k + 1]
                z = z - al * (c * ((ab * a) @ PW.T) + c * Pb)
```

- *Session-only:* under SGD the first layer is exact; the relative error against explicit accumulation was 1.2e-7.
- Hidden layers use the *latest* activation as the input factor, so they are approximate.
- Under Adam the factored form was inaccurate (relative error 0.84, session-only), another reason to stay with SGD.

**Generic exact version** (`src/echo_layers.py`, `EchoLinear` / `EchoTable`). Each layer subtracts its own echo in place, and per-example gradient factors are captured with hooks:

```python
    def forward(self, x):
        ctx = self.ctx
        y = F.linear(x, self.weight, self.bias)
        if ctx.active:
            U = self.U[ctx.src]                               # (B, out, in)
            xs = x.reshape(x.shape[0], -1, x.shape[-1])       # (B, T, in)
            corr = torch.einsum("boi,bti->bto", U, xs)
            if self.Ub is not None:
                corr = corr + self.Ub[ctx.src].unsqueeze(1)
            y = y - ctx.alpha * corr.reshape(y.shape)
```

- *Session-only:* this version matched the analytic trainer to about 1e-9 over the first three steps, including λ_min estimates (0.4088 in both).
- An earlier `torch.func.vmap` version was abandoned as too slow: 50 steps took 127 s (`results/e4/mlp_edl_..._smoke.json`).

## 6. Experimental protocol

- **Development seed 0.** All exploration, including the α sweeps, learning-rate and weight-decay grids, and baseline selection, used seed 0. Seed 0 fixes both the data split and the initialization.
- **Pre-registered confirmatory test.** `docs/02_confirmatory_preregistration.md` froze the methods, hyperparameters, budgets and pass/fail criteria before seeds 1–4 were ever run.
  - The criteria were amended **once**, *before* any confirmatory run (Amendment A, explained in §7.5).
  - The AdamW baseline listed in the original methods table was dropped by that amendment and never run on the confirmatory seeds.
- **Metric.** Steps to the first logged checkpoint at which test accuracy reaches a threshold (90% or 99%), plus final test accuracy.
  - Baseline runs log every 100 steps. EDL runs log every 100 steps (exploration) or every 200 steps (confirmatory).
  - Coarser logging can only make a threshold-crossing look *later*, so this asymmetry disadvantages EDL in the confirmatory comparison.
- **Budgets.** EDL got 6,000 steps on the confirmatory seeds, and the baselines 30,000.
- **Compute is not matched.** Recorded wall-clock times, on a GPU shared by concurrent jobs:
  - EDL: 6,000 steps in 134–568 s, i.e. about 22–95 ms/step.
  - Baselines: 30,000 steps in 24–401 s, i.e. about 0.8–13 ms/step.

  All speed-ups in this post are in **optimizer steps**, not time or FLOPs.

## 7. Results

### 7.1 The first formulation failed twice

**Divergence under AdamW** (`results/e1/loo_frac0.3_wd1.0_a1.0_s0.json`; α = 1, lr 1e-3, wd 1, 30% train). The loss at the discounted points went from 4.60 to 2.8e6 (step 4,000), 3.9e7 (step 8,000) and 2.9e16 (step 12,000). Training accuracy stayed at about 0.016, test accuracy at 0.008.

A detail not written up in the original notes: the AdamW identity control with α = 1 (`results/e1/adam_rand_frac0.3_wd1.0_a1.0_s0.json`) did **not** diverge. It reached train 0.990 and test 0.360 by step 12,000. The blow-up was specific to subtracting the example's *own* echo, which is consistent with, though not proof of, positive feedback through that echo.

**The pre-registered "meter" test (P1) failed.** The plan predicted that accuracy at θ − u_i (α = 1) during *ordinary* training would track test accuracy (`docs/01` §5). It did not:
- Under AdamW (`results/e1/std_frac0.3_wd1.0_a1.0_s0.json`), the meter read 0.000 up to step 9,500 while test accuracy rose to 0.75. At step 12,000 it read 0.008 with test at 0.999. Subtracting a random example's echo left training accuracy at 0.987–0.999.
- Under SGD (`results/e1/sgd_std_frac0.3_wd0.01_a1.0_s0.json`), the meter plateaued near 0.09 with test at 1.000.

**Interpretation, recorded in `docs/01` §7.3.** The path-integrated self-contribution is *not* a leave-one-out estimate. It counts the full self-kernel push and ignores how the rest of training would have compensated without *i*. The statement "θ − u_i is the network without i" was withdrawn.

### 7.2 With SGD and α < 1: a speed-up, and a sharp instability

SGD, lr 1.0, wd 0.01, 30% train, seed 0; steps to test ≥ 99% (`results/e1/sgd_*_frac0.3_wd0.01_a*_s0.json`; summary lines in `results/e1_sgd_alpha.log`, `results/e1_sgd_frac0.3.log`):

| α | Steps to test ≥ 99% | Test acc at step 300 | Final test (3k steps) |
|---|---|---|---|
| 0 (ordinary SGD) | 1,600 | 0.000 | 1.000 |
| 0.10 | 1,000 | — | 1.000 |
| 0.15 | 700 | — | 1.000 |
| 0.20 | 600 | — | 1.000 |
| **0.25** | **600** | **0.411** | 0.998 |
| 0.30 | 600 | — | 0.998 |
| 0.35 | 800 | — | 0.997 |
| 0.50 | never | 0.002 | 0.289 (peaks at 0.98, then collapses) |
| 1.00 | never | 0.008 | 0.008 (loss frozen at 4.92) |
| identity control, α = 0.25 | 1,700 | — | 1.000 |
| identity control, α = 1 | never | — | 0.009 (loss NaN) |

*Table 3. α sweep on the development seed.*

**Observed.**
- Discounting the echo speeds generalization up to about α ≈ 0.3.
- The same-size perturbation with the wrong identity does nothing (1,700 vs 1,600).
- There is an instability boundary between α = 0.35 and 0.5.

### 7.3 The kernel spectrum is consistent with the instability boundary

`experiments/a1_ntk_spectrum.py` computed, along an ordinary SGD run, the smallest eigenvalue of the normalized per-example loss-gradient Gram matrix C (`results/a1/ntk_spectrum_frac0.3_s0.json`):

| Step | 0 | 50 | 100 | 200 | 300 | 600 | 1,000 | 1,600 | 2,500 |
|---|---|---|---|---|---|---|---|---|---|
| Test acc | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.67 | 0.99 | 1.00 |
| λ_min(C) | 0.409 | 0.218 | 0.335 | 0.395 | 0.401 | 0.397 | 0.141 | 0.017 | 0.013 |

*Table 4 (Figure 2 data).*

**Observed.** λ_min(C) ≈ 0.40 during the memorization plateau, which sits between the stable α = 0.35 and the unstable α = 0.5. λ_min collapses to about 0.015 once the network generalizes.

**Interpretation.** This matches the linearized stability condition. The late collapse of λ_min may explain why the loss at fixed α = 0.25 slowly rose late in training (0.35 → 0.70), but that explanation was not tested.

### 7.4 The meter can be calibrated, but only around the transition

Same ordinary-SGD run, with the meter evaluated at several α (`results/e1/sgd_std_frac0.3_wd0.01_a1.0_s0_meter.json`):

| Step | True test acc | Meter at α = 0.10 | α = 0.25 | α = 0.50 |
|---|---|---|---|---|
| 500 | 0.000 | 0.976 | 0.004 | 0.000 |
| 1,000 | 0.683 | 0.995 | **0.680** | 0.096 |
| 1,500 | 0.986 | 0.988 | 0.787 | 0.360 |
| 3,000 | 1.000 | 1.000 | 0.942 | 0.538 |

*Table 5.*

**Observed.** At α = 0.25 the meter matches test accuracy at the transition (0.680 vs 0.683) and underestimates it afterwards.

**Interpretation (from `docs/03` §2; not independently tested).** α ≈ 0.25 makes training examples "test-like", so the EDL update approximates the gradient of a held-out loss computed from training data alone.

### 7.5 The baselines that had to be beaten, including one that changed the plan

The baselines were tuned on seed 0 at 30% train. "Steps" means steps to test ≥ 99%.

| Method | Best configuration | Steps | Source |
|---|---|---|---|
| AdamW | wd 3 | 8,600 | `base_grok_frac0.3.jsonl` |
| Grokfast-EMA on AdamW (our re-implementation [4]) | α_ema 0.9, λ 5 | 10,600 | same |
| ⊥Grad (our re-implementation without StableMax [5]) | — | never (20k) | same; not a fair test of the published method |
| Muon-style orthogonalized updates (our re-implementation, after [16]; closely related to egalitarian GD [6]) | lr 0.05, wd 0.3 | 1,000 | `base_grok_muon.jsonl` |
| SGD + momentum (24 distinct lr/wd configs) | lr 2.0, wd 0.01 | 1,200 | `base_grok_sgd*.jsonl` |
| **SGD + label smoothing [15]** | lr 2.0, wd 0.01, ls 0.3 | **700** | `base_grok_ls.jsonl` |
| EDL (α = 0.25; 9 lr/wd configs) | lr 2.0, wd 0.01 | **300** | `e1_sgd_loopgrid.log` and `*_grid.json` |

*Table 6.*

Six of EDL's nine lr/wd configurations reached 99% within 600 steps.

*Caveat:* the grid result files omit the learning rate from their filenames, so later runs overwrote earlier ones. Mapping each of the eight log lines to a configuration depends on the command order recorded in the session transcript. Three configurations are directly confirmed by surviving JSON files.

**The surprise.** At low data fractions, label smoothing turned out to be a far stronger competitor than plain SGD or AdamW:
- At 15% train it reached a final test accuracy of 0.949 in 20k steps.
- At that fraction, none of 15 distinct plain-SGD configurations (16 runs) and 3 AdamW configurations exceeded 0.016 test accuracy (`base_grok_lowfrac_broad.jsonl`, `base_grok_sgd_fracs.jsonl`). `docs/02` says "24" here; that number counted the 15% and 10% sweeps together.

Label smoothing also keeps a non-vanishing residual after interpolation. The pre-registration's criteria had been written against plain SGD and AdamW, and would have made the low-data test a strawman. They were therefore rewritten against SGD + label smoothing (Amendment A, `docs/02`), *before* any confirmatory run.

### 7.6 Lower data fractions (development seed)

EDL with α = 0.25, lr 1.0, wd 0.02 (`results/e1/sgd_*_dev.json`):

| Train fraction | EDL | Identity control (6k steps) | Ordinary SGD, same lr/wd (6k) | Best other baseline (seed 0) |
|---|---|---|---|---|
| 20% | 99% at step 600; final 1.000 | final 0.924 | final 0.801 | SGD + LS: 99% at 2,100 |
| 15% | 50% at step 2,000; max 0.966; final 0.944 (10k) | final 0.000 | final 0.000 | SGD + LS: 50% at 6,400; final 0.949 (20k) |
| 10% | final 0.000 | — | — | everything fails |

*Table 7.* At these fractions the lr 2.0 EDL configuration was unstable (final 0.401 at 20%, 0.068 at 15%).

### 7.7 Is it just "keeping the residual alive"? Three probes

**1. A function-space approximation is weaker** (`base_grok_floop.jsonl`). This variant replaces parameter-space echoes with per-example logit offsets that integrate the discounted residual.
- At 30% train: best 800 steps, against 400 for parameter-space EDL at the same lr/wd.
- At 15% train: final test 0.727 at best, and ≤ 0.593 for every other setting.

*Interpretation:* removing the echo from the *parameters* — which changes the features and embedding rows at which the gradient is computed — matters beyond a logit-level correction.

**2. Combining EDL with label smoothing gave no synergy** (15% train, seed 0, `*_probe.json`): final test 0.896 and 0.938, against 0.982 for EDL alone.

**3. Oracle alignment probe** (analysis only; never used for training). The probe is the cosine between each step's mean training gradient and the gradient of the *test* loss, at 15% train with seed 0 (`results/e1/*_probe.json`, `results/e1/sgd_std_frac0.15_lr1.0_wd0.02_a1.0_s0_dev.json`):

| Step | 0 | 800 | 1,600 | 2,400 | 3,200 | 4,800 | 5,600 | 6,400 | 8,000 |
|---|---|---|---|---|---|---|---|---|---|
| Ordinary SGD (lr 1, wd 0.02) | −0.42 | about −0.65 (all checkpoints from step 600 to 6,000) | | | | | | | — |
| SGD + LS (lr 2, wd 0.01, ls 0.3) | −0.48 | −0.48 | −0.46 | −0.42 | −0.32 | −0.06 | +0.11 | +0.30 | +0.63 |
| EDL (α 0.25, lr 1, wd 0.02) | −0.42 | −0.39 | **+0.08** | +0.31 | +0.38 | +0.39 | +0.39 | +0.39 | +0.41 |
| EDL test acc | 0.01 | 0.00 | 0.37 | 0.93 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 |
| SGD + LS test acc | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 | 0.22 | 0.86 |

*Table 8 (Figure 3 data).*

**Observed.**
- After memorization, ordinary SGD's update is *anti-aligned* with the test-loss gradient (about −0.65).
- EDL's update turns positive about 4,000 steps earlier than label smoothing's.
- In both cases, test accuracy rises soon after the turn.

**Interpretation.** This supports the "test-like evaluation point" reading of §7.4, but it is correlational.

### 7.8 The confirmatory test (fresh seeds 1–4, pre-registered)

This is the saved terminal output of `experiments/analyze_conf.py` (`results/conf/criteria.txt`):

```text
 frac seed | LOOP t90    t99  final |  LS t90    t99  final | SGD t99  final | ctrl final
  0.3    1 |      400    400  1.000 |     600    700  1.000 |     800  0.999 |          -
  0.3    2 |      400    400  1.000 |     600    700  1.000 |     800  1.000 |          -
  0.3    3 |      400    400  1.000 |     500    500  1.000 |     700  1.000 |          -
  0.3    4 |      400    400  1.000 |     600    600  1.000 |    1100  0.999 |          -
  0.2    1 |      600    600  1.000 |    2000   2700  0.999 |     inf  0.919 |      0.973
  0.2    2 |      600    800  1.000 |    2100   2400  0.999 |     inf  0.978 |      0.965
  0.2    3 |      600    600  1.000 |    1700   2100  0.999 |    2600  0.993 |      0.730
  0.2    4 |      600    800  1.000 |    1700   2000  0.999 |     inf  0.984 |      0.970
 0.15    1 |     2000    inf  0.973 |     inf    inf  0.842 |     inf  0.000 |      0.000
 0.15    2 |     2200    inf  0.922 |     inf    inf  0.764 |     inf  0.000 |      0.000
 0.15    3 |     2000    inf  0.965 |     inf    inf  0.685 |     inf  0.001 |      0.000
 0.15    4 |     2200    inf  0.968 |   12600    inf  0.932 |     inf  0.032 |      0.000

C1' frac0.3 t99 LOOP<LS              4/4  PASS
C2' frac0.2 t99 LOOP<LS              4/4  PASS
C3' frac0.15 t90 LOOP<LS             4/4  PASS
C3' frac0.15 final LOOP>=LS-0.02     4/4  PASS
C4 frac0.2 ctrl<LOOP                 4/4  PASS
C4 frac0.15 ctrl<LOOP & <0.5         4/4  PASS
```

*Figure 4. "LOOP" is EDL. "LS" is SGD + label smoothing (lr 2.0, wd 0.01, ls 0.3, 30k steps). "SGD" is plain SGD (lr 2.0, wd 0.01, 30k steps). "ctrl" is the identity control. "inf" means the threshold was not reached within budget. EDL: α 0.25, lr 1.0, wd 0.02, 6k steps.*

**Step ratios, label smoothing / EDL**, computed by hand from the table above:

| Train fraction | Threshold | Per-seed ratios |
|---|---|---|
| 30% | 99% | 1.75×, 1.75×, 1.25×, 1.5× |
| 20% | 99% | 4.5×, 3.0×, 3.5×, 2.5× |
| 15% | 90% | > 15×, > 13.6× and > 15× (label smoothing never reached 90% within 30,000 steps); 5.7× on seed 4 |

At 15%, EDL's final accuracy after 6k steps exceeded label smoothing's after 30k steps by 0.13, 0.16, 0.28 and 0.04.

*Correction:* the repository's `README.md` and `docs/03` summarize these ratios as "1.5×", "3–4×" and "≥ 6×". The per-seed values above are the accurate ones; the "≥ 6×" is violated by seed 4 (5.7×).

**Verdict under the pre-registered rule.** In this setting EDL reaches the thresholds in fewer steps than the strongest tuned baseline, and the effect requires the example's own echo: the identity control reaches 0.000 at 15% on all seeds.

### 7.9 Generality checks: mostly negative or incomplete

**Other operations** (seed 0 only; `results/e1/*_gen.json`, `results/base_gen.jsonl`). Steps to test ≥ 99%:

| Operation | Train fraction | EDL | SGD + LS | Plain SGD |
|---|---|---|---|---|
| a − b | 30% | 400 | 600 | 700 |
| a − b | 20% | 600 | 2,200 | never (final 0.955) |
| a · b | 30% | 600 | 700 | 800 |
| a · b | 20% | 600 | 2,200 | 3,300 |
| a² + b² | 30% | 400 | 400 | 800 |
| a² + b² | 20% | 600 | 1,200 | never (final 0.973) |

*Table 9. Single seed; not replicated.*

**MNIST, 1,000 training examples** (factored implementation, MLP 784-512-512-10, SGD lr 0.03, batch 128, 200 epochs; `results/e2/*_pilot.json`):

| Setting | Ordinary SGD | EDL α = 0.10 | EDL α = 0.25 | EDL α = 0.50 | Identity control α = 0.25 |
|---|---|---|---|---|---|
| Clean labels, final (best) test | 0.900 (0.900) | 0.900 (0.901) | 0.841 (0.900) | 0.750 (0.909) | 0.898 |
| 40% label noise, final (best) test | 0.647 (0.812) | 0.459 (0.820) | 0.509 (0.829) | — | — |

*Table 10.* There was no clean-data gain. With noisy labels, EDL's *final* accuracy is worse.

The linearized model predicts that labels other examples cannot explain have a persistent discounted residual, so EDL keeps pushing them into memory: windup. This "predicted" reading is post hoc. The windup analysis was written before the MNIST runs (`docs/01` §3b), but no MNIST-specific prediction was registered.

**MNIST with large initialization**, a regime where generalization is reported to lag [3] (1k examples, MLP 3×200, init ×4, SGD lr 1e-3, wd 0.1, 8k steps; `results/e6/*.json`):

| Method | Ordinary SGD | EDL α = 0.05 / 0.10 / 0.20 | Identity control | SGD + LS 0.1 |
|---|---|---|---|---|
| Final test | 0.897 | 0.898 / 0.899 / 0.900 | 0.897 | 0.904 |

*Table 11.* There was no gain. Under SGD this setup showed only a mild lag: test rose from 0.871 at step 1,000 to 0.897 at step 8,000.

**The α threshold across architectures.** `experiments/a2_lambda_init.py` measured λ_min(C₀) at initialization (`results/a2/lambda_init.json`):

| Model | λ_min(C₀) | 0.6·λ_min | Observed |
|---|---|---|---|
| Tied MLP (main task), 30% train | 0.409 | 0.245 | α = 0.25 works; 0.5 unstable |
| Tied MLP, 20% / 15% train | 0.443 / 0.480 | 0.27 / 0.29 | α = 0.25 works |
| Untied-embedding MLP | 0.411 | 0.246 | Factored implementation: α = 0.25 failed (final 0.012); α = 0.1 reached 99% at 700 |
| MNIST MLP, 1k examples | 0.043 | 0.026 | α ≥ 0.25 degraded late; α = 0.1 gave no gain |
| One-layer transformer, d = 128 / 64 | −1.5e-6 / −7.0e-6 (numerically zero) | — | EDL never run |

*Table 12.*

**Hypothesis (untested):** "α ≈ 0.6·λ_min(C₀)" is a usable rule. It fits the tied MLP and is consistent with the MNIST null result, but it **fails** for the untied MLP in the factored implementation.

**An exact (non-factored) implementation of the untied MLP** finished two runs before the work was stopped (`results/e5/untied_*_exact.json`):
- EDL at α = 0.1 reached 99% at step 700.
- The same trainer at α = 0 reached 99% at step 1,100.

The decisive run, exact α = 0.25, was killed when the work stopped. So it is unknown whether that failure came from the factored approximation or from the theory.

**Adaptive α = κ·λ_min(C_t)** (κ = 0.5; two runs, `results/e1/*_adapt.json`). α started near 0.20–0.22 and collapsed to 0.01–0.02 once generalization began.

| Train fraction | Adaptive α | Fixed α = 0.25, dev seed |
|---|---|---|
| 30%, steps to 99% | 600 | 400 |
| 20%, steps to 99% | 2,800 (90% at step 800) | 600 |

The planned κ = 0.75 runs and the 15% run were never executed.

**Transformers.** No EDL run on a transformer exists.
- **Plain SGD cannot train it:** a one-layer, LayerNorm-free transformer [2] failed to fit the training set at any of 13 SGD settings (lr 0.1–10, wd 0.003–0.1; `base_tf_frac0.3*.jsonl`). EDL's exact attribution needs an optimizer that is linear in the gradient.
- **AdamW** grokked at step 20,600.
- **A linear-in-gradient substitute exists:** Adam warmed up for 1,000 steps and then *frozen*, so its preconditioner no longer changes, grokked at step 23,000. Freezing at step 100 or 300 failed (`base_tf_fadam.jsonl`).
- **Not yet done:** EDL on top of that frozen optimizer. The d = 64 baselines were killed and their output file is empty (`base_tf64.jsonl`).

## 8. Failures and limitations, in one place

**Failures**
1. **Optimizer incompatibility.** The exact per-example bookkeeping is sound only for optimizers linear in the gradient. EDL diverged under AdamW. No principled Adam variant was found; a frozen preconditioner is a workaround that was never combined with EDL.
2. **The original principle was wrong.** θ − u_i is not a leave-one-out network, and the α = 1 meter failed its pre-registered test. What survived is an empirical α ≈ 0.25 and a kernel-level reinterpretation.
3. **Label noise.** EDL is harmful there: it ends lower and memorizes noisy labels.

**Limitations**
4. **Scope.** The positive evidence comes from one task family, one model family, full-batch training and one GPU. The generality checks have one seed each.
5. **Compute.** It is not matched. A 6k-step EDL run took about 2–10 minutes against a few minutes for a 30k-step baseline, on a shared GPU. The storage is N × (number of parameters), which is infeasible beyond toy sizes without factored approximations, and those changed the stable α.
6. **α sensitivity.** Stability depends on α relative to a spectrum that changes during training and with the parameterization.
7. **Development-seed exploration was extensive** before the pre-registration. Fresh seeds mitigate, but do not remove, the risk that the method and baselines were shaped by seed-0 idiosyncrasies.
8. **Re-implemented baselines.** Grokfast, ⊥Grad and Muon-style are our own re-implementations in a setting their authors did not tune for. Their numbers here say little about the published methods.

## 9. What this experiment established, and what it did not

**Established, with the evidence above**
- In modular-arithmetic grokking with a small MLP and full-batch SGD, computing each example's gradient at θ − 0.25·u_i reached high test accuracy in fewer *optimizer steps* than every tuned baseline tried. This held on four pre-registered fresh seeds, including at 15% train, where plain SGD and AdamW never generalized in our budgets.
- The effect required the example's *own* echo; a same-size random-identity perturbation gave no gain.
- There is an instability boundary in α. Its location is consistent with the smallest eigenvalue of the normalized per-example gradient Gram matrix, in that one model.

**Interpretations (plausible, not proven)**
- EDL works because the discounted point is "test-like", so its update approximates a held-out-loss gradient (supported by the meter calibration and the alignment probe).
- The noise failure and the late windup reflect the K − αD instability.
- Parameter-space removal matters beyond a logit-level correction (supported by one comparison).

**Unverified hypotheses**
- "α ≈ 0.6·λ_min(C₀)" as a tuning-free rule.
- The cause of the untied-MLP discrepancy.
- Whether EDL helps any transformer, any task beyond modular arithmetic, or any regime where generalization does not lag memorization.

**Novelty: claimed only as a search result.** During the project, web searches for training methods that evaluate a per-example gradient at the parameters minus that example's own accumulated update found nothing matching. Related work exists:
- training-data attribution uses such quantities *after* training [10–13];
- MAT uses separately trained held-out models [7];
- agreement filters drop conflicting gradients [8, 9];
- SAGA stores per-example *gradients* [17];
- SAM evaluates gradients at adversarial points [18];
- PRESS / jackknife residuals are used for model selection [19].

The search queries themselves were not saved. A dedicated literature review would be needed before any novelty claim.

**Why the work stopped.** The record shows the author halted all running jobs during the generality phase. At that moment the exact untied-MLP α = 0.25 run and the d = 64 transformer baselines were running, and neither left results. The artifacts do not record the reason for stopping.

**Future work (not performed)**
1. A compute- or wall-clock-matched comparison against SGD + label smoothing.
2. The exact untied α = 0.25 run, to separate approximation error from theory.
3. EDL on a transformer with a frozen-preconditioner optimizer, given that λ_min(C₀) ≈ 0 there.
4. Anti-windup caps for noisy labels. A `cap` option exists in the code but was never run.
5. Multi-seed replication of the other-operation results.
6. A principled per-example attribution for adaptive optimizers.
7. Testing whether the discounted-point "meter" is useful as a training-time generalization estimate.

## 10. Reproducing the recorded numbers

These commands appear in the repository's README and docs. They were **not re-run** for this post.

```bash
python experiments/e1_loo_grok.py --opt sgd --lr 1.0 --wd 0.02 --mode loo --alpha 0.25 --frac 0.3 --seed 1 --steps 6000 --every 200
```

```bash
python experiments/base_grok.py --method adamw --opt sgd --lr 2.0 --wd 0.01 --ls 0.3 --frac 0.3 --seed 1 --steps 30000 --full
```

```bash
python experiments/analyze_conf.py
```

`--mode loo` is EDL. `--method adamw --opt sgd` is plain SGD; the method label is a naming quirk of the baseline script.

## References

1. A. Power, Y. Burda, H. Edwards, I. Babuschkin, V. Misra. *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* arXiv:2201.02177, 2022. https://arxiv.org/abs/2201.02177
2. N. Nanda, L. Chan, T. Lieberum, J. Smith, J. Steinhardt. *Progress Measures for Grokking via Mechanistic Interpretability.* ICLR 2023. https://arxiv.org/abs/2301.05217
3. Z. Liu, E. J. Michaud, M. Tegmark. *Omnigrok: Grokking Beyond Algorithmic Data.* ICLR 2023. https://arxiv.org/abs/2210.01117
4. J. Lee, B. G. Kang, K. Kim, K. M. Lee. *Grokfast: Accelerated Grokking by Amplifying Slow Gradients.* arXiv:2405.20233, 2024. https://arxiv.org/abs/2405.20233
5. L. Prieto, M. Barsbey, P. A. M. Mediano, T. Birdal. *Grokking at the Edge of Numerical Stability.* ICLR 2025. https://arxiv.org/abs/2501.04697
6. A. S. Pasand, E. Dohmatob. *Egalitarian Gradient Descent: A Simple Approach to Accelerated Grokking.* arXiv:2510.04930 (ICLR 2026). https://arxiv.org/abs/2510.04930
7. R. Bayat, M. Pezeshki, E. Dohmatob, D. Lopez-Paz, P. Vincent. *The Pitfalls of Memorization: When Memorization Hurts Generalization.* ICLR 2025. https://arxiv.org/abs/2412.07684
8. G. Parascandolo, A. Neitz, A. Orvieto, L. Gresele, B. Schölkopf. *Learning Explanations That Are Hard to Vary.* ICLR 2021. https://arxiv.org/abs/2009.00329
9. F. Chaubard, D. Eddy, M. J. Kochenderfer. *Beyond Gradient Averaging in Parallel Optimization: Improved Robustness through Gradient Agreement Filtering.* arXiv:2412.18052, 2024. https://arxiv.org/abs/2412.18052
10. P. W. Koh, P. Liang. *Understanding Black-box Predictions via Influence Functions.* ICML 2017. https://arxiv.org/abs/1703.04730
11. G. Pruthi, F. Liu, S. Kale, M. Sundararajan. *Estimating Training Data Influence by Tracing Gradient Descent.* NeurIPS 2020. https://arxiv.org/abs/2002.08484
12. S. M. Park, K. Georgiev, A. Ilyas, G. Leclerc, A. Madry. *TRAK: Attributing Model Behavior at Scale.* ICML 2023. https://mlanthology.org/icml/2023/park2023icml-trak/
13. J. Bae, W. Lin, J. Lorraine, R. Grosse. *Training Data Attribution via Approximate Unrolling.* NeurIPS 2024. https://arxiv.org/abs/2405.12186
14. A. Jacot, F. Gabriel, C. Hongler. *Neural Tangent Kernel: Convergence and Generalization in Neural Networks.* NeurIPS 2018. https://arxiv.org/abs/1806.07572
15. C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, Z. Wojna. *Rethinking the Inception Architecture for Computer Vision* (label smoothing, §7). CVPR 2016. https://arxiv.org/abs/1512.00567
16. K. Jordan. *Muon: An optimizer for hidden layers in neural networks.* Blog post, Dec. 2024. https://kellerjordan.github.io/posts/muon/ (verified through secondary sources; the post itself was not opened)
17. A. Defazio, F. Bach, S. Lacoste-Julien. *SAGA: A Fast Incremental Gradient Method With Support for Non-Strongly Convex Composite Objectives.* NeurIPS 2014. https://arxiv.org/abs/1407.0202
18. P. Foret, A. Kleiner, H. Mobahi, B. Neyshabur. *Sharpness-Aware Minimization for Efficiently Improving Generalization.* ICLR 2021. https://arxiv.org/abs/2010.01412
19. D. M. Allen. *The Relationship between Variable Selection and Data Augmentation and a Method for Prediction.* Technometrics 16, 1974 (PRESS statistic; verified via secondary sources).
20. G. Hinton. *The Forward-Forward Algorithm: Some Preliminary Investigations.* arXiv:2212.13345, 2022. https://arxiv.org/abs/2212.13345
21. M. Li, Y. W. Teh, R. Pascanu. *NoProp: Training Neural Networks without Full Back-propagation or Full Forward-propagation.* arXiv:2503.24322. https://arxiv.org/abs/2503.24322
