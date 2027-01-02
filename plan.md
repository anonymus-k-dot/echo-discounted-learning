# plan.md — plans, status and open work

This file is the single record of every plan in this project: what was planned, what happened, and what is still open.

**Rule for anyone continuing the work (human or AI agent).**
- Before starting new work, add an entry under [Plan history](#plan-history) with:
  - the date;
  - the goal;
  - what will be run;
  - what would count as success or failure.
- When the work ends, record the outcome and link the files that hold the evidence.
- If a new script or result file is added, also update `docs/04_code_and_results_guide.md`.

Pre-registered plans (`docs/01` §5, `docs/02`) stay frozen in their own documents; this file links to them and never edits them.

---

## Current status (as of 2027-01-02)

| | |
|---|---|
| **Compute analysis** | [Plan 8 results](docs/05_compute.md). Arithmetic savings are possible. The paired MNIST diagnostic failed the time criterion. |
| **Latest theory** | [Plan 25](docs/22_redundancy.md). Source pooling preserves the full-batch trajectory under weight-preserving copy splits. Centering cancels common histories but can leave biased predictions and unstable echoes. No change to the training algorithm. |
| **Latest diagnostic** | [Plan 26](docs/23_gate_return.md). A source's history changed peer ReLU gates in a fixed B1 replay. The immediate response was small. Accumulating responses without feedback produced a large opposing signal. Training benefit is unknown. |
| **Last forecast experiment** | 2026-12-30. [Gradient forecasts](docs/20_forecast.md). Gradient geometry distinguished broad settings but failed both predictive criteria. The simpler setting lookup performed better. |
| **Paper scope** | [Direct comparisons](docs/24_comparison.md) show higher validation accuracy per update on grouped addition. Neither the reliability nor the B1 efficiency criterion passed. |
| **Main result** | Done. The pre-registered confirmatory test passed 6/6 criteria on 4 fresh seeds (`docs/02`, `docs/03` §3). |
| **Generality** | Replicated on [three additional modular tasks](docs/16_operations.md) with the same MLP. No consistent MNIST efficiency benefit or advantage on the tested one-layer transformer (`docs/03` §8). |
| **Write-up** | [Author versions and upload guide](output/submission/README.md). Both the [preprint](output/submission/arxiv/main.pdf) and [journal manuscript](output/submission/journal/main.pdf) preserve the negative decisions. The [original anonymous draft](output/pdf/edl.pdf) remains available. |
| **Running jobs** | None. Plan 31 is complete. |
| **Repository** | Branch `main`. The initial experiments and their registration were committed together in `ab4a493`. Git history does not establish their order. |

### Where to find things

| Need | File |
|---|---|
| What the method is, and the headline result | `README.md` |
| Full results, mechanism evidence, failures, generality, corrections | `docs/03_echo_discounted_learning.md` |
| Every module, script and result file; how to re-run each number | `docs/04_code_and_results_guide.md` |
| Plans, decisions, open work | this file |
| Pre-registered predictions and their outcomes | `docs/01` §5 and §7; `docs/02` |
| Claim-by-claim evidence audit | `blog/evidence-checklist.md` |

---

## Plan history

### Plan 0: goal and bar (2026-10-22). Done.
- **Goal.** A new learning principle, not a new optimizer, schedule or regularizer. It had to be derived from a stated limitation, beat tuned baselines with seeds and controls, and have its failures reported.
- **Output.** `docs/00`: map of prior art, derivations C1–C7 showing most candidates collapse onto known methods, and the targeted limitation ("self-echo").
- **Evidence.**
  - Testbed timing: `experiments/diag_grok_baseline.py` → `results/diag_grok_sweep.txt`; `results/base_grok_frac0.3.jsonl`.
  - Readout diagnostic: `experiments/diag_grok_readout.py` → `results/diag_grok_readout_seed0.json`.

### Plan 1: LOOP, with pre-registered predictions P1–P5 (2026-10-22). Done; failed as registered.
- **Plan.** `docs/01` §1–§5, written before any LOOP result. AdamW, α = 1, modular addition, seed 0.
- **Outcome** (`docs/01` §7):
  - AdamW with α = 1 diverged (loss up to about 3e16). P2–P5 could not be evaluated as registered.
  - P1 (the meter tracks test accuracy) failed under both AdamW and SGD.
  - With SGD + momentum and α < 1 there was a speed-up:
    - α = 0.25 reached 99% test at step 600;
    - plain SGD took 1,600 steps;
    - the identity control took 1,700;
    - α ≥ 0.5 was unstable.
  - The principle was revised. θ − u_i is not a leave-one-out network. The method is gradient descent with the tangent kernel's diagonal reduced by α (`docs/01` §7.5). It was later renamed EDL.

### Plan 2: A1, stability boundary α* ≈ λ_min(C) (2026-10-22). Done; consistent.
- **Prediction.** `docs/01` §7.5.
- **Run.** `experiments/a1_ntk_spectrum.py` → `results/a1/ntk_spectrum_frac0.3_s0.json`.
- **Outcome.** λ_min(C) is about 0.40 on the memorization plateau. That lies between the stable α = 0.35 and the unstable α = 0.5. It collapses to about 0.015 after generalization (`docs/03` §2).

### Plan 3: baseline search on seed 0 (2026-10-22). Done.
- **Runs.** `experiments/base_grok.py` → `results/base_grok_*.jsonl`. Methods: AdamW, Grokfast, ⊥Grad, Muon-style, a plain-SGD grid, SGD + label smoothing, and function-space EDL.
- **Outcome.** SGD + label smoothing (lr 2.0, wd 0.01, ls 0.3) was by far the strongest baseline at low train fractions. This triggered Amendment A (Plan 4).

### Plan 4: confirmatory pre-registration (2026-10-22). Done; 6/6 pass.
- **Plan.** `docs/02`, frozen on seed 0 before seeds 1–4 were ever run. Amendment A rewrote the criteria against SGD + label smoothing before any confirmatory run.
- **Runs.**
  - EDL and identity control: `e1_loo_grok.py ... --tag _conf` → `results/e1/*_conf.json`.
  - Baselines: `base_grok.py` → `results/conf/baselines.jsonl`.
  - Evaluation: `analyze_conf.py` → `results/conf/criteria.txt`.
- **Outcome.** All six criteria pass on 4/4 seeds (`docs/02` Results, `docs/03` §3).
- **Dropped.** The AdamW confirmatory baseline in the original `docs/02` table was removed by Amendment A and never run.

### Plan 5: generality phase (2026-10-22). Stopped; incomplete.
Details are in `docs/03` §8.

| Item | Status | Result and file |
|---|---|---|
| Other operations (a − b, a·b, a² + b²) | done, 1 seed | EDL fastest at 20% train. `results/e1/*_gen.json`, `results/base_gen.jsonl` |
| MNIST, 1k examples, clean and 40% label noise (factored trainer) | done, 1 seed | No gain on clean labels; harmful with noise. `results/e2/*_pilot.json` |
| MNIST with large initialization (Omnigrok-style) | done, 1 seed | No gain. `results/e6/`, `results/e6_dev.jsonl` |
| λ_min(C₀) across architectures (tests the "α ≈ 0.6·λ_min" rule) | done | The rule fits the tied MLP and fails the factored untied MLP. `results/a2/lambda_init.json` |
| Untied MLP, factored trainer | done | α = 0.1 works; α = 0.25 fails. `results/e3/` |
| Untied MLP, exact trainer, α = 0.1 and α = 0 | done | 700 vs 1,100 steps to 99%. `results/e5/untied_*_exact.json` |
| **Untied MLP, exact trainer, α = 0.25** | **killed; no result** | Would show whether the factored failure came from the approximation or the theory |
| Adaptive α = κ·λ_min(C_t), κ = 0.5, at 30% and 20% | done | Worse than fixed α = 0.25. `results/e1/*_adapt.json` |
| **Adaptive α with κ = 0.75; κ = 0.5 at 15%** | **planned; never run** | — |
| Transformer baselines, d = 128 (SGD, AdamW, frozen Adam) | done | SGD cannot fit the training set. AdamW: 99% at 20,600. Frozen Adam (frozen at step 1,000): 23,000. `results/base_tf_*.jsonl` |
| **Transformer baselines, d = 64** | **killed; empty file** | `results/base_tf64.jsonl` |
| **EDL on a transformer** | Unrun in October | See Plan 20 for the December follow-up. |
| e4: generic trainer with `torch.func` / vmap | abandoned | Too slow (50 steps in 127 s). Replaced by `src/echo_layers.py` and e5 |

### Plan 6: write-up (2026-10-22). Done; local only.
- **Files.**
  - `blog/echo-discounted-learning.md`: draft post.
  - `blog/evidence-checklist.md`: every claim mapped to an artifact, plus discrepancies found between the docs and the artifacts.
- **Method.** Read-only. No experiment was run and no artifact was changed.
- **Status.** `blog/` is excluded from git (`.git/info/exclude`), so it is not in the GitHub repository. Plan 7 moved its substantive content into tracked files.

### Plan 7: documentation audit for handover (2026-11-28). Done.
- **Goal.** Every plan, result, decision and open item is in a tracked file, so the project can be handed over from the repository alone.
- **Changes.**
  - Created this file, `docs/04_code_and_results_guide.md` and `CLAUDE.md`.
  - Added `docs/03` §8 (generality results). §8 had been promised and cited as §8.2, but was never written.
  - Added `docs/03` §9 (corrections, and results that were in `results/` but not in any doc).
  - Appended post-hoc notes to `docs/02`. The frozen sections were not changed.
  - Corrected the speed-up figures and completed the file tables in `README.md`.
- **Not done.** No experiment was run and no result file was changed.

### Plan 8 — Can EDL use less total computation and finish earlier? (2026-12-27)
- **Goal.** Derive arithmetic, storage and elapsed-time break-even conditions at equal quality for SGD, full echoes and factored SGD echoes. Focus on images.
- **Checks.** Recount existing modular and MNIST runs. Check a reduced factored formula against dense operations and the existing trainer. Time matched, warmed SGD and EDL updates on fixed image-shaped batches, including state maintenance. Keep any reduced formula inside the diagnostic. No trainer edits or hyperparameter search.
- **Image diagnostic, specified after reading old E2 curves and before new runs.** Use the E2 architecture and optimizer, α = 0.1, 1,000 balanced examples and 10,000 disjoint validation examples from the MNIST training pool. Pair seeds 1–4 across conventional SGD with and without smoothing 0.1 and reduced factored EDL. Measure 200 epochs. Log every 5 epochs, including evaluation time. Compare first and three-consecutive-checkpoint crossings of 85%, 88%, 89% and 90%, with 89% sustained as the main diagnostic. Count failures. No test-set selection or inference about all optimizers.
- **Decision.** A workload wins only if total operations to the same quality are no higher and elapsed time is lower. A cost projection or a step microbenchmark can establish feasibility thresholds only. Report failures and incomplete evidence explicitly.
- **Outcome.** Done. A reduced dot product matched the factored SGD recurrence. Sustained 89% validation accuracy took a median 30 epochs for every method. EDL was slower than both baselines on all four splits. Synthetic RGB inputs were used for timing only. [Derivation](docs/05_compute.md) · [Diagnostic](experiments/compute_check.py) · [Evidence](results/compute_v1_mnist_w512x2_b128_lr0.03_wd0.0005_m0.9_a0.1_s1-4_e200.json).

### Plan 9 — When can full EDL be switched off? (2026-12-27)
- **Goal.** Find a contiguous EDL window which retains the update advantage and saves elapsed time and modeled arithmetic on modular addition. Use the 20% split where EDL beat label smoothing in steps on all four historical seeds. Use the original p=97 tied MLP, full batch, α=0.25, SGD momentum 0.9, lr 1, wd 0.02. No echo costs outside the window. Start the echo empty and carry momentum across switches.
- **Screen.** Seed 0. Try starts after 0, 200 and 500 ordinary updates and durations 50, 100, 200, 300, 400, 500 and 600. Branch shared prefixes into SGD tails and, separately, the historical label smoothing recipe (lr 2, wd 0.01, smoothing 0.3). Compare plain SGD, continuous EDL and smoothing throughout. Use up to 1,600 updates for window screening. Allow 4,000 for the conventional controls. Keep validation and test halves disjoint. Development uses validation only.
- **Decision.** Check every 50 updates. Require three consecutive ≥99% validation checks after switching off, counting the switch checkpoint, then ≥99% again 200 updates later. Record time and arithmetic at the third check and delayed check. From each tail choose the shortest successful duration that beats smoothing in updates, ties by earliest completion then earliest start. If none qualify, take the best validation endpoint as a diagnostic. Recheck the next shorter duration at the same start and compare to a shifted start if useful.
- **Confirmation.** Fresh paired seeds 5–8, independent timed runs with rotated ordering, validation-based stopping, test evaluation only after decisions. Include the no-echo schedule with matching loss switch for a selected smoothing tail. Require ≥99% test at the delayed check. Report missed targets. Evaluate a schedule against continuous EDL and tuned smoothing separately. Require success and lower wall time and modeled arithmetic on ≥3/4 paired seeds versus a comparator for a joint win. Also report how much of the step advantage survives. Rates are local estimates, not universal boundaries.

### Plan 9b — Exploratory duration and switch controls (2026-12-27)
- **Reason.** After the development screen and the first fresh seed, the shortest passing duration may cost more total arithmetic than continuous EDL. The 1,600-update screen also stops short windows before the conventional baseline typically succeeds.
- **Check.** After Plan 9, replay 50, 100 and 500 initial EDL updates with a smoothed finish on the same seeds 5–8. The 500-update start had the lowest development arithmetic at the third check among successful smoothed finishes. Pair every tested smoothed switch at 50, 100, 150, 200, 400 and 500 with plain SGD until that switch (reuse the primary 200 control). Reuse the 4,000-update budget and the same criteria. Keep the primary selection fixed.
- **Decision.** Report each outcome using the Plan 9 paired rule and distinguish this exploratory follow-up from independent confirmation. Include arithmetic and time through the delayed check.

### Plan 9c — Independent check of the delayed window (2026-12-28)
- **Question.** Does moving 200 EDL updates from the beginning to updates 201–400 reproducibly help? Can a shorter delayed window retain the advantage?
- **Before running seeds 9–12.** Keep the Plan 9 protocol. Primary window 201–400 then LS. Compare against continuous EDL, LS throughout, 200 initial EDL then LS and matching SGD-to-LS controls. Examine shorter 50/100/150-update windows after the same 200 plain updates with matched switches. Use paired seeds, fresh executions and rotate run order.
- **Decision.** Report the primary schedule separately. Apply the same ≥3/4 paired joint-win rule at target and at retention. For the timing comparison count earlier validation completion in updates at fixed 200 EDL updates. Shorter durations are secondary. Preserve failures and both original cohorts.

### Plans 9–9c outcomes (2026-12-28)

- **Plan 9.** The screen selected 200 initial EDL updates then label smoothing. This cut elapsed time but failed the joint rule against continuous EDL. Moving the same exposure to steps 201–400 passed on 3/4 pairs. Plain SGD finishes missed.
- **Plan 9b.** Exploratory 500 initial EDL updates passed against continuous EDL on 3/4 pairs at target, but took longer than the delayed 200-update window. The shortest early window retained little of the step advantage.
- **Plan 9c.** Delaying the 200 updates improved update count over starting immediately on 3/4 new seeds. The joint rule against continuous EDL failed at target (2/4) and passed through retention (3/4). No schedule passed against smoothing throughout. [Report](docs/06_windows.md) · [Evidence](results/windows/) · [Commands](docs/04_code_and_results_guide.md#9-plan-9-modular-edl-windows).

---

### Plan 10 — Experiment 2, layer-selective EDL (2026-12-28)
- **Question.** During updates 201–400, which of the shared embedding (E), hidden affine layer (H) and output affine layer (O) need an echo to retain the reduced update count and beat conventional training on time and arithmetic?
- **Fixed setup.** Keep Plan 9c's 20% modular addition, initialization, full batches, α, optimizer, momentum carry, smoothing after update 400, disjoint validation and test, 50-update checks, sustained 99% plus 200-update retention and 4,000-update qualification budget. Evaluate all seven nonempty masks and the empty mask. Store and update only selected echoes, including biases. All weights always learn. Test the masked recurrence against per-example autograd and the full mask against the original. Keep historical trainers unchanged.
- **Controls.** Rerun smoothed SGD throughout, plain SGD for 200 then smoothing, plain SGD for 400 then smoothing (empty mask), and tuned plain SGD (lr 2, wd 0.01). Independent warmed, synchronized runs with order rotated across paired seeds 13–16 then 17–20. No schedule tuning. Capture time, dense arithmetic estimates, active cost and echo bytes. No comparison against historical seconds.
- **Decision.** A mask preserves the full window's step advantage on a seed when it passes, full EDL passes and beats the matched empty mask, and the mask retains at least 80% of that step saving. Use only finite successful pairs for ratios. For a joint win require passing and lower time and no more modeled arithmetic on the same seed against the fastest successful conventional control. Report the comparison to each baseline too. Require at least 3/4 in each cohort for a repeatable result, and count joint preservation and speed on the same seeds. If controls fail, report coverage and avoid treating a censored time as a measured win. Use the later retention checkpoint as a sensitivity check.

- **Outcome.** [Experiment 2](docs/07_layers.md) completed all 88 CUDA trials. HO preserved 75.7% of EHO's update savings by paired median and cleared 80% on 1/4 in each cohort. EHO used a median 31.9% less modeled arithmetic than the fastest successful conventional control per seed and took 1.88× as long. No mask achieved the combined win on any seed at either endpoint. [Records and numerical checks](results/layers/) · [Replay](docs/04_code_and_results_guide.md#10-plan-10-layer-ablations).

---

### Plan 11 — Experiment 3, bounded factored echoes (2026-12-28)

- **Question.** Can we keep E exact, store only bounded per-example factors for H and O during 201–400, average under 6.63 ms per update including setup and checks, and preserve full EDL's learning and arithmetic benefits?
- **Design.** Retain Plan 10 optimizer, switches, task, stopping and independent timing. Test FIFO histories of 4, 8, 16 and 32 outer products and 1, 2, 4, 8 and 16 consecutive blocks spanning the window. Each block stores a decay-weighted mean input and discounted sum of output gradients. Keep biases exact. Verify against explicit dense reconstructions including eviction, block boundaries and untruncated equivalence. Count forward and backward factor products and maintenance.
- **Screen.** Use seed 0 validation only, with LS400 and full EHO anchors. For each family select the fastest to sustained target among runs passing validation retention, below 6.63 ms, retaining ≥80% of EHO's step savings vs LS400 and using no more modeled work than EHO. If none qualify, take the fastest to target among retained runs below budget, then the highest step saving among validation passes under the timing limit, then the fastest validation pass. Report any fallback as diagnostic.
- **Confirmation.** On seeds 21–24 and 25–28 run both picks, EHO, LS400, LS200, LS0 and SGD2 from scratch in rotating order. Require on the same seed a delayed validation and test pass, window mean below 6.63 ms, ≥80% of the positive EHO update saving vs LS400 and modeled work ≤ EHO. Separately require faster end-to-end time and no more work than the fastest successful conventional control. Demand ≥3/4 in each cohort for repeatability. Failed comparators cannot certify a win. Report paired savings and sensitivity through retention. If a method beats the conventional runs, also check matched analytic SGD for both the candidate's plain phases and conventional training to test implementation dependence.

---

### Plan 11a — missing development anchor (2026-12-28)

- Seed 0 LS400 missed the validation threshold by 4,000 updates. Preserve that screen as diagnostic and use the first subsequent seed in 1–4 with two passing anchors and positive full EDL savings, running the whole grid on each attempted seed. The selection rule and confirmation seeds remain unchanged. No test results enter selection.

### Plan 11b — matched implementation check (2026-12-28)

- Retest the selected block method against EHO and all four conventional schedules on the same paired seeds with an analytic full-batch SGD backward pass and precomputed targets for every plain phase. Also include the FIFO pick. Use the same grid and decision rules. Compare the analytic step with autograd for both losses. This secondary timing check shares the seeds and uses new trajectories, so do not pool it with the primary study or call it independent replication.

### Plans 11–11b outcomes (2026-12-28)

- Seed 1 selected B1 and diagnostic F16. All 22 screening and 112 paired runs completed. B1 passed the combined rule on 4/4 and 4/4 primary seeds, with a median 35.4% time saving and 42.1% modeled work saving against the fastest passing conventional method per seed. F16 never retained 80% of the update savings on confirmation.
- Matched analytic SGD gave 3/4 combined wins in each cohort. Seed 23 lost on time. Seed 26 missed the delayed test threshold. These are replays on the same seeds. [Report](docs/08_factors.md) · [Records](results/factors/) · [Commands](docs/04_code_and_results_guide.md#11-plan-11-bounded-factored-echoes).

---

### Plan 12 — Experiment 4, repeated timing on fresh seeds (2026-12-28)

- **Question.** Does the fixed B1 method from Plan 11 consistently reach the same generalization target in less elapsed time and with strictly less modeled arithmetic than conventional training?
- **Design.** Run B1, LS0, LS200, LS400 and SGD2 using the unchanged analytic Experiment 3 implementation on 20% modular addition. Use fresh paired seeds 1001–1004 and 1005–1008. Five interleaved rounds of independent training from initialization, rotating seed and method order so every method occupies every position once per seed. Warm up, synchronize timings and repeat the same 99% validation streak, delayed validation and test requirement, 4,000-update limit and arithmetic accounting. No tuning or restarts to remove outliers.
- **Decision.** Each seed counts once. Require B1 to qualify in at least four of five attempts, with strictly lower median seconds and modeled work to target than the fastest qualifying conventional schedule by median seconds for that seed. Use medians of successes only and the same four-pass minimum for conventional eligibility. Also require a joint win in ≥3/5 rounds against the fastest passing conventional run in that round, with any missing comparison counted as a non-win. Require ≥3/4 seeds in each cohort for consistency. Report every failure, all-round wins, individual controls, separate fastest and least-work baselines, sensitivity through retention, paired ratios and timing spread. Keep actual time and estimated arithmetic separate.

---

### Plan 12a — arithmetic cross-check (2026-12-28)

- During the timing study, add a separate untimed check to run once the GPU is free. Use PyTorch's operator counter on seed 1001 for ordinary, smoothed and B1 updates and the periodic evaluation. Reconstruct every recorded dense count from those operator totals. Require agreement with the matrix-product portion of the training estimator. Leave the primary decision rule unchanged. State omissions and avoid interpreting operator estimates as hardware measurements.

### Plans 12–12a outcomes (2026-12-28)

- Completed 200 runs. All 40 B1 trials passed. B1 won on both time and modeled work in 39/40 comparisons at target and 38/40 through retention. Both endpoints passed on 4/4 seeds in each cohort. Median paired savings at target were 34.7% in time and 42.7% in modeled work. The untimed operator check reproduced the dense component of 11,415 checkpoints. [Report](docs/09_repeat.md) · [Evidence](results/repeat/) · [Replay](docs/04_code_and_results_guide.md#12-plan-12-repeated-timing).

---

### Plan 13 — Experiment 5, one-block EDL on images (2026-12-28)

- **Question.** Can B1 beat conventional SGD on both time and modeled work to the same sustained accuracy on MNIST, while preserving held-out accuracy? Change the task, use shuffled minibatches and keep the two hidden layers from Plan 8. No tuning on test data.
- **Design.** Pair seeds 2001–2004 and 2005–2008, each with 10,000 held-out validation images and balanced training sets of 1,000 or 10,000. Center with each training mean. Use the official test set only for scoring. Train a 784–512–512–10 ReLU MLP for 50 epochs, 20 equal batches per epoch (50 and 500), learning rates 0.03 and 0.10 respectively, momentum 0.9, decoupled decay 0.0005. All methods use the same analytic SGD implementation, initialization and minibatch order. Run three interleaved rounds with rotated order.
- **Methods.** B1 with α=0.25 in updates 201–400 is the direct transfer. Also test an early window at 41–160 because image learning may precede update 201. Each starts with plain SGD and switches to smoothing 0.1 after its window. Compare both separately with plain SGD, smoothing throughout and matched no-echo switches after updates 160 and 400. All schedules are fixed in advance. Reuse fixed first-layer inputs and accumulate per-image discounted sums and mean inputs at later layers. Check against explicit outer products, including out-of-order revisits, and verify the plain step against autograd.
- **Decision.** Require three consecutive end-of-epoch validation checks ≥89% (1k) or ≥96% (10k) by epoch 45, then validation and test at or above target five epochs later. No backdating. Record official test accuracy after all 50 epochs too. Count no speed win before an echo has affected training. Require B1 success and a strict time and modeled arithmetic win versus the fastest successful control together with delayed and final test accuracy within 0.5 percentage points of that control. A seed win needs this in at least two of three rounds plus lower median time and work and the same accuracy margins against the fastest eligible control by median time (≥2 passes each). Require ≥3/4 seed wins in each cohort at each size for the same B1 schedule. Report individual controls, matched switches, accuracy versus the best final control, failures and fixed-budget costs. Treat absent comparators as non-wins. Keep all outliers. No image-general claim from a single dataset.

---

### Plan 13a — timing and arithmetic diagnostics (2026-12-28)

- Early 1k runs reached target before the direct window. Count these explicitly and use the saved validation traces for a secondary threshold check at 90% and 91% (1k), 97% and 97.5% (10k). Require the same streak and five-epoch validation retention, with no test claim for these extra checkpoints. Keep the primary comparisons unchanged. After timing, verify matrix-product counts with PyTorch and compare full-budget arithmetic and time, including validation separately from training products.

### Plan 13b — interpret the image timing gap (2026-12-28)

- Using the existing trials only, quantify the early window's break-even cost per update at the observed learning curve. Compare the allowance to measured B1 and matched SGD costs. Treat this as a post-hoc timing diagnostic, keep the decision unchanged and count independent seeds behind secondary validation thresholds.

### Plans 13–13b outcomes (2026-12-28)

- Completed 288 MNIST trials. All 96 B1 runs met the absolute delayed checks. Both windows at both sizes kept final test accuracy within the 0.5-point margin on all seeds. Neither won the combined comparison on any seed. The higher 97% validation threshold produced one additional passing split for B1. Matrix counts and modeled vector terms matched 14,400 recorded epochs. [Report](docs/10_image_b1.md) · [Records](results/image_b1/) · [Replay](docs/04_code_and_results_guide.md#13-plan-13-one-block-mnist).
- Early B1 at 10k averaged 1.107 ms per active update by median, above the 0.752 ms median break-even allowance. Only three seeds used less modeled work than the fastest eligible baseline. Lower latency alone cannot recover the required consistency.

---

### Plan 14 — Experiment 6, is one-block compression hiding an image learning gain? (2026-12-28)

- **Question.** Does replacing B1's product of averages with the full sum of per-visit outer products recover a repeatable reduction in updates to held-out quality?
- **Fixed design.** Keep Plan 13 splits, targets, optimizer, α, model, batch sizes, orders, schedules, 50 epochs and delayed and final checks. Replay seeds 2001–2008 and separately confirm on 3001–3008. Run both windows (41–160 and 201–400), full and B1, alongside LS8, LS20, LS0 and plain SGD on each seed and size. Use one trajectory per condition. Compare learning, not instrumented runtime. Check replay against Experiment 5. The fixed pixel layer and bias sums are exact. Keep every visit separately for full hidden and output matrix products. Compare with dense per-example autograd and verify common prefixes.
- **Mechanism.** On the same weights and identical visit history, measure differences in forward and backward corrections, the batch gradient and the change from ordinary SGD. Separate these local differences from trajectories trained under each rule. Report matched validation curves after the third active visit (the first possible difference) and delayed and final test accuracy.
- **Decision.** A rescue requires successful full EDL to reach the original three-check target at least one epoch earlier than B1 and the fastest successful conventional schedule, retaining delayed and final test accuracy within 0.5 percentage points of both. Require successful comparators, a hit after compression could matter and ≥3/4 wins in each four-seed half of both panels for a repeatable result. Count ineligible pairs and failures separately. Also report full versus B1 alone, versus the matched loss switch and any effect when the original target comes too early. No retuning or conclusions about image tasks in general.

---

### Plan 14a — higher-target sensitivity (2026-12-28)

- The original 1k direct replays all reached target before compression could change the gradient. Apply Plan 13a's existing 90% and 91% (1k), 97% and 97.5% (10k) validation-only thresholds to the recorded curves, preserving the five-epoch retention check. Report full-only and B1-only passes and changes in qualifying epochs on common passes. Do not rescore test data, change the main rule or use these diagnostics for tuning.

### Plans 14–14a outcomes (2026-12-28)

- Completed 256 trajectories. All 64 primary comparisons tied in qualifying epoch, including 50 where the third active visit could affect qualification. Neither representation consistently beat the earliest qualifying control. Full and B1 each won seven earlier crossings across secondary thresholds. The median batch gradient error on full-trained histories was 0.273%. [Report](docs/11_echo_compare.md) · [Evidence](results/echo_compare/) · [Replay](docs/04_code_and_results_guide.md#14-plan-14-full-versus-one-block-echoes).

---

### Plan 15 — Experiment 7, does the echo correction point downhill on unseen examples? (2026-12-28)

- Run eight fresh seeds 4001–4008 per setting. Keep the Experiment 4 modular addition B1 window (201–400, 20% split, 4,000 updates) and Experiment 5 MNIST 1k/10k early (41–160) and direct (201–400) windows, 50 epochs. Pair each with the identical loss and optimizer schedule without echoes. Use the first half of the shuffled validation set only for diagnostics and the second half only for outcomes. No test scoring or tuning.
- On every active update compare B1 and plain gradients from identical weights, batch and incoming momentum on the B1 path. Measure cosine of B1 minus plain with the independent unsmoothed validation gradient, its size relative to plain, predicted loss gain and actual validation loss advantage of the two alternative next steps. Exclude the first history-free visit from directional averages. Inspect four equal parts of the informative interval. Before, during and after the window track ordinary gradient alignment, training fit and independent accuracy and loss on both trajectories at regular checkpoints. Inactive corrections are zero with undefined direction.
- Primary hypothesis is an immediate downhill advantage on addition. Require positive mean correction cosine and positive mean realized one-step gain together on at least 7/8 addition seeds, plus higher panel medians of both than in each MNIST setting. Otherwise reject that explanation for these schedules. Separately check for delayed benefits via the paired switch-off, later curves and first three consecutive outcome checks at 99% (addition every 50 updates), 89% or 96% (images every epoch). Report misses and ties. Seeds are the replication unit. This is a mechanism diagnostic, not a timing or test-set claim.

---

### Plan 15a — diagnostic decomposition (2026-12-28)

- After seeing the first addition trajectory, check whether the correction merely rescales the plain gradient. Recover the signed contribution parallel to the plain gradient and the orthogonal remainder from recorded norms and cosines. Report each in units of correction norm times validation norm. Also compare the plain and corrected gradients' own alignment. Exploratory only, no changes to the training, endpoint or primary test.

---

### Plans 15–15a outcomes (2026-12-28)

- The primary criterion passed across 40 matched pairs with 6,072 nonzero corrections. All eight addition seeds improved in gradient direction. On all four image schedules all eight seeds saw slightly weaker directional alignment despite positive average one-step gains. Addition saved 1,200 updates by median on seven common passes, plus one B1-only pass. Image medians ranged from zero to ten updates. Exploratory projection suggests a large role for the component along the plain gradient. [Report](docs/12_alignment.md) · [Evidence](results/alignment/) · [Replay](docs/04_code_and_results_guide.md#15-plan-15-validation-gradient-alignment).

---

### Plan 16 — Experiment 8, which part of the correction drives learning? (2026-12-28)

- Use fresh seeds 5001–5008 and all five Experiment 7 settings, fixed horizons, scoring splits and schedules. Compare matched conventional training, B1, parallel-only and perpendicular-only. Clone the shared prefix including momentum. On every active batch form the global projection of B1 minus plain onto the ordinary batch gradient before momentum and decay. Add just the assigned component to the plain gradient. Each path builds its own B1 proposal history at its own weights using the original per-example recurrence. Only the applied aggregate update is ablated. No validation gradients, clipping, retuning or history sharing.
- Primary endpoint is the third consecutive qualifying scoring check as in Experiment 7. Also check scoring and test accuracy 200 updates after that point on addition or five epochs later on MNIST, and final test accuracy. Report missed targets and divergence separately. Require at least six of eight paired B1 and conventional hits with B1 earlier and retaining the target at the delayed check on both splits. Otherwise that setting has no consistent gain to explain.
- On those qualifying pairs a component reproduces the benefit if it saves at least 80% of B1's update saving, retains the target on both delayed splits and is within 0.5 percentage points or better of B1 on delayed and final test. Require at least 75% of qualifying pairs. Compare both removals, report paired savings, accuracy, failures and the four-arm interaction on common hits. If neither alone recovers the benefit, examine whether the combination outperforms each. Treat the image panels as separate conditions on shared seeds. These are mechanism interventions, not timing estimates or cheaper algorithms.

---

### Plan 16a — independent addition replication and milestone sensitivity (2026-12-28)

- After seeing the first three modular results, including a B1 miss and a conventional miss at 99%, run addition only on 5009–5016 regardless of the remaining outcomes. Keep the original 99% rule separately in each eight-seed panel. Do not pool to change a failed decision.
- Also examine 90% and 95% on the saved scoring curves in both panels. Use three consecutive checks and scoring retention 200 updates later, with the same 80% saving and final test margin at each threshold. Do not reselect or rescore test checkpoints. Report these sensitivity checks separately. Compare update 1,000 accuracy on all seeds, including misses, to guard against conditioning only on common successes.

---

### Plans 16–16a outcomes (2026-12-28)

- Completed 192 trajectories. At 99% the first addition panel had five qualifying pairs, below the required six. In replication perpendicular-only passed on all eight and parallel-only on none. Perpendicular-only retained 99% on 16/16 seeds and passed the secondary scoring checks in both panels. The early 10k MNIST gain was smaller. Neither isolated component met the recovery rule there. [Report](docs/13_components.md) · [Evidence](results/components/) · [Replay](docs/04_code_and_results_guide.md#16-plan-16-correction-components).

---

### Plan 17 — Experiment 9, does the direction matter? (2026-12-29)

- Primary panel is modular addition on fresh seeds 6001–6016. Secondary panels use seeds 6001–6008 on each of the four MNIST conditions. Keep Experiment 8 splits, horizons, schedules, matched prefixes including momentum, scoring thresholds, three-check hits, delayed scoring and test retention and fixed final tests. Use deterministic CUDA. No tuning or validation feedback.
- Compare conventional, B1, perpendicular-only (Q), random perpendicular (R) and magnitude-matched conventional (M). Record two global pre-momentum norms per active update from Q on each seed. R adds an independent isotropic Gaussian projected off its own gradient and rescaled to that step's Q correction norm. M rescales its own gradient by a nonnegative factor to match the total Q gradient norm. Replay the two scalar sequences only, with no echo computation on R or M. Audit norms, orthogonality and zero-history visits. Do not match momentum or decay displacements.
- A directional win requires Q to hit earlier than **each** of conventional, R and M on the same seed, retain the target on both delayed splits and finish within 0.5 percentage points or better of each on final test. Count a finite miss as slower than a hit, never impute a time. Ties and numerical failures cannot win. Require at least 12/16 joint wins on addition for evidence of a useful direction. Report the same 75% bar descriptively per image setting, without pooling. Show B1 as a reference, pairwise comparisons, common-hit savings, retention, failures, and all-seed scoring accuracy at update 1,000 on addition. Check 90% and 95% scoring milestones secondarily with delayed scoring retention and the same final test margin. These controls test learning, not wall time or exclusive causation.

---

### Plan 17 outcome (2026-12-29)

- All 240 trajectories completed. Perpendicular-only EDL passed on 16/16 addition seeds at 99% and both secondary milestones. On common 99% hits it saved a median 1,350 updates against random perpendicular corrections and 1,200 against matched conventional gradients. The four MNIST settings gave 3, 0, 3 and 1 joint wins out of eight in 1k early, 1k direct, 10k early and 10k direct order. None passed. [Report](docs/14_directions.md) · [Evidence](results/directions/) · [Replay](docs/04_code_and_results_guide.md#17-plan-17-direction-controls).

---

### Plan 18 — Experiment 10, layer direction and temporal consistency (2026-12-29)

- Study the modular addition effect from Experiment 9 on fresh seeds 7001–7016. Keep its model, split, training schedule, shared prefix, intervention at 201–400, three consecutive 99% scoring checks, delayed scoring and test at +200, and final test at 4,000. Use conventional training and perpendicular-only EDL (Q) as anchors. No retuning. Verify any CUDA graph optimization of the common tail against eager execution.
- Cross global versus within-layer signed coordinate permutations of the paired Q stream with fresh versus fixed permutation and signs over time. Project off the receiving gradient and restore the source length at the corresponding global or layer level. Fixed maps preserve the entire matrix of temporal cosines before projection. Require mean absolute off-diagonal error below 0.01 after projection and mean absolute cosine below 0.02 for fresh maps, globally and in each explicitly matched layer. Require relative norm and absolute orthogonality errors below 0.0001. Withhold interpretation of any failed match.
- Also replace the within-layer residual of Q by a fresh isotropic perpendicular vector of equal length in the embedding, hidden, output or all three groups. Keep each group's signed projection on its ordinary gradient, use each trajectory's own Q proposals and history, and leave unselected groups intact. Audit layer lengths, signed projections and global orthogonality. These interventions distinguish the role of vector orientation from layerwise gradient scaling.
- For each intervention, count Q wins as in Experiment 9 (earlier, retained, final test within 0.5 pp or better, finite misses slower, ties and failures cannot win). Require 12/16 to call a consistent loss from the intervention. Separately require at least 12 paired conventional and Q hits with Q earlier and retained. To reproduce the gain, an arm must save at least 80% of Q's update saving, retain both delayed targets and stay within 0.5 pp or better of Q on final test on at least 75% of those eligible pairs. Otherwise distinguish loss from inconclusiveness. Report matched time and layer contrasts including ties and misses, update 1,000 accuracy, and secondary 90% and 95% checks with scoring retention only. This tests sufficiency of temporal correlations under random remapping, not necessity of all forms of temporal structure.

---

### Plan 18a — repair the combined temporal control (2026-12-29)

- The first two Plan 18 records showed output-layer temporal errors above 0.019 for the fixed within-layer map (LT). Keep all original data and exclude LT from mechanism decisions when it misses 0.01. Do not relax the threshold. Add a supplementary paired control on all 16 seeds. Reuse the same fixed signed permutations, then correct the output vector against past applied directions to reduce pairwise cosine error, projecting and renormalizing after every adjustment. The other layers keep their original maps. Use development seed 0 for geometry checks only before fixing the implementation. No scoring or test feedback.
- Use the same protocol, numerical bounds and decision rules as Plan 18. Verify exact Q replay and report the supplementary control separately. This is a post-hoc check on the same seeds, not an independent replication.

---

### Plans 18–18a outcomes (2026-12-29)

- Completed 160 main and 48 follow-up trajectories. The 32 duplicate anchors agreed exactly. Initial LT missed the output tolerance on every seed. Its corrected follow-up passed all matching checks, yet reproduced the required gain on 0/13 eligible pairs. Scrambling only the hidden residual cost a median 1,725 updates on common hits and hurt training accuracy. Embedding and output delays were 300 and 150 updates. Only output scrambling recovered the 99% gain, on 10/13 eligible pairs. [Report](docs/15_structure.md) · [Evidence](results/structure/) · [Replay](docs/04_code_and_results_guide.md#18-plan-18-layer-direction-and-temporal-structure).

---

### Plan 19 — Experiment 11, modular operation replication (2026-12-29)

- Replicate §8.1 on seeds 1–4 as planned. Cross multiplication, subtraction and sum of squares modulo 97 with 20% and 30% training. Use paired initial weights and input partitions. Primary arms are the original continuous full-history EDL (discount 0.25, learning rate 1, decay 0.02), SGD and SGD with smoothing 0.3 (both learning rate 2, decay 0.01). Secondary arms are B1 on updates 201–400 and its exact no-echo schedule, both using rate 1 and decay 0.02 through 400 then switching to smoothed SGD. Full batches, momentum 0.9, no tuning.
- Use identical 50-update checks and a 6,000-update hit deadline for all methods. Split unseen pairs in half for validation and test. Stop 200 updates after the first three consecutive validation checks at or above 99%, or at the deadline for a miss. Require validation and test at 99% at the delayed check. Also report the first 99% crossing on all unseen pairs as a descriptive bridge to the old seed-0 table. No test feedback, runtime claim or comparison of long-run final accuracy.
- Decide separately by operation and fraction. Require retained full EDL strictly earlier than both conventional arms on at least 3/4 seeds. Count finite misses as slower, never give misses an invented time. A tie or numerical failure cannot earn a win. Report paired savings on common hits, retention, failures and misses. Evaluate B1 separately against all three conventional schedules and report the paired switch-only comparison. This is a small replication across related tasks, not a claim of independent domains.

---

### Plan 19 descriptive split check (2026-12-29)

- Report the fraction of test inputs with a training equivalent under operand swap for multiplication, and swap and independent sign changes for the sum of squares. Also count subtraction pairs with a swapped training input, where swapping negates the label. This quantifies a limitation of random ordered-pair splits. Keep these counts separate from the success criteria and do not infer which strategy the model learned.

---

### Plan 19 outcome (2026-12-29)

- All 120 trajectories completed. Full EDL passed the joint rule on every seed in all six settings. B1 beat its switch-only control in all 24 cases but tied smoothed SGD twice on 30% sum of squares. Median symmetry overlap on that test split was 91.63%. [Report](docs/16_operations.md) · [Evidence](results/operations/) · [Replay](docs/04_code_and_results_guide.md#19-plan-19-modular-operation-replication).

---

### Plan 20 — Experiment 12, does EDL transfer to a transformer? (2026-12-29)

- Keep the §8.6 one-layer transformer (width 128, four heads, ReLU width 512, no LayerNorm), modulo-97 addition, 30% full batch, step size 0.001, decoupled decay 1, momentum 0.9, second moment 0.98 and epsilon 1e-8. Pair seeds 8001–8004 across AdamW, the historical frozen-preconditioner optimizer and that same optimizer with full per-example EDL in a bounded window. No tuning on these seeds.
- Clone the first 1,000 frozen-optimizer warmup steps including both moments. Freeze the second moment, initialize zero histories and discount each example's own echo by 0.25 during updates 1,001–1,200. Resume the identical frozen update with no echo afterward. Carry the MLP discount and 200-update window across architectures. Do not attribute gradients under the moving preconditioner. Verify the transformer forward, gradients, optimizer and echo updates against independent or existing implementations before interpreting results.
- Use the first half of unseen pairs for validation and the rest for test. Check every 100 updates. Count a hit at the third consecutive validation check at 99% by update 30,000. Stop at hit + 500, requiring both validation and test at 99% there, or at the deadline for a miss. Measure 90% and 95% validation milestones descriptively. Record finite misses separately from numerical failures. Report paired step savings only on common hits.
- Require a retained EDL hit strictly earlier than the matched frozen control on at least 3/4 seeds for a contribution from EDL. Require the same against both controls on the same 3/4 seeds for an advantage over the standard optimizer too. A finite miss loses to a retained hit. Ties and numerical failures cannot earn a win. Report storage and observed run costs descriptively, without claiming an efficiency win from a single timing per arm. This is an architecture transfer test, not a language modeling benchmark.

---

### Plan 20a — transformer stability screen (2026-12-29)

- A development check on seed 0 yielded nonfinite logits after ten post-freeze updates at 0.25. Keep the Plan 20 primary arm. Before the four evaluation seeds, screen discounts 0.25, 0.025, 0.0025 and successive factors of ten down to 0.000000025, in descending order on seed 0 only. Stop at the first discount with finite training loss and at least 99% training accuracy at the end of the echo window and 500 steps later. No validation or test accuracy selects the discount. Record the failure checks, including an eager cross-check at 0.25.
- If a lower discount qualifies, evaluate it as a separate secondary arm in the same paired study with the same stopping, retention and win criteria. Do not change either discount based on evaluation outcomes.

---

### Plan 20b — verify the early transformer failure (2026-12-29)

- After the primary arm failed its first ten-update check, rerun the four saved-seed warmups. Require exact agreement with the original frozen control's prefix. Load the same state into the original full-token EchoTrainer and inspect every step up to 1,010 at both discounts. Record the first nonfinite state or logits. Check CUDA graph replay against eager execution on the smaller discount and the plain AdamW path. These diagnostic replays do not change the trial outcomes. Investigate any inconsistent failure or replay before drawing conclusions.

**Outcomes for Plans 20, 20a and 20b (2026-12-29).** [Experiment 12](docs/17_transformer.md) · [Raw data and scores](results/transformer/) · [Reproduction](docs/04_code_and_results_guide.md#20-plan-20-transformer-transfer).

- **20.** Neither discount met the three-seed criterion. All four primary runs failed by the first check at 1,010. At 0.0025, EDL beat frozen on one seed and AdamW on a different seed. Both EDL at 0.0025 and frozen retained 99% on the same three seeds, with zero median paired updates saved. EDL took longer on every pair and used 2.21 GiB of histories.
- **20a.** The development screen found nonfinite loss at the 1,010 and 1,020 checks for 0.25 and 0.025 respectively. The first qualifying discount was 0.0025, with perfect training accuracy at both required checks.
- **20b.** The four warmup curves matched exactly. The original trainer produced nonfinite loss by 1,005 or 1,006 at 0.25. The smaller discount stayed finite for the ten-step diagnostic. Eager and graph weights agreed exactly on the two optimized paths checked.

---

### Plan 21 — Experiment 13, which transformer echoes trigger instability? (2026-12-29)

- Reproduce the Experiment 12 warmups on seeds 8001–8004. Test all 128 subsets of token, position, combined QKV, attention output, feed-forward input, feed-forward output and readout echoes at α = 0.25. Clone the identical frozen state before every trajectory. Mask only history use and storage. Keep all ordinary parameters trainable. On fresh seeds 8101–8104 repeat the empty, full, single-layer and leave-one-out masks.
- Inspect updates 1,001–1,010. Define failure as the first nonfinite discounted loss before an update, or nonfinite ordinary training loss, weights or momentum just after it. Separately flag a finite loss of training accuracy below 99%. Require full EDL to reproduce failure and the empty mask and α = 0.0025 full control to stay finite. Test unit scaling in the echo history alone, leaving the model optimizer unchanged. Use training diagnostics only, with no test-set selection.
- Call a layer sufficient for early failure if its solo echo fails on at least 3/4 seeds in each panel. Call its removal a rescue if the full path fails and dropping that layer stays finite with at least 99% final training accuracy on at least 3/4 in each panel. Count failures added and prevented across paired subsets and look for minimal failing combinations. Distinguish delayed failure from rescue. These short runs cannot establish long-term stability or improved learning.
- Trace direct corrections relative to local outputs on the same inputs, activation sizes, and frozen scaling before divergence. Compare the first nonzero corrections to later growth. Check masked updates against the Experiment 12 paths and an independent dense reference. Require reproducible interventions before attributing failure to a layer, regardless of its apparent amplification.

---

### Plan 21a — locate the first accuracy collapse (2026-12-29)

- The first two original seeds show a large jump in ordinary training loss while the direct activation changes are still small. Separate where the echo enters from where the resulting weight changes do harm. Replay full EDL and frozen training side by side on all eight seeds, requiring agreement with Plan 21. Through the first full-path drop below 99% training accuracy, record each module's weight divergence and the size of the difference between the two paths' gradients before and after frozen scaling.
- At that first drop, splice each subset of full-path module weights into the same-step frozen model and score all 128 combinations without further updates. Count which single transplants lower accuracy below 99%, and which single reversions restore it. Require at least 3/4 in each panel for a replicated effect. This diagnostic localizes a specific loss of accuracy, with no claim that a splice prevents future failure. If the first drop is already nonfinite, report that case separately.

---

### Plan 21b — distinguish early failure from delayed failure (2026-12-29)

- After the ten-step analysis, test four untouched seeds 8201–8204 through the full 200-update window at 0.25. Check every update as before. Run each single site, all sites, the frozen control, and the most inclusive mask retaining 99% at update 1,010 on all original seeds (74, position + attention output + readout). Include each minimal subset failing on all original seeds (5, 19, 25, 32 and 81) to check the observed interactions. Run full EDL at 0.0025 as a control.
- Require the two controls to stay finite and retain at least 99% at 1,200. For each path distinguish failures within ten steps, later failures, and completion with or without 99% training accuracy. Require at least 3/4 numerical failures to call a site or combination sufficient over this window. For an interaction, report whether its component sites also fail alone. This follow-up cannot change the primary ten-step decisions.

---

### Plan 21c — check the two surviving sites together (2026-12-29)

- Position and attention output were the only solo sites completing all 200 updates on 8201–8204. Test their union (mask 10) over the same window on the same seeds, with identical warmups and failure checks. Report how many pairs remain finite and retain 99% training accuracy through every update. This is a post-hoc interaction check on reused seeds.

**Outcomes for Plans 21–21c (2026-12-29).** [Experiment 13](docs/18_instability.md) · [Results](results/instability/) · [Reproduction](docs/04_code_and_results_guide.md#21-plan-21-transformer-instability).

- **21.** Full failure reproduced on 8/8 with both standard controls intact. Only FC2 met the early solo criterion (4/4 original, 3/4 fresh). All 256 original masks containing FC2 failed. No single removal rescued training. Replacing frozen history scaling with unit scaling kept training finite through ten updates.
- **21a.** Swapping QKV alone into the matched control reproduced the first training drop below 99% on 8/8. Token, position and FC2 also met the replication threshold. Reverting one site never restored 99%.
- **21b.** Both controls stayed perfect. Five solo sites failed within 200 steps on 4/4 each. Position and attention output stayed perfect alone. Mask 74 failed after 20–26 updates. All selected minimal combinations failed within ten.
- **21c.** The position and attention output pair retained 99% throughout on 3/4. Seed 8201 became nonfinite at update 1,126.

---

### Plan 22 — Experiment 14, local limits versus matched global discount (2026-12-29)

- Keep Experiment 12's model, data, optimizer, cloned 1,000-step warmup, zero initial histories and 200-update window. At each of the seven sites cap the nominal α = 0.25 correction norm at a fixed fraction of the ordinary output norm on the same inputs. Use one detached coefficient per site per update across the full batch. Include all projected QKV positions as in Experiment 13.
- Give the global comparator its own trajectory, gradients and histories. At every update solve for one nonnegative discount shared by all sites so the concatenated L2 norm of the seven applied corrections matches the adaptive path on that seed and step. Recompute on actual incoming activations, require relative error ≤ 0.01% on every nonzero step and zero for zero targets. Record coefficients, norms, realized float32 subtraction differences and local ratios. An unmatched step invalidates that comparison. Check unclipped, capped and matched computations against references.
- On seed 0 only, screen caps 0.001, 0.0003, 0.0001, 0.00003, 0.00001, 0.000003 and 0.000001 in descending order. Select the first with a valid match, finite loss and ≥99% ordinary training accuracy at every window update and at 1,700 on both paths. Stop a development attempt on failure. No held-out scores select the limit.
- On untouched seeds 8301–8304 compare adaptive, matched global and frozen. Also test the immediately larger screened cap, if any, as a separate stress check through the window only. Count stability when finite with ≥99% ordinary training accuracy throughout the window. A stability advantage requires adaptive stable and matched global unstable on ≥3/4 seeds at the same cap. If adaptive fails early, global has only a matched prefix and cannot earn a full-window result.
- For the selected cap continue stable runs and frozen to the Experiment 12 endpoint. Score validation every 100 steps with the third consecutive ≥99% by 30,000 as the hit. Require ≥99% on validation and test 500 steps later. Require strictly earlier retained hits against both matched global and frozen on the same ≥3/4 seeds to claim a learning advantage. Retained hits beat finite deadline misses. Ties, invalid matches and unstable paths cannot earn paired wins. Report paired savings only on common retained hits. Record descriptive timing and memory separately, including the global fitting overhead. No efficiency claim from a single timing.

---

### Plan 22a — reference run on a previously successful seed (2026-12-29)

- After the first three adaptive deadline misses, repeat the selected-cap comparison on seed 8004, chosen because Experiment 12's frozen control reached the target earliest there. This is a post-hoc check of the measurement and training pipeline in a setting with known generalization. Keep all four primary seeds, criteria, limit and deadline unchanged. Report this separately and exclude it from every primary count and summary.
- Require exact agreement with the archived frozen trajectory, hit and delayed test count, and valid magnitude matches. Report whether adaptive and global also reach and retain 99% and the differences in updates. A hit on a reused seed cannot establish replication.

**Outcomes for Plans 22 and 22a (2026-12-29).** [Experiment 14](docs/19_limits.md) · [Results](results/limits/) · [Reproduction](docs/04_code_and_results_guide.md#22-plan-22-adaptive-echo-limits).

- **22.** Seed 0 selected 0.00001. Both rules kept perfect training accuracy through the window on all four fresh seeds at this cap and 0.00003. All 1,600 paired updates met the 0.01% magnitude tolerance. FC2's median share of squared correction fell from 80.49% to 10.87% with local limits. No stability or joint learning wins. Only seed 8304 retained 99%, after 13,500 steps for global, 13,600 for adaptive and 13,700 for frozen.
- **22a.** Reused seed 8004 reproduced the archived frozen curve exactly. All three methods hit at 6,200 and scored 3,292/3,293 on delayed test. This diagnostic is excluded from the primary results.

---

### Plan 23 — Experiment 15, can training gradient geometry predict an EDL gain? (2026-12-30)

- Forecast one-block EDL (B1) before any echoes from 512 uniformly sampled training examples at the ordinary SGD fork. Compute their cross-entropy gradient Gram matrix including embeddings and biases. Use six scale-free features only for the primary predictor: aggregate coherence (log squared sum norm over sum of squared norms), mean off-diagonal cosine, fraction of negative cosines, mean negative cosine magnitude including zeros, normalized cosine effective rank and normalized participation of squared gradient norms. Verify against dense autograd. Neither validation nor test data, later training or echo outcomes enter these features.
- Calibrate on seeds 8401–8404, addition and multiplication modulo 97 at 20%, 30%, 40% and 50% training, plus MNIST 1k and 10k early and direct. Evaluate on seeds 8501–8508, replacing both operations with subtraction and sum of squares. MNIST settings repeat with fresh initialization, sampling and shuffling. These are overlapping datasets, not independent tasks. Save all 96 forecasts before training evaluation branches. Verify recomputed features at the fork. No tuning after evaluation.
- Compare with domain alone and a basic predictor using domain, training size, start step, training accuracy, log training loss and log gradient RMS. Also report basic plus geometry. Fit the same calibration-standardized, class-balanced least-squares ridge classifier (mean weighted error plus 0.1 times squared coefficients, unpenalized intercept, ±1 labels, predict benefit strictly above zero). No learned decision threshold.
- Pair B1 and its no-echo control with identical weights, momentum, loss switches and batches. Use Experiment 11's modular B1 and LS400 schedules (updates 201–400, check every 50 through 6,000, delay 200, 99%) and Experiment 5's MNIST windows (41–160 and 201–400, check every 20 through 900, delay 100, 89% or 96%). A hit requires three consecutive qualifying validation checks. A benefit requires a B1 hit retained on delayed validation at least 20% earlier in total updates than control, or a retained B1 hit against a finite deadline miss. Score delayed test retention separately on evaluation only. No imputed times. Report ties, pre-fork hits and failures. This predicts learning speed, not clock time or FLOPs.
- For useful transfer require geometry-only balanced accuracy ≥0.70 and AUROC ≥0.75 on both the whole evaluation and unseen operations, and pooled balanced accuracy at least 0.05 above both baselines. For individual seed prediction require within-setting AUROC ≥0.65 and one-sided p ≤0.05 over all 8! common seed permutations. Average concordance across discordant pairs within identical settings, awarding half credit for ties. Report settings without label variation, domain breakdown, seed sensitivity and test retention. Mark undefined metrics inconclusive. Keep the two claims separate.

---

### Plan 23a — setting-only comparison before forecasting (2026-12-30)

- Calibration outcomes vary with the training fraction. Add a transparent comparator before forecasting any evaluation outcomes. Use the calibration benefit rate at the same modular training fraction (pool the two calibration operations) or the same MNIST size and window. Predict benefit above 50%. Save these scores alongside the planned models. Compare descriptively and keep the original gates unchanged. Within-setting scores from this comparator must tie by construction.

### Plan 23b — does the within-setting reversal replicate? (2026-12-30)

- After observing only 10/46 correctly ordered within-setting comparisons, test the reverse ranking on untouched seeds 8601–8608 in the four settings that had both outcomes (subtraction 40% and 50%, sum of squares 30%, MNIST 1k early). This is a post-hoc hypothesis with a new prospective check. Save all 32 scores before evaluation. Keep the calibration model, features, paired protocol and labels fixed. Test only ranking within each setting, with lower original scores predicting a benefit.
- Use the same pair-weighted concordance and exact common seed permutation test. Require reverse AUROC ≥0.65, one-sided p ≤0.05 and variation in at least two settings for replication. Do not refit, change primary decisions or pool seeds with the original analysis.

**Outcomes for Plans 23–23b (2026-12-30).** [Experiment 15](docs/20_forecast.md) · [Data and predictions](results/forecast/) · [Reproduction](docs/04_code_and_results_guide.md#23-plan-23-gradient-forecasts).

- **23.** Calibrated on 48 pairs and saved 96 forecasts before evaluation. Geometry scored 81.4% balanced accuracy and 0.900 AUROC overall, 64.4% and 0.772 on held-out operations. It missed the transfer requirement and the required margin over domain (79.9%) and basic training information (79.2%). All 46 B1 benefits retained the target on delayed test. Geometry ranked only 10/46 within-setting comparisons correctly (one-sided p = 0.988).
- **23a.** The setting lookup scored 91.7% balanced accuracy and 0.935 AUROC overall, with 88/96 correct.
- **23b.** On 32 fresh pairs in four previously mixed settings, two settings varied. The reversed ranking scored 12/30 (AUROC 0.400, p = 0.780). No replication.

---

### Plan 24 — Literature review and novelty assessment (2026-12-30)

**Goal.** Determine which parts of the implemented EDL rule and modular grokking results are distinct from existing work. General-purpose EDL is outside this paper.

**Method.** Search across learning, optimization, inference and kernel terminology. Check the closest primary sources against the full-history and one-block updates, including special cases. Save search terms, links, evidence and limitations. No training runs.

**Decision.** An earlier equivalent recurrence defeats priority for that rule. For partial matches, specify the remaining difference and what evidence would distinguish it. An unsuccessful search for an exact match supports only a bounded claim.

**Outcome (2026-12-30).** [Review and derivations](docs/21_novelty.md) · [Search record](docs/21_search_record.md). No exact published match was verified in this search. Full EDL admits an exact simultaneous descent–ascent formulation. 1-SAM, DP-SAT-Momentum and LookSAM anticipate key ingredients. SAM with weight decay has already accelerated modular grokking. Limit the claim to the specific combination and measured results. No new training runs.

---

### Plan 25 — Redundancy, independent evidence and echo sharing (2026-12-30)

**Goal.** Define which evidence EDL should discount, state what it can infer, and check the novelty of replacing row identity by a relation between observations.

**Method.** Derive the weighted full-batch rule, test copy splitting, independent repeats, transfer and limiting cases on small deterministic examples, and search for equivalent formulations in statistics, optimization and representation learning. Leave the production trainer and old results unchanged.

**Decision.** Reject a similarity-only interpretation if two observationally identical situations require different decisions. Check that any proposed alternative preserves the trajectory under weight-preserving splits and does not pool known independent observations merely for agreement. Report reductions to prior methods, risks and negative results. These checks cannot establish a speed or accuracy gain.

**Outcome (2026-12-30).** [Mathematics and novelty](docs/22_redundancy.md) · [Deterministic checks](results/redundancy/v1_linear_lr0.5_a0.5_m0_wd0_t2-64_copies1-2-4_split1-3_noise0.25.json) · [Reproduction](docs/04_code_and_results_guide.md#24-plan-25-redundancy-checks). Rejected similarity alone. The same observed values can be copies or independent evidence. Source pooling reduced to grouped EDL. Centered histories protected the common direction in a constructed example, yet SGD had lower final probe loss. Conflicting observations excited an unstable mode. Priority for the persistent combination remains open.

---

### Plan 26 — Screen substantial changes to EDL (2026-12-30)

**Goal.** Find a defensible direction that retains evaluation of each example after discounting its own history. Leave the similarity and centering proposal shelved.

**Method.** Check primary papers and neighboring terminology, derive competing formulations and limiting cases, and check small mathematical examples. No change to model training.

**Decision.** Reject renamed known updates and changes that only adjust benchmarks, storage or coefficients. Require a specific new capability, a separating example, feasible first test and explicit conditions for abandoning a candidate. Report if high novelty remains unverified.

### Plan 26a — Check that the proposed feedback exists (2026-12-30)

**Before observing the probe.** Use the unmodified analytic SGD and B1 steps on CPU, modular addition at 20%, development seed 0. For 32 fixed training sources and all other training peers at updates 225, 300 and 399, temporarily subtract the source's discounted first affine history from peer preactivations. Change only the peer's ReLU backward mask, then measure the difference on the source's next hidden preactivation. Compare to the ordinary B1 hidden correction and compute the variance cost of sampling one peer. Check matrix products against explicit construction. Zero response rules out this intervention at the sampled states. Nonzero response establishes feasibility only. No test evaluation or change to the optimizer.

---

### Plan 26b — Does the response accumulate? (2026-12-30)

**Follow-up after 26a.** The single-update response was small and single-peer sampling noisy. Track the same intervention for the first eight sources across the entire active window with the optimizer's actual momentum and decay. Keep all baseline decisions fixed. Compare cumulative and instantaneous first-layer readouts on this same subset, report additional next-gate switches and compare against a cyclic wrong source. Cross-check sparse accumulation against a dense calculation. This is exploratory and cannot establish learning benefit.

---

### Plan 26c — Check direction and receiver specificity (2026-12-30)

**After 26b.** The accumulated change exceeded the direct readout norm at all three probes. Before interpreting this as an additional direction, measure its pooled cosine and fraction outside the span of the direct readout for each receiver, and compare all seven nonzero cyclic offsets. Reproduce the first two reports. The offsets control assignment only, without matching norms. No efficacy claims.

**Outcome for 26–26c.** [Literature, separating example and decision](docs/23_gate_return.md). The [single-update probe](results/gate_probe/v1_add97_f20_d128_h512_lr1_wd02_m9_B1a25_u201-400_t225-300-399_first32_allpeers_s0_cpu2_fp32.json) detected an effect for all sampled sources, with high variance for a single uniform peer. In the [eight-source follow-up](results/gate_probe/v1_add97_f20_d128_h512_lr1_wd02_m9_B1a25_u201-400_t225-300-399_momentum_first8_allpeers_s0_cpu2_fp32.json) the accumulated response reached 4.48 times the direct hidden correction norm by update 399, with cosine −0.882. The repeated calculations agreed. No response was used in training. Priority and benefit remain open.

---

### Plan 27 — Final comparison and first manuscript (2027-01-01)

**Question.** Does full EDL generalize earlier than current, previous or shared gradient perturbations under a common optimizer? Does the established B1 schedule save elapsed time and matrix arithmetic at equal quality? Write the paper regardless of the answer. No new variants.

**Fixed design before training.** Addition mod 97. Allocate entire unordered pairs to train, validation or test, including reversed inputs in the same partition. Randomly assign 19/38/40 diagonals and 931/1863/1862 off-diagonal pairs respectively (1,881/3,764/3,764 ordered examples). Shared 128-dimensional embeddings, concatenation, 512 ReLUs, full batch, analytic gradients, FP32 CUDA, momentum .9, learning rate 1 and decoupled decay .02. Match initial tensors and splits within seed. Use two development seeds 27001–2, then eight untouched seeds 27101–8 with rotating method order. One timing per arm per seed. No post-selection changes.

**Arms.** Continuous plain SGD, full EDL (alpha .125/.25/.375), SAM and 1-SAM (Euclidean radius .05/.5/2 each), shared history (unit direction of sum of earlier mean shifted gradients decayed by .98, same radius grid), previous shifted sample gradient only and fresh unnormalized sample gradient (scale .0025/.01/.04 each), Grokfast-style zero-initialized EMA (.98, gain .5/1/2), smoothed SGD (rate 2, decay .01, smoothing .1/.2/.3). Also run the fixed B1 schedule of Plan 12 and its LS400 control. Compare compressed and exact histories over the same window by including full EDL at .25 in place of B1 for updates 201–400. Continuous and windowed comparisons are separate.

**Selection and endpoints.** Score unshifted weights every 50 updates. Target third consecutive validation accuracy >=99% by 4,000, confirmed after 200 more updates with >=99% validation and (confirmation only) test. All arms eligible from update 50. Keep misses, failed retention and numerical failures. Within each grid maximize development successes, then minimize sum of target steps (miss = 4,050), then maximize mean final validation accuracy (numerical failure = zero), then prefer first listed. No test access for selection. Save train fit (first >=99%), validation curves, synchronized elapsed time including checks and state initialization, peak allocated memory and counted matrix operations including evaluation, excluding final test for the primary endpoint.

**Decision.** On a seed, full EDL wins materially if successful and the comparator fails or needs at least 1.10 times its updates. Require at least 7/8 such wins against *each* of SAM, 1-SAM, fresh, previous and shared for a strong history result. Otherwise narrow the claim and name competitive methods. This descriptive rule does not establish necessity or statistical equivalence. For efficiency require B1 success and strictly less time and modeled matrix work than LS400 on at least 7/8 paired successes out of eight. Report exact-window comparisons separately. Report failures, individual results and paired seed bootstrap intervals on joint successes only. Freeze the protocol in the run metadata. Stop after these comparisons and prepare an evidence-linked manuscript.

---

**Outcome (2027-01-01).** [Plan 27 results](docs/24_comparison.md) · [Evidence](results/final/) · [Draft](paper/edl.md). Completed 56 development and 96 confirmation runs. Full EDL qualified on 5/8 seeds and retained 3/8. No other method qualified. Both criteria failed. No paired equal-quality cost estimate exists. The 1,000-update and Wilson summaries were added during confirmation for description only. No further experiments are scheduled.

### Plan 28 — Author versions for arXiv and SN Computer Science (2027-01-02)

Prepare two author-identified manuscripts from the Plan 27 study without retraining. Check current venue requirements, the submitted author identifiers, numerical consistency, citation order, rendered pages, and package contents. Preserve the anonymous draft and original evidence. Record unconfirmed declarations separately. No submission or public posting.

**Outcome.** [Submission files](output/submission/README.md) and [build notes](docs/04_code_and_results_guide.md#27-plan-28-submission-files). Sole authorship, no external funding and no competing interests were confirmed. Both archive sources compiled to nine pages. The supplement passed its six tests and reproduced both negative decisions. Standard LaTeX was used because the recommended class download was unavailable. No files were submitted.

---

### Plan 29 — Shorten the AI disclosure (2027-01-02)

Update the author copies and cover letter, rebuild both source archives and PDFs, and verify that the packaged versions agree. Preserve the experimental results and the description of how the comparisons were generated.

**Outcome.** Updated Section 4.4, author contributions and the cover letter. Both nine-page PDFs contain the same revised disclosure. Verified both source archives and all 14 files in the [submission kit](output/EDL-submission-kit.zip). No new training or submission.

---

### Plan 30 — Condense Section 4.4 (2027-01-02)

Use one sentence for the AI disclosure. Rebuild both manuscripts and check the source archives and submission kit against the revised text. Leave the research and other sections unchanged.

**Outcome.** Only Section 4.4 changed in each manuscript. Verified the text and layout in both nine-page PDFs, the two source archives and all 14 files in the [submission kit](output/EDL-submission-kit.zip).

---

### Plan 31 — Revise the two manuscripts for clarity (2027-01-02)

Rewrite the arXiv and journal papers in a natural single-author voice, preserving the research record. Rebuild and review the PDFs and upload files. Compare the equations, tables, plotted data, protocol, disclosures and references with the previous versions. No new training or submission.

**Outcome.** Both [arXiv](output/submission/arxiv/main.pdf) and [journal](output/submission/journal/main.pdf) copies now explain the experiments in the first person. Checked both ten-page PDFs, metadata and [submission kit](output/EDL-submission-kit.zip). Equations, tables, figures, references, disclosures and the experiment supplement match the previous copies. The discussion draws on recorded seeds 27103 and 27105. No new training or submission.

---

## Open work, in priority order

**Paper review.** Author review of final text and disclosures, arXiv license selection, and portal submission are pending. The unresolved GCAM lead precludes a priority claim.

**Deferred research.** The remaining ideas below are outside the manuscript. [Check the one-update intervention](docs/23_gate_return.md#5-cost-and-a-finite-decision) against explicit matrices, matched scaling, wrong assignment and fresh perturbation if that direction is reopened.

**Shelved.** [Redundancy and centering](docs/22_redundancy.md#5-decision-for-the-existing-project) lack a strong novelty case. The modular generator has no repeated ordered inputs.

**History controls.** Plan 27 tested tuned scales and radii. The per-sample norm-matched shadow diagnostic in [the literature review](docs/21_novelty.md#7-the-experiment-that-changes-the-novelty-verdict) remains untested. The manuscript makes no claim of necessity.

**Next for prediction.** Test whether changes in training gradients over multiple ordinary checkpoints predict continuous paired update savings within a setting. Use the [Experiment 15](docs/20_forecast.md) setting lookup as a benchmark and reserve fresh seeds.

**Next for modular efficiency.** Investigate the seed 26 sensitivity from [Experiment 3](docs/08_factors.md) and the within-seed timing variability in [Experiment 4](docs/09_repeat.md). Keep these diagnostics separate from future confirmation seeds.

**Next for the mechanism.** Match the perturbation size across layers before ranking their importance. Rotate each layer's perpendicular residual by a controlled amount, preserving its length and gradient projection. Compare training retention during the window and later generalization on fresh seeds. [Experiment 10](docs/15_structure.md) also leaves open whether persistence helps the true direction and what the two-gradient implementation costs.

1. **Verify the untied MLP comparison.** A local untracked α = 0.25 output now exists. Preserve it. Match initial tensors across E3 and E5 before interpreting any difference. A separate replay can use a fresh tag.
   ```bash
   python experiments/e5_edl_echo.py --arch untied --mode edl --alpha 0.25 --lr 1.0 --wd 0.02 --frac 0.3 --steps 3000 --every 100 --tag _replay
   ```
2. **Compute-matched comparison** against SGD + label smoothing. Full-workload FLOP measurements and controlled modular timings remain open after Plan 8.
3. **Transformer stability.** Both rules in [Experiment 14](docs/19_limits.md) survived both tested limits on every fresh seed. Find the range where either loses training accuracy on development seeds, then compare stability across that range on fresh seeds. Measure generalization separately against [Experiment 12](docs/17_transformer.md)'s controls.
4. **Hold out entire symmetry groups** in the other operations and track their accuracy separately. [Experiment 11](docs/16_operations.md) replicated the update advantage on random ordered-pair splits. Efficiency on these operations is still unmeasured.
5. **Anti-windup cap for label noise.** A `cap` option exists in `src/loo_toy.py` and `src/loop_mlp.py`, but only `e2_loop_mnist.py --cap` exposes it on the command line. It has never been run.
6. **Adaptive α**: κ = 0.75, and κ = 0.5 at 15% train (`e1_loo_grok.py --kappa ...`).
7. **Save the session-only checks as scripts.** Their numbers are recorded in `docs/04` §6, but the code that produced them was not saved:
   - gradient check against autograd;
   - factored vs explicit echo exactness;
   - `echo_layers` vs `loo_toy` agreement to 1e-9;
   - step timing.
8. **Per-example attribution for adaptive optimizers (Adam).** This is a research question; there is no plan yet.

---

## Decision log

| Date | Decision | Why | Where |
|---|---|---|---|
| 2026-10-22 | Target "self-echo" as the limitation | The derivations C1–C7 left per-example state as the remaining design space | `docs/00` §3–4 |
| 2026-10-22 | Drop AdamW for EDL; use SGD with heavy-ball momentum | Linear attribution of Adam's normalized step inflates the echoes and diverges | `docs/01` §7.1 |
| 2026-10-22 | Withdraw "θ − u_i is the leave-one-out network"; keep α as a fraction | The P1 meter failed | `docs/01` §7.3, §7.5 |
| 2026-10-22 | Freeze α = 0.25, lr 1.0, wd 0.02 and 6k steps for the confirmatory test | Best stable setting on the development seed | `docs/02` |
| 2026-10-22 | Amendment A: rewrite the criteria against SGD + label smoothing; drop the AdamW confirmatory baseline | Label smoothing was far stronger at low fractions, so the old criteria would have been a strawman | `docs/02` Amendment A |
| 2026-10-22 | Rename LOOP to EDL | The method no longer claims to be leave-one-out | `docs/03` |
| 2026-10-22 | Replace e4 (vmap) with `echo_layers` (e5) | e4 was too slow | `docs/04` |
| 2026-10-22 | Keep `blog/` out of git | Not recorded | `.git/info/exclude` |
| 2026-11-28 | Record all plans in `plan.md`; keep a full file map in `docs/04` | Handover: everything must be in tracked files | this file |
