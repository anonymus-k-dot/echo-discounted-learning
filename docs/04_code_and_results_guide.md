# 04 — Code and results guide (handover reference)

Written 2026-11-28 as part of a documentation audit. It describes every module, script and result file in the repository: what each one is, how it was run, and which document uses it. No experiment was run and no result was changed to write it.

Contents:
1. Environment and conventions
2. Source modules (`src/`)
3. Experiment scripts (`experiments/`)
4. Result files (`results/`)
5. Reproducing the documented numbers
6. Facts recorded only in the working session
7. Pitfalls
8. [Plan 8 compute diagnostic](#8-plan-8-compute-diagnostic)
9. [Plan 9 modular EDL windows](#9-plan-9-modular-edl-windows)
10. [Plan 10 layer ablations](#10-plan-10-layer-ablations)
11. [Plan 11 bounded factored echoes](#11-plan-11-bounded-factored-echoes)
12. [Plan 12 repeated timing](#12-plan-12-repeated-timing)
13. [Plan 13 one-block MNIST](#13-plan-13-one-block-mnist)
14. [Plan 14 full versus one-block echoes](#14-plan-14-full-versus-one-block-echoes)
15. [Plan 15 validation gradient alignment](#15-plan-15-validation-gradient-alignment)
16. [Plan 16 correction components](#16-plan-16-correction-components)
17. [Plan 17 direction controls](#17-plan-17-direction-controls)
18. [Plan 18 layer direction and temporal structure](#18-plan-18-layer-direction-and-temporal-structure)
19. [Plan 19 modular operation replication](#19-plan-19-modular-operation-replication)
20. [Plan 20 transformer transfer](#20-plan-20-transformer-transfer)
21. [Plan 21 transformer instability](#21-plan-21-transformer-instability)
22. [Plan 22 adaptive echo limits](#22-plan-22-adaptive-echo-limits)
23. [Plan 23 gradient forecasts](#23-plan-23-gradient-forecasts)
24. [Plan 25 redundancy checks](#24-plan-25-redundancy-checks)
25. [Plan 26 peer gate probe](#25-plan-26-peer-gate-probe)
26. [Plan 27 final comparison and manuscript](#26-plan-27-final-comparison-and-manuscript)
27. [Plan 28 submission files](#27-plan-28-submission-files)

---

## 1. Environment and conventions

**Environment used for every recorded run** (2026-10-22):
- Python 3.11, PyTorch 2.14.0+cu130, NumPy 2.4.4;
- one NVIDIA RTX 5060 Laptop GPU (8 GB). This is recorded only in the session (§6).
- The GPU was often shared by several concurrent jobs, so the recorded `secs` timings are noisy.

**Conventions every script follows.**
- **Run from the repository root.** Scripts add `src/` to `sys.path` themselves, and write to `results/...` relative to the current directory.
- **A CUDA GPU is required.** Data and models are created on `cuda`; there is no CPU fallback.
- **No downloads.**
  - Modular arithmetic is generated in `src/data.py`.
  - MNIST is read from the raw IDX files in `data/MNIST/raw/` (not in git; see the README).
- **Seed.** On modular arithmetic, `--seed` fixes both the train/test split and the initialization.
  - Seed 0 is the development seed.
  - Seeds 1–4 are the confirmatory seeds (`docs/02`).
- **Full batch.** On modular arithmetic, training is full batch unless stated otherwise, so one step is one epoch.

**Names.**

| Name in code or files | Meaning |
|---|---|
| `loo`, `loop`, `edl` (mode names) | EDL: gradient evaluated at the example's own discounted point. All three refer to the same method under its historical names. |
| `rand` | Identity control: the echo of a fixed random other example |
| `std` | Ordinary training. The echo is tracked only as a meter. |
| "LOOP" in `docs/01`, `docs/02`, `criteria.txt` | EDL |
| `--method adamw --opt sgd` in `base_grok*.py` | Plain SGD + momentum. "adamw" here only means "no special method". |
| `--ls` | Label smoothing |
| `kNone` in filenames | No adaptive α (`--kappa` not set) |

---

## 2. Source modules (`src/`)

| File | What it is | Used by | Notes |
|---|---|---|---|
| `data.py` | `modular(p, op, train_frac, seed)` (ops: `add`, `sub`, `mul`, `x2y2`); `mnist()`; `subsample_balanced()`; `corrupt_labels()` | everything | All data are kept on the GPU |
| `models.py` | `ModMLP`, the main model: a shared 97×128 embedding (init N(0, 1)), concatenation, 256→512 ReLU, 512→97, about 194k parameters. Also `MLP` (dense inputs) and `ModTransformer` (one layer, tokens `[a, b, =]`, LayerNorm-free, after Nanda et al.) | e1, a1, a2, baselines | |
| `loo_toy.py` | `LOOTrainer`: exact per-example echo for `ModMLP`, with a hand-written analytic forward and backward at θ − α·u_i. Supports AdamW and SGD + momentum, the identity control, label smoothing, adaptive α (`adapt_kappa`) and an echo-norm `cap` | e1, and every confirmatory run | Stores about 2.2 GB of echoes at 30% train. **The docstring describes only the AdamW attribution**; the SGD path (gain lr/(1−μ)) was added later and is the one used for all results. `cap` was never run. |
| `echo_layers.py` | `EchoLinear` / `EchoTable` layers, which subtract their own echo in the forward pass, and `EchoTrainer` (SGD + momentum, or a frozen-preconditioner Adam via `opt != "sgd"` and `freeze_at`). Models: `EchoMLP`, `EchoUntiedMLP`, `EchoTransformer` | e5 | Exact for any architecture built from these layers. Matched `loo_toy` to about 1e-9 (session-only, §6). |
| `loo_generic.py` | `EchoTrainer` with `torch.func` / vmap, for any `nn.Module` | e4 | **Abandoned**: too slow (50 steps in 127 s). Superseded by `echo_layers.py`. |
| `loop_mlp.py` | `LoopMLP` and `LoopTrainer`: a *factored* (rank-1 per layer) echo for dense-input MLPs | e2, e3, e6, a2 | First layer exact under SGD; hidden layers approximate, since they use the latest activation. **The docstring describes Adam**; Adam was inaccurate here, so results use SGD. `cap` was never run. |

---

## 3. Experiment scripts (`experiments/`)

"stdout" means the script only prints JSON lines. The recorded `.jsonl` / `.txt` files were made by redirecting that output, for example `>> results/base_grok_ls.jsonl`.

| Script | Purpose | Output | Used in |
|---|---|---|---|
| `diag_grok_baseline.py` | Grokking timing under AdamW, by wd and train fraction | stdout → `results/diag_grok_sweep.txt` | `docs/00`; blog Table 1 |
| `diag_grok_readout.py` | Ridge readouts on frozen features during the plateau | `results/diag_grok_readout_seed{seed}.json` | `docs/00` §4 |
| `e1_loo_grok.py` | **Main experiment.** EDL, ordinary training and identity control on `ModMLP` with the exact `LOOTrainer`. Options: `--opt adam\|sgd`, `--alpha`, `--kappa` (adaptive α), `--ls`, `--op`, `--meter_alphas` | `results/e1/{opt}_{mode}[_{op}]_frac…_lr…_wd…_a…_ls…_k…_s{seed}{tag}.json`; the last line printed is `FIRST {...}` | `docs/01` §7, `docs/02`, `docs/03` |
| `base_grok.py` | Baselines on `ModMLP`. `--method`: `adamw` (with `--opt adamw\|sgd`), `grokfast`, `orthograd`, `muon`, `floop` (function-space EDL; `--alpha`, `--frate`). `--ls` for label smoothing | stdout → `results/base_grok_*.jsonl`, `results/base_gen.jsonl`, `results/conf/baselines.jsonl` | `docs/01` §7.2, `docs/02`, `docs/03` §4 |
| `base_grok_arch.py` | A copy of `base_grok.py` with `--arch tf\|mlp`, `--d`, and `--method fadam` (Adam warmed up, then frozen at `--freeze_at`) | stdout → `results/base_tf_*.jsonl` | `docs/03` §8.6 |
| `analyze_conf.py` | Evaluates the pre-registered criteria from `results/e1/*_conf.json` and `results/conf/baselines.jsonl` | stdout → `results/conf/criteria.txt` | `docs/02` Results |
| `a1_ntk_spectrum.py` | Exact normalized kernel spectrum λ_min(C) along an SGD run | `results/a1/ntk_spectrum_frac{frac}_s{seed}.json` | `docs/03` §2 |
| `a2_lambda_init.py` | λ_min(C₀) at initialization for several architectures | `results/a2/lambda_init.json` | `docs/03` §8.2 |
| `e2_loop_mnist.py` | Factored EDL on MNIST MLPs; small sets, label noise. `--cap` available | `results/e2/{mode}_n…_noise…_….json` | `docs/03` §5, §8.3 |
| `e3_loop_mlp_modular.py` | Factored EDL on modular arithmetic with one-hot inputs, i.e. an untied first layer | `results/e3/….json` | `docs/03` §5, §8.2 |
| `e4_edl_generic.py` | Exact EDL via `torch.func` (`loo_generic.py`) | `results/e4/….json` | Abandoned; one smoke run |
| `e5_edl_echo.py` | Exact EDL via `echo_layers.py`. `--arch mlp\|untied\|tf`; `--opt sgd` or a frozen Adam (any other value, with `--freeze_at`) | `results/e5/{arch}[d]_{opt}_{mode}_….json` | `docs/03` §8.2 |
| `e6_mnist_grok.py` | MNIST with large initialization (Omnigrok-style), factored EDL | `results/e6/….json`; summary lines → `results/e6_dev.jsonl` | `docs/03` §8.4 |

---

## 4. Result files (`results/`)

### 4.1 Filename tags (the suffix before `.json`)

| Tag | Meaning |
|---|---|
| none (ends `_s0`) | Early exploration on seed 0. In older files the lr is **missing from the name** (§7). |
| `_grid` | EDL lr/wd grid at 30% train (seed 0) |
| `_meter` | Ordinary SGD run that logs the meter at several α (`--meter_alphas`) |
| `_dev` | Development-seed runs at lower train fractions |
| `_probe` | Runs that log the oracle cosine to the test-loss gradient (analysis only) |
| `_conf` | **Confirmatory runs**, seeds 1–4. Some are named without `_kNone`, an older name format; `analyze_conf.py` matches both. |
| `_gen` | Other operations (`sub`, `mul`, `x2y2`) |
| `_adapt` | Adaptive α (`--kappa`) |
| `_exact` | e5 exact layer-wise trainer |
| `_pilot`, `_smoke`, `_dbg` | Pilots and debugging runs. Only `_pilot` results are reported. |

### 4.2 Every file and where it is used

| File | Produced by | Content | Used in |
|---|---|---|---|
| `diag_grok_sweep.txt` | `diag_grok_baseline.py` | AdamW grokking time by wd and fraction | `docs/00`; blog Table 1 |
| `diag_grok_readout_seed0.json` | `diag_grok_readout.py` | Readout diagnostic | `docs/00` §4 |
| `base_grok_frac0.3.jsonl` | `base_grok.py` | AdamW, Grokfast, ⊥Grad at 30% (12 runs) | `docs/01` §7.2 |
| `base_grok_sgd.jsonl`, `base_grok_sgd_fine.jsonl` | `base_grok.py` | Plain-SGD lr/wd grid at 30% (9 + 15 runs; 24 distinct configs) | `docs/01` §7.2, `docs/02` |
| `base_grok_muon.jsonl` | `base_grok.py --method muon` | Muon-style at 30% (9 runs) | `docs/02` Amendment A |
| `base_grok_ls.jsonl` | `base_grok.py --opt sgd --ls …` | SGD + label smoothing at 30/20/15% (18 runs) | `docs/02` Amendment A |
| `base_grok_sgd_fracs.jsonl`, `base_grok_lowfrac_broad.jsonl` | `base_grok.py` | Plain SGD and AdamW at 20/15/10% | `docs/02` Amendment A |
| `base_grok_floop.jsonl` | `base_grok.py --method floop` | Function-space EDL at 30% and 15% (24 runs) | `docs/03` §4 (item 2) |
| `base_gen.jsonl` | `base_grok.py --op …` | SGD and SGD + LS on sub/mul/x2y2 (12 runs) | `docs/03` §8.1 |
| `base_tf_frac0.3.jsonl`, `base_tf_frac0.3_b.jsonl` | `base_grok_arch.py --arch tf` | Transformer, d = 128: 13 SGD settings and 2 AdamW runs | `docs/03` §8.6 |
| `base_tf_fadam.jsonl` | `base_grok_arch.py --method fadam` | Frozen Adam, frozen at step 100 / 300 / 1,000 | `docs/03` §8.6 |
| `base_tf64.jsonl` | — | **Empty**: the d = 64 runs were killed | — |
| `e1/` | `e1_loo_grok.py` | 64 runs (tags in §4.1) | `docs/01`–`03` |
| `e1_*.log` | `e1_loo_grok.py` (its final `FIRST` line; how the lines were collected is not recorded) | One `FIRST {...}` line per run, **in command order, with no configuration label** | `docs/01` §7.4; `docs/03` §9.2 |
| `conf/baselines.jsonl` | `base_grok.py --full` | Confirmatory baselines: 3 fractions × 4 seeds × {SGD + LS 0.3, plain SGD} = 24 runs | `docs/02` Results |
| `conf/loop_chain.log` | `e1_loo_grok.py` | `FIRST` lines of the confirmatory EDL and control chain | `docs/02` |
| `conf/criteria.txt` | `analyze_conf.py` | **The confirmatory verdict** | `docs/02` Results, `docs/03` §3 |
| `a1/ntk_spectrum_frac0.3_s0.json` | `a1_ntk_spectrum.py` | λ_min(C) along SGD | `docs/03` §2 |
| `a2/lambda_init.json` | `a2_lambda_init.py` | λ_min(C₀) by architecture | `docs/03` §8.2 |
| `e2/` | `e2_loop_mnist.py` | MNIST pilots (8) and smoke runs (2) | `docs/03` §5, §8.3 |
| `e3/` | `e3_loop_mlp_modular.py` | Factored untied MLP | `docs/03` §5, §8.2 |
| `e4/` | `e4_edl_generic.py` | One smoke run (timing only) | `docs/03` §8.7 |
| `e5/` | `e5_edl_echo.py` | Exact untied MLP, α = 0.1 and α = 0 | `docs/03` §8.2 |
| `e6/`, `e6_dev.jsonl` | `e6_mnist_grok.py` | Large-init MNIST: probes (5) and dev runs (5) | `docs/03` §8.4 |

**JSON layout.**
- e-script `.json` files contain `args` (the full command-line arguments), `first`, `rows` and `secs`.
  - `first` gives the first logged step at which a threshold was crossed, e.g. `train99`, `test50`, `test90`, `test99`.
  - `rows` holds per-checkpoint metrics.
- `.jsonl` baseline lines contain `args`, `first`, `final_test` and `secs`.
- **The exact command for any run can be rebuilt from its `args`.**

---

## 5. Reproducing the documented numbers

These are the commands as recorded. They were **not** re-run during the 2026-11-28 audit. A threshold step is the first logged checkpoint at or above the threshold.

**Confirmatory test** (`docs/02`). Run for `F` in 0.3 0.2 0.15 and `S` in 1 2 3 4:

```bash
# EDL (6k steps, logged every 200)
python experiments/e1_loo_grok.py --opt sgd --lr 1.0 --wd 0.02 --mode loo --alpha 0.25 --frac F --seed S --steps 6000 --every 200 --tag _conf
```

## 27. Plan 28 submission files

[build.py](../paper/publication/build.py) combines [the article template](../paper/publication/manuscript.tex), [the cover letter](../paper/publication/letter.tex) and the original Plan 27 CSV and JSON with author details. Run from the repository root using Python 3.11, Matplotlib and Tectonic. The TeX engine needs a populated bundle cache or network access on first use. These commands replace the derived manuscripts, figure PDFs, metadata and ZIPs under [output/submission](../output/submission/README.md). They do not retrain or upload anything.

```powershell
python -B paper/publication/build.py
tectonic --untrusted output/submission/arxiv/main.tex
tectonic --untrusted output/submission/journal/main.tex
tectonic --untrusted output/submission/journal/cover-letter.tex
```

Each source ZIP contains a standalone main.tex and Fig1.pdf. The figure is drawn from the 96 confirmation rows, with outlines for retained successes. ESM_1.zip contains the primary experiment, its dependencies, six CPU tests, the scoring script, data and a file manifest. The full research archive is pinned at revision 457747b. The generated author copies include public correspondence information. The earlier Markdown/ReportLab workflow remains separate.

```bash
# identity control (only at 0.2 and 0.15)
python experiments/e1_loo_grok.py --opt sgd --lr 1.0 --wd 0.02 --mode rand --alpha 0.25 --frac F --seed S --steps 6000 --every 200 --tag _conf
```

```bash
# SGD + label smoothing, and plain SGD (30k steps; --full disables early stopping)
python experiments/base_grok.py --method adamw --opt sgd --lr 2.0 --wd 0.01 --ls 0.3 --frac F --seed S --steps 30000 --full >> results/conf/baselines.jsonl
python experiments/base_grok.py --method adamw --opt sgd --lr 2.0 --wd 0.01 --ls 0.0 --frac F --seed S --steps 30000 --full >> results/conf/baselines.jsonl
```

```bash
python experiments/analyze_conf.py
```

**Any other run.** Read `args` from its result file and pass the same values. For example, the exact untied α = 0.1 run is:

```bash
python experiments/e5_edl_echo.py --arch untied --opt sgd --mode edl --alpha 0.1 --lr 1.0 --wd 0.02 --frac 0.3 --steps 3000 --every 100 --tag _exact
```

**Cost.**
- An EDL run of 6k steps on modular addition took about 2–10 minutes on the shared laptop GPU.
- A 30k-step baseline took a few minutes or less.
- `loo_toy` needs about 2.2 GB of GPU memory for echoes at 30% train.

---

## 6. Facts recorded only in the working session

These numbers appeared in the terminal output of the 2026-10-22 session and were never saved to a file. They are reported faithfully, but cannot be checked from the repository until the checks are rewritten and re-run (`plan.md`, open item 7).

| Fact | Value |
|---|---|
| Hardware | RTX 5060 Laptop GPU, 8 GB; PyTorch 2.14.0+cu130 |
| `loo_toy` gradient check against autograd at a random discounted point | max error 1.8e-7 (logits), 3.6e-7 (output-layer gradient), 6.0e-8 (hidden-layer gradient) |
| `loo_toy` cost | about 35 ms per full-batch step |
| `loop_mlp` first-layer echo vs explicit accumulation, under SGD | relative error 1.2e-7 |
| `loop_mlp` factored echo under Adam | relative error 0.84 (inaccurate) |
| `echo_layers` vs `loo_toy`, first three steps | agree to about 1e-9; same λ_min estimate (0.4088) |
| EDL lr/wd grid at 30% | Mapping the 8 lines of `e1_sgd_loopgrid.log` to configurations relies on the session's command order |
| Planned but never run | κ = 0.75 adaptive runs; κ = 0.5 at 15% |
| Killed when work stopped | exact untied α = 0.25 (e5); transformer d = 64 baselines |

---

## 7. Pitfalls

1. **`e1_loo_grok.py` defaults are from the abandoned AdamW phase**: `--opt adam --lr 1e-3 --wd 1.0 --alpha 1.0`. Every reported EDL result passes `--opt sgd` and explicit lr, wd and α. Running with defaults reproduces the divergence.
2. **Older `results/e1/` filenames omit the learning rate** (e.g. `sgd_loo_frac0.3_wd0.01_a0.25_s0.json`). Runs with different lr overwrote each other. For the 30% EDL grid only 3 configurations survive as `*_grid.json`; the rest exist only as unlabeled lines in `e1_sgd_loopgrid.log`.
3. **`base_grok.py` stops early** 500 steps after reaching 99% test, unless `--full` is given. Use `--full` whenever a final accuracy is needed.
4. **The `base_grok.py` docstring lists only adamw / grokfast / orthograd.** The code also has `muon`, `floop` and `--opt sgd`.
5. **Grokfast, ⊥Grad and Muon-style are our own re-implementations**, untuned by their authors for this setup. ⊥Grad was run without its StableMax companion.
6. **Logging resolution differs.** Confirmatory EDL logs every 200 steps and baselines every 100. This can only make EDL's threshold crossings look later.
7. **Steps, not compute.** EDL steps are much more expensive than baseline steps, and no compute-matched comparison exists.
8. **`cap` is not exposed in `e1_loo_grok.py`.** It is available only in `e2_loop_mnist.py --cap`, and through the `LOOTrainer(cap=...)` / `LoopTrainer(cap=...)` constructors.

## 8. Plan 8 compute diagnostic

Added 2026-12-27. [compute_check.py](../experiments/compute_check.py) reproduces the layer counts, checks the factored SGD reduction against `LoopTrainer`, and recounts archived runs. [The fixed v1 report](../results/compute_v1_mnist_w512x2_b128_lr0.03_wd0.0005_m0.9_a0.1_s1-4_e200.json) adds CUDA checks, synthetic RGB step timings and all MNIST validation checkpoints. See [docs/05](05_compute.md) and [docs/03 §8.8](03_echo_discounted_learning.md#88-image-training-cost-diagnostic-2026-12-27). No production trainer is modified.

Run these independently at the repository root. The first two need only CPU PyTorch, NumPy and the repository files. The third needs local MNIST IDX files and CUDA.

```powershell
python -B experiments/compute_check.py
python -B experiments/compute_check.py --summarize results/compute_v1_mnist_w512x2_b128_lr0.03_wd0.0005_m0.9_a0.1_s1-4_e200.json
python -B experiments/compute_check.py --out results/compute_v1_mnist_w512x2_b128_lr0.03_wd0.0005_m0.9_a0.1_s1-4_e200_replay.json
```

The full run refuses an existing output. Use a new suffix for each repeat. The filename encodes protocol version, image geometry, batch, optimizer settings, α, seeds and epochs. Within a report the method field distinguishes plain SGD, label smoothing and factored EDL. Synthetic timings identify methods by key. In validation results, `89_x3` records the third consecutive observation meeting 89%, and a null target indicates no crossing in budget.

## 9. Plan 9 modular EDL windows

[window_grok.py](../experiments/window_grok.py) switches between ordinary SGD and the existing full EDL trainer, preserving model parameters and momentum. [analyze_windows.py](../experiments/analyze_windows.py) verifies the grid, update counts, checkpoint rule and cost model, prints paired comparisons, and optionally draws a chart. [The report](06_windows.md) gives the decision, limitations and interpretation.

For the saved results run `python -B experiments/analyze_windows.py` at the repository root. This needs PyTorch but no GPU. For a fresh replay run the commands below in order on a CUDA GPU. Use the same unused alphanumeric tag throughout. The last flag requires Matplotlib and can be omitted. No download or external dataset is needed.

```powershell
python -B experiments/window_grok.py screen --tag repeat1
python -B experiments/window_grok.py select --tag repeat1
python -B experiments/window_grok.py confirm --tag repeat1
python -B experiments/window_grok.py extra --tag repeat1
python -B experiments/window_grok.py delayed --tag repeat1
python -B experiments/analyze_windows.py --tag repeat1 --delayed
python -B experiments/analyze_windows.py --tag repeat1 --pooled
python -B experiments/analyze_windows.py --tag repeat1 --plot
```

Files in [results/windows](../results/windows/) share prefix `v1_add97_f20_a25_lr1_wd02_m9_ls30lr2wd01` followed by the optional tag. Existing output files are protected. The screen uses 0 for development. Confirmation uses seeds 5–8. The extra stage reuses those seeds for exploratory comparisons. A replay may select a different window. Its extra stage still evaluates the same fixed follow-up grid.

| Suffix | Contents |
|---|---|
| [screen_s0.jsonl](../results/windows/v1_add97_f20_a25_lr1_wd02_m9_ls30lr2wd01_screen_s0.jsonl) | Shared-prefix screening trajectories, including conventional and continuous controls. Use for validation selection only. |
| [confirm_s5-8.jsonl](../results/windows/v1_add97_f20_a25_lr1_wd02_m9_ls30lr2wd01_confirm_s5-8.jsonl) | Independently timed primary replays, controls and diagnostic neighbors. |
| [extra_s5-8.jsonl](../results/windows/v1_add97_f20_a25_lr1_wd02_m9_ls30lr2wd01_extra_s5-8.jsonl) | Exploratory short and long windows and matched loss-switch controls. |
| [delayed_s9-12.jsonl](../results/windows/v1_add97_f20_a25_lr1_wd02_m9_ls30lr2wd01_delayed_s9-12.jsonl) | Independent timing replication on seeds 9–12. Use `python -B experiments/analyze_windows.py --delayed` to validate and summarize this file alone. |
| [comparison.png](../results/windows/v1_add97_f20_a25_lr1_wd02_m9_ls30lr2wd01_comparison.png) | Development heatmap and comparisons for the primary smoothed finish. |

One record per run. The row name `s200_d200_ls` means 200 plain updates, then 200 EDL updates, then smoothed SGD. Duration zero is a conventional control. `continuous` has a null duration. The rows store correct counts, actual cumulative updates, EDL exposure, elapsed seconds and modeled billions of dense operations. `hit` is the third qualifying validation checkpoint. `last` is the delayed checkpoint or the budget endpoint on failure. `test` is a correct count at that final checkpoint, never used for development. `good` requires validation success and, for replays, final test success. The versioned protocol in the script fixes the phase settings. Neither a new seed nor a timing repeat is implied by the tag.

## 10. Plan 10 layer ablations

[Experiment 2](07_layers.md) uses [layer_grok.py](../experiments/layer_grok.py) for the masked analytic gradients, numerical checks and fresh CUDA trials. The trainer reuses the window experiment's data setup, checkpoints, SGD and qualification logic. Only the active groups have echo tensors. [analyze_layers.py](../experiments/analyze_layers.py) independently reconstructs the stopping decision, echo sizes, arithmetic and paired comparisons. Run the first command alone to audit the archived runs with the Python standard library. The plot option needs Matplotlib.

```powershell
python -B experiments/analyze_layers.py
python -B experiments/layer_grok.py check
python -B experiments/layer_grok.py run --tag repeat1
python -B experiments/layer_grok.py verify --tag repeat1
python -B experiments/analyze_layers.py --tag repeat1 --plot
```

In [results/layers](../results/layers/), the common prefix `v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_grid` fixes the protocol. A replay tag follows `grid` and precedes the suffix. Choose an unused tag because the scripts refuse to replace files. The same grid runs in both cohorts. The first JSONL line holds device, precision, protocol and numerical errors. Each subsequent line holds one independent trial in execution order. See §9 for shared fields. The `name` field identifies the layer subset E (embedding), H (hidden), O (output) or a control. LS0, LS200 and LS400 give the plain update count before switching to smoothing. SGD2 uses learning rate 2 without smoothing throughout. `mask` is empty for controls. `window_ms` is elapsed milliseconds per update over 201–400 including checkpoints. `echo_bytes` counts only live echo tensors and `peak_bytes` counts peak PyTorch allocated CUDA memory. `modeled_G` adds small echo correction terms to `affine_G`.

| File suffix | Evidence for [§8.10](03_echo_discounted_learning.md) and [Experiment 2](07_layers.md) |
|---|---|
| [s13-16.jsonl](../results/layers/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_grid_s13-16.jsonl) | First four paired seeds, all methods. |
| [s17-20.jsonl](../results/layers/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_grid_s17-20.jsonl) | Second four paired seeds, unchanged grid. |
| [check_p7_d8_h12_s42.json](../results/layers/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_grid_check_p7_d8_h12_s42.json) | Extended small-model comparison with autograd and the original full trainer. |
| [s13-20.png](../results/layers/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_grid_s13-20.png) | Paired retention, time and modeled work. |

## 11. Plan 11 bounded factored echoes

[Experiment 3](08_factors.md) tests two ways to bound memory in the affine layers. [factor_grok.py](../experiments/factor_grok.py) implements both, verifies the products against dense reference calculations, screens on validation and runs the fixed confirmation and matched analytic grids. [analyze_factors.py](../experiments/analyze_factors.py) independently audits all checkpoints, decisions, memory and arithmetic, reconstructs selection and reports paired comparisons. Audit the existing data from the repository root with Python alone.

```powershell
python -B experiments/analyze_factors.py
python -B experiments/analyze_factors.py --analytic
```

For a fresh CUDA replay use an unused alphanumeric tag. The check command also compares the analytic SGD update to autograd. Set `--dev` to the first seed with successful LS400 and EHO anchors and positive update savings, trying consecutive seeds from 0 to 4. In the archived run seed 0 lacked a successful control, so the following example uses seed 1.

```powershell
python -B experiments/factor_grok.py check
python -B experiments/factor_grok.py screen --dev 0 --tag replay1
python -B experiments/factor_grok.py screen --dev 1 --tag replay1
python -B experiments/analyze_factors.py --screen --dev 1 --tag replay1
python -B experiments/factor_grok.py confirm --dev 1 --tag replay1
python -B experiments/factor_grok.py analytic --dev 1 --tag replay1
python -B experiments/analyze_factors.py --dev 1 --tag replay1
python -B experiments/analyze_factors.py --analytic --dev 1 --tag replay1
```

[results/factors](../results/factors/) uses prefix `v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01` followed by the optional tag. Files are created exclusively. B denotes a maximum number of consecutive blocks spanning the window and F denotes the number of most recent outer products. Each JSONL file starts with metadata including numerical errors, followed by one trial per line in execution order. The fields follow §9–10 with the factor configuration in `name`. A screen has null test counts. `tiers` records the selection priority, from 0 for all criteria to 3 for validation success alone.

| Suffix | Evidence for [§8.11](03_echo_discounted_learning.md) and [Experiment 3](08_factors.md) |
|---|---|
| [B1-2-4-8-16_F4-8-16-32_dev_s0.jsonl](../results/factors/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_B1-2-4-8-16_F4-8-16-32_dev_s0.jsonl) | Original validation screen with censored LS400. |
| [B1-2-4-8-16_F4-8-16-32_dev_s1.jsonl](../results/factors/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_B1-2-4-8-16_F4-8-16-32_dev_s1.jsonl) | Development selection with both anchors. |
| [dev1_B1_F16_s21-24.jsonl](../results/factors/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_dev1_B1_F16_s21-24.jsonl) and [s25-28](../results/factors/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_dev1_B1_F16_s25-28.jsonl) | Primary confirmation, autograd for plain updates. |
| [dev1_B1_F16_analytic_s21-24.jsonl](../results/factors/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_dev1_B1_F16_analytic_s21-24.jsonl) and [s25-28](../results/factors/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_dev1_B1_F16_analytic_s25-28.jsonl) | Same seeds with analytic SGD in all plain phases. |

The [paired chart](../results/factors/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_dev1_B1_F16_s21-28.png) summarizes the primary grid. To render it for a fresh replay, add `--plot` to the analysis command with the new tag. This option needs Matplotlib and refuses to replace an existing image.

## 12. Plan 12 repeated timing

[Experiment 4](09_repeat.md) uses [repeat_grok.py](../experiments/repeat_grok.py) to run the fixed B1 and four ordinary schedules with the unchanged analytic trainer from §11. [analyze_repeats.py](../experiments/analyze_repeats.py) reuses the independent checkpoint audit in §11, verifies the complete balanced order, computes per-seed medians and counts paired wins. [test_repeats.py](../experiments/test_repeats.py) checks strict thresholds, missing comparisons, rotating winners and delayed endpoints.

Audit the archived runs and decision rules with the Python standard library from the repository root.

```powershell
python -B experiments/test_repeats.py -v
python -B experiments/analyze_repeats.py
```

For a CUDA replay, use an unused alphanumeric tag. Finish training before counting matrix operations to keep instrumentation outside the timed runs. Matplotlib is needed only for the plot.

```powershell
python -B experiments/repeat_grok.py --tag replay1
python -B experiments/repeat_grok.py --tag replay1 --check-work
python -B experiments/analyze_repeats.py --tag replay1 --csv --plot
```

Files in [results/repeat](../results/repeat/) use prefix `v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_analytic_B1_LS0-200-400_SGD2_s1001-1008_r5` followed by the optional tag. The tag repeats the same seeds and schedules. Outputs are created exclusively.

| Artifact | Evidence for [§8.12](03_echo_discounted_learning.md) and [Experiment 4](09_repeat.md) |
|---|---|
| [JSONL](../results/repeat/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_analytic_B1_LS0-200-400_SGD2_s1001-1008_r5.jsonl) | Metadata then every trial in execution order. Fields from §11 plus one-based round (`repeat`) and position within a seed's round (`position`). |
| [CSV](../results/repeat/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_analytic_B1_LS0-200-400_SGD2_s1001-1008_r5.csv) | One row per seed and endpoint. `hit` measures time to qualification and `last` includes retention. Per-method medians require four successes. `modeled_G` is billions of modeled operations. Ratios divide B1 by the selected control. Blank means unavailable. |
| [Chart](../results/repeat/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_analytic_B1_LS0-200-400_SGD2_s1001-1008_r5.png) | Paired round ratios and ratios of seed medians at qualification. |
| [Operator counts](../results/repeat/v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_analytic_B1_LS0-200-400_SGD2_s1001-1008_r5_operators_s1001.json) | Untimed PyTorch operator counts on seed 1001 and number of checked checkpoints. |

## 13. Plan 13 one-block MNIST

[Experiment 5](10_image_b1.md) uses [image_b1.py](../experiments/image_b1.py) to train a shared analytic MLP baseline and two one-block schedules on the local MNIST files listed in [the README](../README.md). The script also checks a short sequence of shuffled visits against autograd at explicitly discounted weights. [analyze_image_b1.py](../experiments/analyze_image_b1.py) audits each trajectory and reconstructs the paired comparisons. [test_image_b1.py](../experiments/test_image_b1.py) exercises the deadline, delayed accuracy, margin, eligibility, strict comparisons and first-visit rules.

Audit archived runs with Python from the repository root.

```powershell
python -B experiments/test_image_b1.py -v
python -B experiments/analyze_image_b1.py
```

For a CUDA replay use an unused alphanumeric tag. The operator check reads both completed files and runs separately from timed training. Only plotting requires Matplotlib.

```powershell
python -B experiments/image_b1.py --check
python -B experiments/image_b1.py --tag replay1
python -B experiments/image_b1.py --check-work --tag replay1
python -B experiments/analyze_image_b1.py --csv --plot --tag replay1
```

Files in [results/image_b1](../results/image_b1/) use prefix `v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_B1u41-160_201-400_SGD_LS0-8-20_e50_s2001-2008_r3` followed by the optional tag. The prefix fixes the architecture, 20 batches per epoch, momentum, decay, discount, smoothing, schedules, epochs, paired seeds and rounds. Each JSONL starts with metadata followed by independent trials in execution order. Trial `hit` is a one-based epoch or null. `test` is the correct count five epochs later, `final` is the epoch-50 test count and `good` requires successful delayed checks. Each epoch stores validation correct count, elapsed seconds, cumulative active epochs and modeled training plus validation operations. All test and validation counts have denominator 10,000.

| Artifact | Evidence for [§8.13](03_echo_discounted_learning.md) and [Experiment 5](10_image_b1.md) |
|---|---|
| [1,000 images](../results/image_b1/v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_B1u41-160_201-400_SGD_LS0-8-20_e50_s2001-2008_r3_n1000_bs50_lr03_v89.jsonl) | Batch 50, learning rate 0.03, target 89%. |
| [10,000 images](../results/image_b1/v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_B1u41-160_201-400_SGD_LS0-8-20_e50_s2001-2008_r3_n10000_bs500_lr10_v96.jsonl) | Batch 500, learning rate 0.10, target 96%. |
| [CSV](../results/image_b1/v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_B1u41-160_201-400_SGD_LS0-8-20_e50_s2001-2008_r3_n1000-10000_bs50-500_lr03-10_v89-96.csv) | Seed and round decisions. Ratios divide B1 by its comparator, accuracy gaps are B1 minus control in percentage points, blank means unavailable. |
| [Chart](../results/image_b1/v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_B1u41-160_201-400_SGD_LS0-8-20_e50_s2001-2008_r3_n1000-10000_bs50-500_lr03-10_v89-96.png) | Time, modeled work and accuracy comparisons. |
| [Operator check](../results/image_b1/v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_B1u41-160_201-400_SGD_LS0-8-20_e50_s2001-2008_r3_n1000-10000_bs50-500_lr03-10_operators_s2001.json) | Untimed matrix product counts by phase, verified against all saved epochs. |

## 14. Plan 14 full versus one-block echoes

[Experiment 6](11_echo_compare.md) uses [compare_echoes.py](../experiments/compare_echoes.py) to run paired learning trajectories and evaluate both representations at the same weights. [analyze_echoes.py](../experiments/analyze_echoes.py) checks the trajectories, compares the original seeds with Experiment 5 and summarizes learning and gradient discrepancies. [test_compare_echoes.py](../experiments/test_compare_echoes.py) covers ties, missing comparisons, early crossings, accuracy margins, higher thresholds and pooling of squared errors.

Audit existing files from the repository root with Python alone. The analyzer also reads the archived Experiment 5 JSONL files.

```powershell
python -B experiments/test_compare_echoes.py -v
python -B experiments/analyze_echoes.py
```

A fresh replay needs the local MNIST IDX files and CUDA. The plot uses Matplotlib. Use an unused alphanumeric tag because outputs are created exclusively.

```powershell
python -B experiments/compare_echoes.py --check
python -B experiments/compare_echoes.py --tag replay1
python -B experiments/analyze_echoes.py --tag replay1 --csv --plot
```

[results/echo_compare](../results/echo_compare/) uses prefix `v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_full-B1u41-160_201-400_SGD_LS0-8-20_e50` followed by the optional tag. Each JSONL starts with metadata. Each following record contains an independently trained network's 50 validation checkpoints, qualification epoch, delayed and final test counts and pass flag. `probes` begins at the third active visit. For each active epoch and metric the four numbers are sums of squared full norms, squared B1 norms, squared differences and dot products. The metadata supplies the order of the metrics. These are instrumented learning runs. No elapsed time comparisons are implied.

| Evidence | Contents for [§8.14](03_echo_discounted_learning.md) and [Experiment 6](11_echo_compare.md) |
|---|---|
| [1k replay](../results/echo_compare/v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_full-B1u41-160_201-400_SGD_LS0-8-20_e50_n1000_bs50_lr03_v89_s2001-2008.jsonl) and [1k fresh](../results/echo_compare/v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_full-B1u41-160_201-400_SGD_LS0-8-20_e50_n1000_bs50_lr03_v89_s3001-3008.jsonl) | Batch 50, learning rate 0.03, 89% target. |
| [10k replay](../results/echo_compare/v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_full-B1u41-160_201-400_SGD_LS0-8-20_e50_n10000_bs500_lr10_v96_s2001-2008.jsonl) and [10k fresh](../results/echo_compare/v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_full-B1u41-160_201-400_SGD_LS0-8-20_e50_n10000_bs500_lr10_v96_s3001-3008.jsonl) | Batch 500, learning rate 0.10, 96% target. |
| [CSV](../results/echo_compare/v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_full-B1u41-160_201-400_SGD_LS0-8-20_e50_n1000-10000_bs50-500_lr03-10_v89-96_s2001-2008_3001-3008.csv) | Paired outcomes by seed, size and window. Positive epochs saved favor full EDL. Accuracy gaps are full minus B1 in percentage points. Error ratios are fractions. Empty entries are unavailable. |
| [Chart](../results/echo_compare/v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_full-B1u41-160_201-400_SGD_LS0-8-20_e50_n1000-10000_bs50-500_lr03-10_v89-96_s2001-2008_3001-3008.png) | Correction and gradient errors at fixed weights versus final test gaps after separate training. |

## 15. Plan 15 validation gradient alignment

[Experiment 7](12_alignment.md) and [§8.15](03_echo_discounted_learning.md) use the fixed sweep below. Run from the repository root. The CPU tests and the analysis of saved data use PyTorch. Replaying training needs CUDA and local MNIST. The figure uses Matplotlib.

```powershell
python -B experiments/test_alignment.py -v
python -B experiments/analyze_alignment.py
```

For a new run choose an unused alphanumeric tag. Each output is created exclusively.

```powershell
python -B experiments/gradient_alignment.py --tag replay1
python -B experiments/analyze_alignment.py --tag replay1 --csv --plot
```

- [gradient_alignment.py](../experiments/gradient_alignment.py) reuses the Experiment 4 and 5 trainers with deterministic CUDA algorithms. It forks a plain next step on each active update, trains the independent control and records both trajectories. A preliminary smoke test with ordinary CUDA index accumulation gave a tiny nonzero first-visit difference. The deterministic run checks exact equality on all history-free updates.
- [analyze_alignment.py](../experiments/analyze_alignment.py) checks the grid, steps, finite values, first visits, common prefix and identities for predicted and measured gains. It prints panel medians, target crossings and checkpoint alignment. [test_alignment.py](../experiments/test_alignment.py) checks signs, scale, projection, read-only gradients, momentum recovery, censoring and quarter boundaries.
- [Run records](../results/alignment/v1_B1-paired_a25_m9_add97f20_u201-400_t4000_mnist1k-10k_u41-160_201-400_e50_valhalf_s4001-4008.jsonl) begin with device, software, seeds and grid. Each grid entry gives image count (zero for addition), plain prefix, final echo step, evaluation interval, total updates and scoring threshold. Each subsequent line is one matched pair. The two checkpoint arrays include training and scoring accuracy as fractions, unsmoothed cross-entropies and the full-training versus probe cosine. The probe array includes gradient norms and cosines, predicted and actual one-step gains and both losses saved relative to pre-update loss. The first visit has undefined correction cosine. No test-set outcomes are collected.
- [Per-seed CSV](../results/alignment/v1_B1-paired_a25_m9_add97f20_u201-400_t4000_mnist1k-10k_u41-160_201-400_e50_valhalf_s4001-4008.csv) gives within-seed means, exploratory parallel and perpendicular terms, quarterly summaries, target updates and trajectory checkpoints. Blank hits failed to reach the target three successive times. Gains favor B1 when positive. The later checkpoint is one window length after the intervention.
- [Chart](../results/alignment/v1_B1-paired_a25_m9_add97f20_u201-400_t4000_mnist1k-10k_u41-160_201-400_e50_valhalf_s4001-4008.png) shows directional alignment and held-out scoring curves. The optional tag follows the seed range before each extension. All other hyperparameters are fixed by this version and documented in the report and linked earlier experiments.

## 16. Plan 16 correction components

[Experiment 8](13_components.md) and [§8.16](03_echo_discounted_learning.md) use the following records. Run from the repository root. Analysis and tests work on CPU with PyTorch.

```powershell
python -B experiments/test_components.py -v
python -B experiments/analyze_components.py
```

To reproduce both panels on CUDA, choose the same unused alphanumeric tag throughout. Training the first panel requires local MNIST. Plotting requires Matplotlib. Output files are created exclusively.

```powershell
python -B experiments/component_ablation.py --tag replay1
python -B experiments/component_ablation.py --replication --tag replay1
python -B experiments/analyze_components.py --tag replay1 --csv --plot
```

- [component_ablation.py](../experiments/component_ablation.py) uses the Experiment 7 grid, native plain and B1 updates, deterministic CUDA reductions and a projection of the complete batch correction. The JSONL header gives device, software, seeds and grid. Each following row contains all four methods for one seed and setting. Each curve records step, scoring cross-entropy, scoring and training counts. The delayed and final fields are test counts. A null hit means no qualifying streak. Failure is the first checkpoint with nonfinite loss. The diagnostics contain projection scalars for nonzero proposals and the maximum normalized orthogonality error. Fixed hyperparameters are in the report.
- [analyze_components.py](../experiments/analyze_components.py) audits the common prefix, checkpoint grids, hits, delayed coverage and projection diagnostics. The CSV has one row per setting, seed and target. The 90% and 95% addition targets use scoring retention only. Accuracy is a fraction except gaps marked in percentage points. Savings are paired against the conventional arm. A missing saving or interaction is left blank. Recovery flags are defined only on eligible pairs.
- [test_components.py](../experiments/test_components.py) tests both native trainers against independent autograd gradients and projected weight, velocity and history updates. It also checks zero gradients, signed coefficients, delayed scoring, margins and decisions.

| Panel | Data |
|---|---|
| Addition and MNIST, seeds 5001–5008 | [Trajectories](../results/components/v1_C-B1-P-Q_global_a25_m9_add97f20_u201-400_t4000_mnist1k-10k_u41-160_201-400_e50_valhalf_s5001-5008.jsonl) · [Summary](../results/components/v1_C-B1-P-Q_global_a25_m9_add97f20_u201-400_t4000_mnist1k-10k_u41-160_201-400_e50_valhalf_s5001-5008.csv) |
| Addition replication, seeds 5009–5016 | [Trajectories](../results/components/v1_C-B1-P-Q_global_a25_m9_add97f20_u201-400_t4000_valhalf_s5009-5016.jsonl) · [Summary](../results/components/v1_C-B1-P-Q_global_a25_m9_add97f20_u201-400_t4000_valhalf_s5009-5016.csv) |
| Both addition panels | [Scoring accuracy curves and individual 99% crossings](../results/components/v1_C-B1-P-Q_global_a25_m9_add97f20_u201-400_t4000_valhalf_s5001-5016.png) |

## 17. Plan 17 direction controls

[Experiment 9](14_directions.md) and [§8.17](03_echo_discounted_learning.md#817-direction-controls-2026-12-29) use one matched five-arm run. From the repository root, audit the saved results and run the CPU tests with PyTorch.

```powershell
python -B -m unittest discover -s experiments -p "test_*.py"
python -B experiments/analyze_directions.py
```

For a fresh replay, use CUDA, local MNIST and the same unused alphanumeric tag in both commands. The tag follows `valhalf` before each extension. Files are created exclusively. Only plotting needs Matplotlib.

```powershell
python -B experiments/direction_controls.py --tag replay1
python -B experiments/analyze_directions.py --tag replay1 --csv --plot
```

- [direction_controls.py](../experiments/direction_controls.py) uses [the Experiment 8 runner](../experiments/component_ablation.py) with a custom intervention. It records perpendicular-only norms and feeds the two replay controls the corresponding scalar for each update. The fixed schedules and the distinction between matching the correction and matching the total gradient are in the report.
- [analyze_directions.py](../experiments/analyze_directions.py) reuses the [checkpoint audit and retention checks](../experiments/analyze_components.py) and checks the complete grid, scalar traces, warm-up, lengths, angles and Pythagorean identity. [test_directions.py](../experiments/test_directions.py) covers independent noise, different local gradients, optimizer state, malformed traces, ties, misses and the final margin.
- [Raw JSONL](../results/directions/v1_C-B1-Q-R-M_global_a25_m9_add97f20_u201-400_t4000_s6001-6016_mnist1k-10k_u41-160_201-400_e50_s6001-6008_valhalf.jsonl) starts with the device, software, grid, seeds and random seed offset. Each subsequent line contains a setting, seed and five trajectories with the same count fields as §16. The `norms` arrays follow active update order. On the perpendicular-only path `g`, `q` and `total` are ordinary, correction and combined lengths. On the replay paths `r` is the random correction length and `m` is the scaled gradient length. Each cosine uses that arm's ordinary gradient. Zero corrections have a placeholder cosine of zero.
- [Per-seed CSV](../results/directions/v1_C-B1-Q-R-M_global_a25_m9_add97f20_u201-400_t4000_s6001-6016_mnist1k-10k_u41-160_201-400_e50_s6001-6008_valhalf.csv) gives primary outcomes followed by 90% and 95% addition checks. Accuracies are fractions. A positive `q_saved` counts updates saved by perpendicular-only against that arm on common hits. Missing hits and unavailable comparisons are blank. A `q_win` includes retention and the accuracy margin. The joint decision excludes B1. Secondary checks omit delayed test values.
- [Addition chart](../results/directions/v1_C-B1-Q-R-M_global_a25_m9_add97f20_u201-400_t4000_s6001-6016_mnist1k-10k_u41-160_201-400_e50_s6001-6008_valhalf.png) shows median scoring accuracy and cumulative first crossings, with all seeds included. Retention is scored separately.

Two descriptive CSV columns help interpret the image results. `median_q_over_g` is the within-seed median ratio of correction to ordinary gradient length over nonzero corrections. `hit_before_correction` flags a shared hit before any example could have an echo. Such seeds remain in the decision denominator.

## 18. Plan 18 layer direction and temporal structure

[Experiment 10](15_structure.md) and [§8.18](03_echo_discounted_learning.md#818-layer-direction-and-temporal-structure-2026-12-29) use two matched modular addition panels. Audit both files on CPU with PyTorch from the repository root.

```powershell
python -B -m unittest discover -s experiments -p "test_*.py"
python -B experiments/analyze_structure.py
```

For a CUDA replay, use an unused alphanumeric suffix throughout. Output files are created exclusively. The plot needs Matplotlib. No image data is needed.

```powershell
python -B experiments/structure_controls.py --tag replay1
python -B experiments/temporal_repair.py --tag replay1
python -B experiments/analyze_structure.py --tag replay1 --csv --plot
```

- [structure_controls.py](../experiments/structure_controls.py) implements the four signed permutation controls, four within-layer interventions and time diagnostics. It uses the projection and training loop from [component_ablation.py](../experiments/component_ablation.py) and vector utilities from [direction_controls.py](../experiments/direction_controls.py). A CUDA graph replays five identical smoothed updates ten times per checkpoint. The first 50 tail updates of every arm are also executed normally. Any difference in weights or momentum stops the run.
- [temporal_repair.py](../experiments/temporal_repair.py) repeats conventional training and perpendicular-only EDL and applies ten projected least-squares iterations to the fixed within-layer map's output component. The optional `--geometry` flag runs the development check to update 400 on seed 0 and prints geometry only.
- [analyze_structure.py](../experiments/analyze_structure.py) audits trajectories and numerical tolerances before merging the repeated controls and computing decisions. [test_structure.py](../experiments/test_structure.py) exercises the signed permutations, preserved layer projections, time statistics, constrained correction, thresholds and rejection of mismatched anchors.
- [Plan 18 raw data](../results/structure/v1_add97f20_a25_m9_u201-400_t4000_valhalf_C-Q_GF-GT-LF-LT_E-H-O-EHO_s7001-7016.jsonl) and [Plan 18a raw data](../results/structure/v1_add97f20_a25_m9_u201-400_t4000_valhalf_C-Q-LTfixO_i10_s7001-7016.jsonl) use the trajectory fields in §16. The header carries grid, seeds, arms, RNG offset and lags. Per arm, `structure` contains maximum norm and angle errors, fractions of squared correction length summed over time in embedding, hidden and output order, and four temporal arrays. Each array holds mean absolute off-diagonal cosine, mean absolute difference from Q's corresponding cosines, then mean signed cosines at lags 1, 10, 50 and 100. Only the nonzero visits 202–400 enter those arrays. Regenerate the training runs for full vectors.
- [Combined CSV](../results/structure/v1_add97f20_a25_m9_u201-400_t4000_valhalf_C-Q_GF-GT-LF-LT-LTfixOi10_E-H-O-EHO_s7001-7016.csv) contains one row per seed, method and threshold. It keeps the invalid initial LT match, flagged by `valid=0`. The follow-up LT is labeled `LTfix`. Accuracy is a fraction. Positive `q_saved` is a saving by Q on common hits, `q_win` includes retention and the final margin, and blank recovery flags mean the conventional/Q pair was ineligible. [Chart](../results/structure/v1_add97f20_a25_m9_u201-400_t4000_valhalf_C-Q_GF-GT-LF-LT-LTfixOi10_E-H-O-EHO_s7001-7016.png) shows all primary hits and misses for the valid methods.

## 19. Plan 19 modular operation replication

[Experiment 11](16_operations.md) and [§8.19](03_echo_discounted_learning.md#819-modular-operation-replication-2026-12-29) use the paired runs below. Check the saved results on CPU with PyTorch from the repository root.

```powershell
python -B experiments/test_operations.py -v
python -B experiments/analyze_operations.py
```

To rerun on CUDA with generated pairs, choose the same unused alphanumeric suffix for both commands. The tag follows the seed range. Output creation is exclusive. Matplotlib is needed only for the chart.

```powershell
python -B experiments/operation_replication.py --tag replay1
python -B experiments/analyze_operations.py --tag replay1 --csv --plot
```

- [operation_replication.py](../experiments/operation_replication.py) builds each split and initialization once and clones it for five full-batch paths. Continuous EDL uses [MaskedEcho](../experiments/layer_grok.py) with all histories enabled. The other paths use [the analytic SGD step and one-block trainer](../experiments/factor_grok.py). CUDA graphs replay only fixed recurrences. The first small graph check at modulus 13 produced nonfinite values before the experiment began. The saved check uses a reduced-width model with the study's modulus and 20% split. It compares parameters, momentum and all applicable histories after 100 steps.
- [analyze_operations.py](../experiments/analyze_operations.py) audits the grid, counts, initial scores, shared B1 and LS400 prefix, consecutive hits, stopping and delayed checks. It regenerates training and test inputs to measure symmetry overlap. [test_operations.py](../experiments/test_operations.py) checks the operations, paired sampling, full-history updates against [the original trainer](../src/loo_toy.py), conventional updates against autograd, thresholds, failures, misses and ties.
- [Raw JSONL](../results/operations/v1_mul-sub-x2y2_p97_f20-30_m9_full-a25_B1u201-400_LS400_SGD_LS0_lr1wd02_lr2wd01ls30_v50_t6000_d200_s1-4.jsonl) starts with device, software, graph errors, ordered grid and stopping parameters. Each subsequent record contains all five methods for one operation, fraction and seed. Curves store update counts, training, validation and test correct counts, and validation cross-entropy. A null hit means no qualifying streak. Failure records a nonfinite checkpoint.
- [Per-run CSV](../results/operations/v1_mul-sub-x2y2_p97_f20-30_m9_full-a25_B1u201-400_LS400_SGD_LS0_lr1wd02_lr2wd01ls30_v50_t6000_d200_s1-4.csv) has one row per trajectory. Accuracies are fractions. `hit` is the third validation check and `first_unseen` is the descriptive first 99% crossing on the combined unseen split. Positive `saved_*` means fewer updates than that comparator on a common hit. `joint` requires the win against every designated comparator. Blank entries denote inapplicable comparisons or missing observations. `related_test` counts test inputs related to a training pair under the specified symmetries. `unrelated_floor` bounds delayed accuracy from below on all remaining test pairs by assigning every error to them.
- [Chart](../results/operations/v1_mul-sub-x2y2_p97_f20-30_m9_full-a25_B1u201-400_LS400_SGD_LS0_lr1wd02_lr2wd01ls30_v50_t6000_d200_s1-4.png) shows individual hits and misses. The two training fractions have separate horizontal scales. Fixed hyperparameters and the differences from the seed-0 log are in the report.

---

## 20. Plan 20 transformer transfer

[Experiment 12](17_transformer.md) and [§8.20](03_echo_discounted_learning.md#820-transformer-transfer-2026-12-29) use these files. Run from the repository root with PyTorch. The following checks use the saved results and need no GPU.

```powershell
python -B experiments/test_transformer.py -v
python -B experiments/analyze_transformer.py
```

To reproduce on CUDA, choose an unused alphanumeric tag and keep it the same throughout. The scripts append it just before each file extension and create outputs exclusively. Matplotlib is required for the chart. A different development selection stops the paired runner so the named comparison cannot silently change. The verification step expects the environment used for the paired run.

```powershell
python -B experiments/transformer_screen.py --tag replay1
python -B experiments/transformer_transfer.py --tag replay1
python -B experiments/verify_transformer.py --tag replay1
python -B experiments/analyze_transformer.py --tag replay1 --csv --plot
```

- [transformer_screen.py](../experiments/transformer_screen.py) produces the [seed-0 JSON](../results/transformer/v1_add97f30_tf128h4ff512_freeze1000_u1001-1200_lr001wd1_b90-98_a25e-2to-9_s0.json). The file names the full candidate range. It records an eager check and training-only stability checks in descending discount order up to the first success.
- [transformer_transfer.py](../experiments/transformer_transfer.py) produces the [four-seed JSONL](../results/transformer/v1_add97f30_tf128h4ff512_AdamW-Frozen-EDL_a25-0025_u1001-1200_lr001wd1_b90-98_v100_t30000_d500_s8001-8004.jsonl). The header records the environment and fixed configuration. Each seed has a shared warmup time, relative weight changes at update 1,200 when available and four trajectories. The labels `EDL` and `small` refer to 0.25 and 0.0025. Each curve stores counts and losses on training and validation. The delayed test count is separate. A failure records the first detected nonfinite checkpoint. The runner uses [echo layers](../src/echo_layers.py), an answer-position readout and CUDA graphs.
- [verify_transformer.py](../experiments/verify_transformer.py) produces the [ten-step replay JSON](../results/transformer/v1_add97f30_tf128h4ff512_AdamW-Frozen-EDL_a25-0025_u1001-1200_lr001wd1_b90-98_v100_t30000_d500_s8001-8004_verify10.json). It repeats the four warmups, then checks the original full-token trainer on each update. Each boolean records finiteness of the named state. It also compares eager and graph weights on the secondary and AdamW paths.
- [analyze_transformer.py](../experiments/analyze_transformer.py) checks the paired grid, shared prefixes, diagnostics, consecutive thresholds, stopping and delayed retention. The [CSV](../results/transformer/v1_add97f30_tf128h4ff512_AdamW-Frozen-EDL_a25-0025_u1001-1200_lr001wd1_b90-98_v100_t30000_d500_s8001-8004.csv) gives one row per arm and seed. Accuracies are fractions. The milestone columns give third checks. Positive `saved_*` counts updates saved on common retained hits. A blank denotes an unavailable or inapplicable value. The [chart](../results/transformer/v1_add97f30_tf128h4ff512_AdamW-Frozen-EDL_a25-0025_u1001-1200_lr001wd1_b90-98_v100_t30000_d500_s8001-8004.png) plots validation curves, qualifying checks and primary failures.
- [test_transformer.py](../experiments/test_transformer.py) checks model and gradient equivalence, frozen updates, the original echo trainer, explicit per-example autograd, stability selection, threshold streaks, the deadline, retention and paired wins.

---

## 21. Plan 21 transformer instability

[Experiment 13](18_instability.md) and [§8.21](03_echo_discounted_learning.md#821-transformer-instability-2026-12-29) use the following files. Check the saved runs and reference tests on CPU from the repository root.

```powershell
python -B experiments/test_instability.py -v
python -B experiments/analyze_instability.py
```

To repeat the GPU runs, choose a shared unused alphanumeric suffix. Files are created exclusively with the suffix immediately before the extension. Replays use deterministic float32 PyTorch and compare the original seeds' warmup scores exactly with [Experiment 12](#20-plan-20-transformer-transfer), so changes in hardware or software can break the check. Only the plot requires Matplotlib.

```powershell
python -B experiments/transformer_instability.py --tag replay1
python -B experiments/transformer_splice.py --tag replay1
python -B experiments/transformer_horizon.py --tag replay1
python -B experiments/transformer_horizon.py --pair --tag replay1
python -B experiments/analyze_instability.py --tag replay1 --csv --plot
```

- [transformer_instability.py](../experiments/transformer_instability.py) uses the Experiment 12 optimizer, model and history updates. Mask bits 1, 2, 4, 8, 16, 32 and 64 enable token, position, QKV, attention output, FC1, FC2 and readout respectively. The [short JSONL](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1010_a25_all128_s8001-4_edges_s8101-4_full0025-unit.jsonl) records configuration, per-seed warmup and trajectories. Full-mask paths include local measurements in header order. The first history records effective gradient gain, relative parameter correction and diagonal scale statistics for the two standard discounts. Table norms sum repeated row contributions before squaring. Unit scaling applies only to history updates.
- [transformer_splice.py](../experiments/transformer_splice.py) saves [matched replays and weight swaps](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1010_a25_splice128_drop99_s8001-4_8101-4.json). Each hybrid array index selects module weights from EDL using the same bits and takes the rest from the matched frozen control. The gradient differences include both the effect of discounting and earlier model divergence.
- [transformer_horizon.py](../experiments/transformer_horizon.py) saves [the full-window runs](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_solo-0-5-19-25-74-81-127_full0025_s8201-4.jsonl) and, with `--pair`, [the post-hoc pair](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_pair10_s8201-4.jsonl). Both record the first bad update or continue through update 1,200. The four seeds are distinct from the short runs.
- [analyze_instability.py](../experiments/analyze_instability.py) audits the panels, initial scores, stopping rules, control agreement, splice endpoints and subset selections. In the [short CSV](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1010_a25_all128_s8001-4_edges_s8101-4_full0025-unit_runs.csv) and [long CSV](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_solo-0-5-10-19-25-74-81-127_full0025_s8201-4.csv), `failure` is the first detected nonfinite step, `drop` the first finite training score below 99% and `intact` indicates a finite run ending at or above 99%. Empty cells indicate missing events or observations. The [layer CSV](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1010_a25_all128_s8001-4_edges_s8101-4_full0025-unit_layers.csv) combines paired switch counts, solo and swap decisions and median norms and ratios. The [chart](../results/instability/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1010_a25_all128_s8001-4_edges_s8101-4_full0025-unit.png) shows the initial correction and outcomes by seed.
- [test_instability.py](../experiments/test_instability.py) checks masked updates against dense per-example autograd and the original paths, repeated embedding rows, unit scaling, local statistics, hybrid weights, subset comparisons and failure classification.

---

## 22. Plan 22 adaptive echo limits

[Experiment 14](19_limits.md) and [§8.22](03_echo_discounted_learning.md#822-adaptive-echo-limits-2026-12-29) compare two ways of distributing the same amount of echo correction. Run these checks from the repository root with PyTorch. They need no GPU.

```powershell
python -B experiments/test_limits.py -v
python -B experiments/analyze_limits.py --reference
```

To rerun on CUDA, use the same unused alphanumeric suffix throughout. The suffix precedes the extension in each output. File creation is exclusive. Matplotlib is required only for plotting.

```powershell
python -B experiments/echo_limits.py --tag replay1
python -B experiments/limit_transfer.py --tag replay1
python -B experiments/limit_reference.py --tag replay1
python -B experiments/analyze_limits.py --tag replay1 --reference --csv --plot
```

- [echo_limits.py](../experiments/echo_limits.py) uses the original [echo layers](../src/echo_layers.py) with a callable discount that records direct corrections. It runs the [development screen](../results/limits/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_match1e-4_caps1-3e-3to-6_d500_s0.json). The file name identifies the grid, and the JSON lists the attempted caps in order. Each trace includes the number of forward evaluations, total correction norm, realized subtraction norm and a row per site in header order. Layer fields are the ordinary output norm, unscaled echo norm, discount, scaled correction norm and realized subtraction norm. All use the same current inputs.
- [limit_transfer.py](../experiments/limit_transfer.py) writes the [evaluation JSONL](../results/limits/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_match1e-4_local-global-frozen_c1e-05_stress3e-05_v100_t30000_d500_s8301-4.jsonl). The selected cap and the adjacent stress cap appear in the name. The header records device, software, model, protocol and sites. Each seed includes stress windows, the three main trajectories, training and validation counts, any delayed test count, timing and additional peak allocation. The frozen reference uses [Experiment 12's trainer](../experiments/transformer_transfer.py).
- [analyze_limits.py](../experiments/analyze_limits.py) audits pairing, cap calculations, scalar equality, aggregate matching, stopping and retention. The [run CSV](../results/limits/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_match1e-4_local-global-frozen_c1e-05_stress3e-05_v100_t30000_d500_s8301-4_runs.csv) gives validation milestones and paired savings in updates. The [matching CSV](../results/limits/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_match1e-4_local-global-frozen_c1e-05_stress3e-05_v100_t30000_d500_s8301-4_match.csv) includes the development screen, stability and maximum relative mismatch before and after floating-point subtraction. A prefix ends when no further target exists. The [site CSV](../results/limits/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_match1e-4_local-global-frozen_c1e-05_stress3e-05_v100_t30000_d500_s8301-4_sites.csv) reports per-seed medians over noninitial steps, the number of local discounts below 0.25 and each site's share of total squared correction. The [chart](../results/limits/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_match1e-4_local-global-frozen_c1e-05_stress3e-05_v100_t30000_d500_s8301-4.png) combines site measurements with validation trajectories. CSV accuracies, ratios, shares and errors are fractions. Blank entries denote unavailable or inapplicable values.
- [test_limits.py](../experiments/test_limits.py) checks detached scaling, zero and impossible targets, unchanged fixed-discount updates, matched gradient and logit agreement with explicitly discounted per-example networks, uniformity and prefix classification.
- [limit_reference.py](../experiments/limit_reference.py) saves the [separate seed-8004 replay](../results/limits/v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_match1e-4_local-global-frozen_c1e-05_v100_t30000_d500_reference_s8004.json) and compares its frozen trajectory with the archived Experiment 12 run. Omit this command and the analyzer's `--reference` option to reproduce just the primary study. The reference is excluded from every CSV and plot.

---

## 23. Plan 23 gradient forecasts

[Experiment 15](20_forecast.md) and [§8.23](03_echo_discounted_learning.md#823-gradient-forecasts-2026-12-30) use these files. Check the saved forecasts and scores from the repository root with PyTorch and NumPy on CPU.

```powershell
python -B experiments/test_forecast.py -v
python -B experiments/analyze_forecast.py
```

For CUDA reproduction use the four raw MNIST files in the README and a shared unused alphanumeric tag. Each command creates new files with the tag before the extension. Keep the order to record every forecast before measuring any evaluation outcome. Leaving out `--stage` runs all three stages consecutively. Matplotlib is required for export.

```powershell
python -B experiments/predict_benefit.py --stage calibrate --tag replay1
python -B experiments/predict_benefit.py --stage forecast --tag replay1
python -B experiments/predict_benefit.py --stage evaluate --tag replay1
python -B experiments/analyze_forecast.py --tag replay1 --export
```

- [gradient_forecast.py](../experiments/gradient_forecast.py) computes the ordinary training gradient Gram matrix, summarizes it, standardizes predictors on calibration rows and fits a class-balanced ridge classifier. The geometry predictor uses only the six scale-free features. The random training subset uses the case seed plus 150,000.
- [predict_benefit.py](../experiments/predict_benefit.py) reuses the [modular](../experiments/operation_replication.py) and [image](../experiments/image_b1.py) updates and pairs branches at the start of the echo window. The [calibration file](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_add-mul_s8401-4.jsonl) contains training features, validation counts and labels. The [prediction file](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_sub-x2y2_s8501-8_predictions.jsonl) stores calibration means, scales and coefficients in the header and the scores in each forecast. The [outcome file](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_sub-x2y2_s8501-8_outcomes.jsonl) includes validation counts starting at the first scheduled check, first sustained hit, delayed validation retention and test correct count when available. Case size is the training percentage for arithmetic or number of images for MNIST.
- [analyze_forecast.py](../experiments/analyze_forecast.py) checks the grid, chronology, reproduced predictors, identical features at the fork, validation streaks, delayed scores and labels. The [CSV](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_sub-x2y2_s8501-8.csv) has one row per evaluation pair. Positive scores predict a benefit. `saved` is the fraction of control updates saved on common hits. `confirmed` adds the B1 delayed test requirement. Empty cells indicate no measurement. The [metrics JSON](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_sub-x2y2_s8501-8.json) contains confusion counts, balanced accuracy and ranking statistics, the within-setting permutation results and sensitivity checks. The [chart](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_sub-x2y2_s8501-8.png) shows scores against observed labels.
- [test_forecast.py](../experiments/test_forecast.py) compares both Gram implementations to dense autograd and checks invariance, fit, split isolation, forecast-only execution, decision thresholds, ties and blocked permutations.

Plan 23b tests the reverse ranking separately on four settings with fresh seeds. Reuse the original tag and run these commands after the primary study. For a CPU audit of the saved follow-up, use `python -B experiments/analyze_forecast.py --recheck`.

```powershell
python -B experiments/predict_benefit.py --recheck --tag replay1
python -B experiments/analyze_forecast.py --recheck --tag replay1 --export
```

The [follow-up predictions](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_recheck_sub40-50_x2y230_M1kearly_s8601-8_predictions.jsonl), [outcomes](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_recheck_sub40-50_x2y230_M1kearly_s8601-8_outcomes.jsonl) and [CSV](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_recheck_sub40-50_x2y230_M1kearly_s8601-8.csv) retain the original sign. The [separate permutation result](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_recheck_sub40-50_x2y230_M1kearly_s8601-8.json) tests lower scores as evidence for a benefit. No fitting occurs on follow-up outcomes.

## 24. Plan 25 redundancy checks

[check_redundancy.py](../experiments/check_redundancy.py) checks the binary information example, linear EDL residual recurrence, weight-preserving splits, common-direction cancellation, loss bias and conflicting-label instability in [the redundancy note](22_redundancy.md). Run at the repository root with NumPy on CPU. The first command recomputes and compares the saved report. The second regenerates the deterministic file.

```powershell
python -B experiments/check_redundancy.py
python -B experiments/check_redundancy.py --save
```

The [JSON report](../results/redundancy/v1_linear_lr0.5_a0.5_m0_wd0_t2-64_copies1-2-4_split1-3_noise0.25.json) records toy calculations only. The name encodes learning rate, discount, momentum, decay, update endpoints, copy counts, selective split ratio and binary error probability. The script fixes the features, targets, weights, zero initialization and comparison arms. No data download, model checkpoint or GPU is needed.

## 25. Plan 26 peer gate probe

[probe_gate_return.py](../experiments/probe_gate_return.py) measures how subtracting one source's discounted first-layer history would change the ReLU masks used in other examples' backward passes. [Plan 26 analysis](23_gate_return.md) describes the proposed use in EDL. Both probes leave the B1 trajectory unchanged. Run from the repository root. The saved runs used PyTorch 2.14.0+cu130, CPU, two threads and FP32. Add `--save` to a command to regenerate its JSON. Without that flag it prints summaries only.

```powershell
python -B experiments/probe_gate_return.py
python -B experiments/probe_gate_return.py --track
```

The [32-source report](../results/gate_probe/v1_add97_f20_d128_h512_lr1_wd02_m9_B1a25_u201-400_t225-300-399_first32_allpeers_s0_cpu2_fp32.json) reads the most recent update. The [eight-source follow-up](../results/gate_probe/v1_add97_f20_d128_h512_lr1_wd02_m9_B1a25_u201-400_t225-300-399_momentum_first8_allpeers_s0_cpu2_fp32.json) also tracks momentum, decay and cyclic reassignments. Filenames encode addition modulo 97, 20% training, embedding and hidden widths, learning rate, weight decay, momentum, B1 discount, active updates, readout times, source subset, all peers, seed, CPU threads and precision. Data are generated locally. Both commands check contractions against explicit matrices for the first source at the checkpoints. Neither command evaluates test performance.


## 26. Plan 27 final comparison and manuscript

[Protocol and outcomes](24_comparison.md) · [Editable manuscript](../paper/edl.md) · [PDF](../output/pdf/edl.pdf)

Run from the repository root. The analysis reads the existing records and needs no GPU. Use the replay tag for a new CUDA run. The trainer and exporter refuse to overwrite existing records.

```powershell
python -B experiments/test_final_compare.py
python -B experiments/analyze_final.py
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
python -B experiments/final_compare.py --tag replay1
python -B experiments/analyze_final.py --tag replay1 --export
```

* [final_compare.py](../experiments/final_compare.py) builds grouped splits, checks analytic gradients against a dense FP64 autograd reference on CUDA, warms the kernels, runs the development grid, locks the choices, then runs confirmation. It imports the existing model, analytic SGD and B1 implementations. The full-history implementation stores positive displacements directly. The trainer sets deterministic PyTorch algorithms. The initial run used one CPU thread, Windows, PyTorch 2.14.0+cu130, FP32 with highest matmul precision and an RTX 5060 Laptop GPU.
* [test_final_compare.py](../experiments/test_final_compare.py) checks partition independence under reversal, agreement with the original full and one-block updates, selection, misses, margins, retention, and arithmetic on CPU. [analyze_final.py](../experiments/analyze_final.py) reconstructs outcomes from integer counts, verifies the development choices and paired coverage, and computes seed-level statistics. Run with assertions enabled.
* [results/final/](../results/final/) uses a common versioned filename. The stem encodes addition modulo 97, grouped 20% training, momentum, rates and decay, label smoothing grid, discount grid, normalized radii, unnormalized scales, EMA decay and gains, active window, check interval, deadline, retention delay, and both seed ranges. The header gives exact values, protocol text, simulator checks and the training script digest. The optional tag follows the last seed. The JSONL holds the header, 56 development runs, locked selection, 96 confirmation runs and completion timestamp. Each run records all scheduled checks including peak allocated bytes and cumulative modeled tera-operations. Missing test counts indicate development, failure or no hit. The CSV has one row per run. The JSON summarizes retained runs, conditional paired savings in percent and decision counts. A positive saving favors the left method.
* [paper/figure.py](../paper/figure.py) produces [grouped.png](../paper/grouped.png) from the original CSV. [paper/render.py](../paper/render.py) converts the manually edited Markdown, figure and page breaks to the research PDF using ReportLab and Matplotlib's DejaVu fonts. Both commands replace only the corresponding derived output. The manuscript is a dated account of the original run. Replays do not automatically replace its results.

```powershell
python -m pip install matplotlib reportlab
python -B paper/figure.py
python -B paper/render.py
```
