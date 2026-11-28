# Evidence checklist for "Removing the Network's Own Echo"

This checklist maps every substantive technical claim in `blog/echo-discounted-learning.md` to the artifact or source that supports it.

**How it was produced.** No experiment, test, training job or benchmark was run, restarted or resumed. No code or experimental artifact was modified. Evidence was gathered by reading files and by read-only parsing of saved JSON/JSONL logs (`json.load` + print). No metric was recomputed. The only new files are the two in `blog/`.

## Legend

**Type**

| Code | Meaning |
|---|---|
| OBS | observed result in a saved artifact |
| INT | interpretation of observed results |
| HYP | hypothesis, not tested |
| UNF | unfinished or never run |
| DER | derivation or analysis (math) |
| REF | external literature |
| META | about the process |

**Status**

| Code | Meaning |
|---|---|
| ✅ SUPPORTED | directly in a saved artifact |
| 🟡 SESSION-ONLY | appears only in the working session's terminal output or tool results, which are not saved to disk; true as recorded there, but a reader cannot verify it from the repository |
| ⚠️ PARTIAL | supported with caveats noted |
| ❌ UNSUBSTANTIATED | cannot be supported from available materials |

Paths are relative to the repository root, `new allgooooo/`.

---

## A. Framing and process

| ID | Claim | Type | Evidence | Status |
|---|---|---|---|---|
| A1 | The method is **not** backpropagation-free; it evaluates ordinary gradients at a modified parameter point | OBS | `src/loo_toy.py` (hand-written chain-rule backward, lines 90–103); `src/echo_layers.py` / `src/loop_mlp.py` (`loss.backward()`) | ✅ |
| A2 | The user's request describes the work as "a learning algorithm without backpropagation" | META | The request text; contradicted by A1 | ⚠️ Flagged: the description does not match the repository |
| A3 | A sibling directory holds earlier, separate experiments whose doc titles describe gradient-free rules | META | Directory listing of `../docs/` seen at session start (e.g. `02_consolidated_reading.md`, "a gradient-free learning rule"; `05_population_conditioning.md`) | 🟡 Titles only; contents and results **not** inspected or verified |
| A4 | The work was produced in an AI coding-agent session from a goal statement supplied by the author | META | Session record | 🟡 |
| A5 | The goal statement asked for a new learning principle, not an optimizer or hyperparameter change, with strong baselines and honest reporting | META | The session's first user message (paraphrased in the blog) | 🟡 |
| A6 | The bar of four criteria | META | `docs/00_prior_art_and_limitations.md` §1 | ✅ |
| A7 | The work stopped when the author halted all jobs during the generality phase | META | Session record ("stop everything"); `results/base_tf64.jsonl` is empty; no `results/e5/untied_*a0.25*exact.json` exists | ✅ for the effect / 🟡 for the event |
| A8 | The **reason** for stopping | — | Not recorded anywhere | ❌ UNSUBSTANTIATED; the blog says so |
| A9 | Hardware: RTX 5060 Laptop GPU (8 GB); PyTorch 2.14.0+cu130 | META | Session environment check | 🟡 |
| A10 | A blog-ready AI disclosure is appropriate | META | Editorial suggestion | n/a; for the author to decide |

## B. Prior-art map and "collapse" analyses

| ID | Claim | Type | Evidence | Status |
|---|---|---|---|---|
| B1 | Map of families and representative methods | META / REF | `docs/00` §2; the cited papers are verified in section J | ✅ (map) / see J |
| B2 | Single-example updates generalize through the (preconditioned) kernel | DER | `docs/00` §3, C1. A standard first-order identity, consistent with [14] | ✅ as an analysis; not peer-reviewed |
| B3 | "Maximize transfer" reduces to gradient alignment (Reptile / MER / Fish); "validate past updates" reduces to IDBD | DER | `docs/00` §3, C4 and C5 | ⚠️ Informal arguments in the notes; not checked against those papers' derivations |
| B4 | "Principled derivations kept landing on known methods" | INT | `docs/00` §3, Consequence | ⚠️ A judgement by the notes' author |

## C. Testbed and diagnostic

| ID | Claim | Type | Evidence | Status |
|---|---|---|---|---|
| C1 | Task: all 9,409 pairs mod 97, random split by seed | OBS | `src/data.py: modular` | ✅ |
| C2 | ModMLP architecture (97×128 embedding with N(0,1) init; 256→512 ReLU; 512→97); about 194k parameters | OBS | `src/models.py: ModMLP`; the count follows from the shapes (12,416 + 131,584 + 49,761) | ✅ |
| C3 | Full-batch training, so one step equals one epoch | OBS | `experiments/e1_loo_grok.py`, `base_grok.py` (whole training set per step) | ✅ |
| C4 | AdamW (lr 1e-3, wd 1) at 30% train: test ≥ 99% at step 11,200; wd 3: 8,600; wd 0.3: none in 20k | OBS | `results/base_grok_frac0.3.jsonl` (`method=adamw`) | ✅ |
| C5 | AdamW at 20%: 42,250; at 15% and 10%: none in 50k; wd 0.1 and 0 at 30%: none | OBS | `results/diag_grok_sweep.txt` | ✅ |
| C6 | Readout diagnostic numbers in Table 2 | OBS | `results/diag_grok_readout_seed0.json` (`B_refit_test_lam0.001`, `C_cv_lam0.001`) | ✅ |
| C7 | "Memorization lives in the features; readout-level cross-validation is fooled by it" | INT | Follows from C6 | ⚠️ Interpretation |

## D. Mechanism, implementation and math

| ID | Claim | Type | Evidence | Status |
|---|---|---|---|---|
| D1 | Echo update with the gain η/(1−μ) and decay (1−ηλ) | OBS | `src/loo_toy.py` lines 126–137 (quoted) | ✅ |
| D2 | Discounted-point forward pass | OBS | `src/loo_toy.py` lines 64–74 (quoted) | ✅ |
| D3 | Identity control uses a fixed random permutation | OBS | `src/loo_toy.py` (`self.perm`, `_src`) | ✅ |
| D4 | Attribution invariant error 1.7% / 0.68% / 0.25% at steps 800 / 1,600 / 2,400; 9.0 at step 0 | OBS | `results/e1/sgd_std_frac0.3_wd0.01_a1.0_s0.json` (`inv_err`) | ✅ The step-0 explanation is ⚠️ INT, though consistent with the code |
| D5 | Linearized dynamics dz̃/dt = −η(K − αD)(z̃ − y); stability iff α ≤ λ_min(C) | DER | `docs/01` §3, §7.5; `docs/03` §2. The algebra was re-checked while writing the blog | ✅ as a derivation in a simplified model (squared loss, fixed J, gradient flow, no momentum/wd); **not** a statement about the cross-entropy experiments |
| D6 | The α = 1 instability was predicted before the runs; the general α ≤ λ_min(C) condition was derived after the α = 1 failure | META | `docs/01` §3(b) (pre-run) and §7.5 (post-run) | ✅ (blog §4 wording corrected to match) |
| D7 | Echo storage ≈ 2.2 GB for N = 2,822 | OBS | Tensor shapes in `src/loo_toy.py`; `docs/01` §4 | ✅ (arithmetic from shapes) |
| D8 | Gradient check errors 1.8e-7 / 3.6e-7 / 6.0e-8 | OBS | Session terminal output | 🟡 |
| D9 | ~35 ms per full-batch step | OBS | Session terminal output | 🟡 |
| D10 | Factored first layer exact to 1.2e-7 under SGD; factored Adam relative error 0.84 | OBS | Session terminal output | 🟡 |
| D11 | The generic layer-wise trainer matches the analytic trainer to about 1e-9 and gives the same λ_min (0.4088) | OBS | Session terminal output | 🟡 |
| D12 | The vmap trainer was too slow (50 steps in 127 s) | OBS | `results/e4/mlp_edl_add_frac0.3_lr1.0_wd0.02_a0.25_kNone_ls0.0_s0_smoke.json` (`secs`) | ✅ (measured under GPU contention) |
| D13 | "Adam's preconditioner inflates per-example echoes" as the cause of divergence | INT | `docs/01` §7.1. Consistent with E2 (own-echo diverges, random-echo does not) but not directly measured | ⚠️ |

## E. Exploratory results (development seed 0)

| ID | Claim | Type | Evidence | Status |
|---|---|---|---|---|
| E1 | AdamW α = 1 LOOP: loss 4.60 → 2.8e6 → 3.9e7 → 2.9e16; train ≈ 0.016; test 0.008 | OBS | `results/e1/loo_frac0.3_wd1.0_a1.0_s0.json` | ✅ |
| E2 | AdamW identity control did not diverge (train 0.990, test 0.360 at step 12k) | OBS | `results/e1/adam_rand_frac0.3_wd1.0_a1.0_s0.json` | ✅ Not reported in the repository docs |
| E3 | P1 failed under AdamW: meter 0.000 to step 9,500 and 0.008 at 12k, with test 0.999; random-echo meter 0.987–0.999 | OBS | `results/e1/std_frac0.3_wd1.0_a1.0_s0.json` (`loo_own`, `loo_rand`) | ✅ |
| E4 | P1 failed under SGD: meter ≈ 0.09 with test 1.0 | OBS | `results/e1/sgd_std_frac0.3_wd0.01_a1.0_s0.json` | ✅ |
| E5 | α-sweep table (Table 3), including step-300 accuracies, the α = 0.5 peak of 0.98 and collapse to 0.29, and α = 1 loss 4.92 | OBS | `results/e1/sgd_*_frac0.3_wd0.01_a*_s0.json`; `results/e1_sgd_alpha.log`; `results/e1_sgd_frac0.3.log` | ✅ |
| E6 | Identity control α = 0.25: 1,700 vs 1,600 for SGD | OBS | `results/e1/sgd_rand_frac0.3_wd0.01_a0.25_s0.json` | ✅ |
| E7 | λ_min(C) along SGD (Table 4) | OBS | `results/a1/ntk_spectrum_frac0.3_s0.json` (`loss_lmin`) | ✅ |
| E8 | "The λ_min ≈ 0.40 plateau is consistent with the α boundary" | INT | E5 + E7 | ⚠️ A single model and seed |
| E9 | The late loss rise at α = 0.25 (0.353 → 0.702) is explained by the λ_min collapse | HYP | Loss values in `results/e1/sgd_loo_frac0.3_wd0.01_a0.25_s0.json`; the explanation is untested | ⚠️ Values ✅, explanation HYP |
| E10 | Meter calibration (Table 5) | OBS | `results/e1/sgd_std_frac0.3_wd0.01_a1.0_s0_meter.json` | ✅ |
| E11 | "α ≈ 0.25 makes training examples test-like; EDL's update approximates a held-out gradient" | INT | E10 + G9 | ⚠️ Interpretation |
| E12 | Baseline table (Table 6) | OBS | `results/base_grok_frac0.3.jsonl`, `base_grok_muon.jsonl`, `base_grok_sgd.jsonl`, `base_grok_sgd_fine.jsonl`, `base_grok_ls.jsonl` | ✅ |
| E13 | 24 distinct plain-SGD lr/wd configs at 30% train; best 1,200 (lr 2, wd 0.01) | OBS | Same files (counted read-only) | ✅ `docs/01` and `docs/03` say "21": a discrepancy |
| E14 | EDL lr/wd grid: best 300 (lr 2, wd 0.01); 6 of 9 configs ≤ 600 | OBS | `results/e1_sgd_loopgrid.log` (8 lines) + `results/e1/sgd_loo_frac0.3_wd0.01_a0.25_s0.json` | ⚠️ The log lines carry no configuration labels; mapping them to (lr, wd) relies on the 🟡 session command order. The filenames omit lr, so files overwrote each other; only 3 configs are confirmed by surviving JSON (`*_grid.json`) |
| E15 | Grokfast, ⊥Grad and Muon-style are our re-implementations, not the authors' code | OBS | `experiments/base_grok.py` | ✅ |
| E16 | Label smoothing at 15%: final 0.949, 50% test at step 6,400 (20k steps) | OBS | `results/base_grok_ls.jsonl` | ✅ |
| E17 | At 15% train, no plain-SGD (15 distinct configs, 16 runs) or AdamW (3) config exceeded 0.016 | OBS | `results/base_grok_lowfrac_broad.jsonl`, `results/base_grok_sgd_fracs.jsonl` | ✅ `docs/02` Amendment A says "24 plain-SGD", which counted the 10% sweep too: a discrepancy |
| E18 | Low-fraction development table (Table 7) | OBS | `results/e1/sgd_*_dev.json`; `results/e1_sgd_fracs_dev.log`; `results/e1_sgd_fracs_ctrl.log` | ✅ |
| E19 | Function-space variant: best 800 steps at 30%; at most 0.727 at 15% | OBS | `results/base_grok_floop.jsonl` | ✅ |
| E20 | "Parameter-space removal matters beyond logit correction" | INT | E19 vs E18 | ⚠️ One comparison; the function-space variant used a constant self-kernel |
| E21 | EDL + label smoothing: 0.896 / 0.938 vs EDL alone 0.982 | OBS | `results/e1/sgd_loo_frac0.15_*_ls0.3_s0_probe.json`, `results/e1/sgd_loo_frac0.15_lr1.0_wd0.02_a0.25_ls0.0_s0_probe.json` | ✅ |
| E22 | Oracle alignment probe (Table 8) | OBS | `results/e1/*_probe.json` (`cos_test`); `results/e1/sgd_std_frac0.15_lr1.0_wd0.02_a1.0_s0_dev.json` | ✅ |
| E23 | "EDL's update turns toward the test gradient about 4,000 steps earlier than label smoothing's" | OBS | E22: first positive checkpoint at 1,600 vs 5,600 | ✅ (at 800-step probe resolution) |

## F. Protocol

| ID | Claim | Type | Evidence | Status |
|---|---|---|---|---|
| F1 | Exploration used seed 0; methods, budgets and criteria were frozen before seeds 1–4 | META | `docs/02` header and Amendment A ("before any run on seeds 1–4") | ⚠️ The document states it; file timestamps or a version history proving the order were not checked (the folder is not a git repository) |
| F2 | The AdamW confirmatory baseline in the original `docs/02` table was dropped and never run | OBS | `docs/02` Amendment A; `results/conf/baselines.jsonl` contains only `ls=0.3` and `ls=0.0` SGD runs | ✅ |
| F3 | Logging every 100 steps (baselines) vs 200 steps (confirmatory EDL) | OBS | `args.every` in `results/e1/*_conf.json`; `base_grok.py` checks every 100 steps | ✅ |
| F4 | "Coarser logging can only delay detected crossings, so it disadvantages EDL" | DER | Logical consequence of F3 | ✅ |
| F5 | Wall-clock: EDL 6k steps in 134–568 s; baselines 30k steps in 24–401 s; GPU shared by concurrent jobs | OBS | `secs` fields in `results/e1/*_conf.json`, `results/conf/baselines.jsonl`; concurrency 🟡 from the session | ✅ / 🟡 |
| F6 | No compute-matched comparison was performed | UNF | No such artifact exists | ✅ (absence confirmed by inventory) |

## G. Confirmatory results

| ID | Claim | Type | Evidence | Status |
|---|---|---|---|---|
| G1 | The full confirmatory table and "6/6 criteria PASS on 4/4 seeds" | OBS | `results/conf/criteria.txt` (saved output of `experiments/analyze_conf.py`); underlying `results/e1/*_conf.json`, `results/conf/baselines.jsonl`, `results/conf/loop_chain.log` | ✅ |
| G2 | Per-seed step ratios (1.25–1.75×; 2.5–4.5×; > 13.6× to > 15×, and 5.7×) | OBS | Arithmetic on G1 | ✅ |
| G3 | EDL's final accuracy at 15% exceeds label smoothing's by 0.13 / 0.16 / 0.28 / 0.04 | OBS | Arithmetic on G1 | ✅ |
| G4 | The repository's "1.5×", "3–4×" and "≥ 6×" summaries are roundings; "≥ 6×" is violated by seed 4 (5.7×) | OBS | `README.md`; `docs/02` Results; `docs/03` §3 vs G1 | ✅ Discrepancy flagged |
| G5 | Identity control at 15% = 0.000 on all seeds; at 20% = 0.973 / 0.965 / 0.730 / 0.970 | OBS | G1 | ✅ |

## H. Generality checks

| ID | Claim | Type | Evidence | Status |
|---|---|---|---|---|
| H1 | Other operations (Table 9), single seed | OBS | `results/e1/sgd_loo_{sub,mul,x2y2}_*_gen.json`; `results/base_gen.jsonl`; `results/e1_gen.log` | ✅ |
| H2 | MNIST 1k pilots (Table 10) | OBS | `results/e2/*_pilot.json` (`final`, `best_test`, `mem_noise`) | ✅ |
| H3 | Noise harm "predicted by windup" | INT | `docs/01` §3(b) (pre-run) predicts windup in general; no MNIST-specific prediction was registered | ⚠️ Post hoc; the blog says so |
| H4 | Large-init MNIST (Table 11), and the mild lag 0.871 → 0.897 | OBS | `results/e6/*.json` | ✅ |
| H5 | Omnigrok reports grokking with large initialization on MNIST | REF | [3] | ✅ (verified) |
| H6 | λ_min(C₀) table (Table 12) | OBS | `results/a2/lambda_init.json` | ✅ |
| H7 | "α ≈ 0.6·λ_min(C₀)" rule | HYP | Fits 2 of 3 informative cases; fails the factored untied MLP | ⚠️ HYP, flagged as such |
| H8 | Factored untied MLP: α = 0.1 → 99% at 700; α = 0.25 → final 0.012; SGD → no 99% in 3k | OBS | `results/e3/*.json` | ✅ |
| H9 | Exact untied MLP: EDL α = 0.1 → 99% at 700; α = 0 → 1,100 | OBS | `results/e5/untied_sgd_{edl,std}_*_exact.json` | ✅ Not reported in the repository docs |
| H10 | The exact untied α = 0.25 run was killed; its outcome is unknown | UNF | No result file; 🟡 session (job killed) | ✅ (absence) |
| H11 | Adaptive α (κ = 0.5) results, and α falling from 0.20–0.22 to 0.01–0.02 | OBS | `results/e1/*_adapt.json` (`alpha`, `first`) | ✅ |
| H12 | κ = 0.75 and κ = 0.5 at 15% were planned but never run | UNF | No files; 🟡 session command | ✅ (absence) / 🟡 (plan) |
| H13 | Plain SGD fails to fit the transformer at 13 settings | OBS | `results/base_tf_frac0.3.jsonl` (9), `results/base_tf_frac0.3_b.jsonl` (4); `train99` never reached | ✅ |
| H14 | AdamW transformer: 99% at 20,600 (30k budget) | OBS | `results/base_tf_frac0.3_b.jsonl` | ✅ |
| H15 | Frozen-preconditioner Adam: freeze at 1,000 → 99% at 23,000; freeze at 100 or 300 fails | OBS | `results/base_tf_fadam.jsonl` | ✅ |
| H16 | No EDL run on any transformer exists; the d = 64 baselines were killed | UNF | No `results/e5/tf*` files; `results/base_tf64.jsonl` is empty | ✅ (absence) |
| H17 | The transformer's λ_min(C₀) is numerically zero (−1.5e-6, −7.0e-6) | OBS | `results/a2/lambda_init.json` (unrounded values) | ✅ |
| H18 | The `cap` (anti-windup) option exists but was never run | OBS / UNF | `src/loo_toy.py` (`cap`, `_apply_cap`); no result filenames or args contain a cap value | ⚠️ Inferred from the inventory; no run records `cap` ≠ None |

## I. Conclusions and novelty

| ID | Claim | Type | Evidence | Status |
|---|---|---|---|---|
| I1 | "Established" bullets in §9 of the blog | OBS | G1, E5, E6, E7 | ✅ (scoped exactly as stated) |
| I2 | No benefit in wall-clock time or compute is claimed | META | F5, F6 | ✅ |
| I3 | Searches during the project found no method that evaluates a per-example gradient at θ minus that example's own accumulated update | META | `docs/00` §5; `docs/03` §6 | 🟡 The queries and results are not saved in the repository |
| I4 | The method is **novel** | — | — | ❌ UNSUBSTANTIATED (deliberately not claimed) |
| I5 | The method is **superior** in general | — | — | ❌ UNSUBSTANTIATED (deliberately not claimed) |
| I6 | Comparisons with related work: TDA uses such quantities post hoc; MAT uses held-out models; agreement filters drop gradients; SAGA stores per-example gradients; SAM evaluates at adversarial points | REF | [7–13, 17, 18], verified in section J | ✅ at the level of each paper's abstract or summary |

## J. External references (verified 2026-10-22 via web search)

| # | Reference | What was verified | Status |
|---|---|---|---|
| 1 | Power et al., arXiv:2201.02177 (2022) | Title, authors, date; grokking on algorithmic datasets | ✅ |
| 2 | Nanda et al., ICLR 2023 (arXiv:2301.05217) | Authors, venue; Fourier algorithm; three phases | ✅ |
| 3 | Liu, Michaud, Tegmark, Omnigrok, ICLR 2023 (arXiv:2210.01117) | Venue; grokking with large init on MNIST, which the authors call relatively weak | ✅ |
| 4 | Lee, Kang, Kim, Lee, Grokfast, arXiv:2405.20233 | Authors (Seoul National University), ID, method | ✅ |
| 5 | Prieto, Barsbey, Mediano, Birdal, ICLR 2025 (arXiv:2501.04697) | StableMax, ⊥Grad | ✅ |
| 6 | Pasand & Dohmatob, Egalitarian GD, arXiv:2510.04930 (ICLR 2026) | Authors, idea | ✅ |
| 7 | Bayat, Pezeshki, Dohmatob, Lopez-Paz, Vincent, ICLR 2025 (arXiv:2412.07684) | Authors; MAT uses held-out predictions to shift logits | ✅ |
| 8 | Parascandolo et al., ICLR 2021 (arXiv:2009.00329) | AND-mask | ✅ |
| 9 | Chaubard, Eddy, Kochenderfer, arXiv:2412.18052 | GAF filters conflicting micro-gradients | ✅ |
| 10 | Koh & Liang, ICML 2017 | Influence functions | ✅ |
| 11 | Pruthi et al., NeurIPS 2020 | TracIn traces influence via checkpoints | ✅ |
| 12 | Park et al., ICML 2023 | TRAK; the expansion of the acronym differs between sources and is not used in the blog | ✅ |
| 13 | Bae, Lin, Lorraine, Grosse, NeurIPS 2024 | Published title is "...via Approximate Unrolling" (arXiv v1 says "...Unrolled Differentiation") | ✅ The blog uses the published title |
| 14 | Jacot, Gabriel, Hongler, NeurIPS 2018 | NTK | ✅ |
| 15 | Szegedy et al., CVPR 2016 | Label smoothing in §7 | ✅ |
| 16 | Jordan, Muon blog (Dec. 2024) | Existence, date and method, via secondary sources only | ⚠️ The post itself was not opened |
| 17 | Defazio, Bach, Lacoste-Julien, NeurIPS 2014 | SAGA | ✅ |
| 18 | Foret et al., ICLR 2021 | SAM | ✅ |
| 19 | Allen 1974, Technometrics 16 (PRESS) | Via secondary sources; page numbers differ between sources; PRESS may originate in Allen 1971 | ⚠️ |
| 20 | Hinton, Forward-Forward, arXiv:2212.13345 | Backprop-free two-forward-pass method | ✅ |
| 21 | Li, Teh, Pascanu, NoProp, arXiv:2503.24322 | Per-block denoising; the later version's title says "without *Full* Back-propagation" | ✅ |

---

## K. Claims that cannot be substantiated, and discrepancies found

**Cannot be substantiated from the available materials**
1. **"A learning algorithm without backpropagation."** The repository's method uses backpropagated gradients (A1). Whether the author meant the sibling directory's earlier work is unknown; that work was not inspected.
2. **Why the work stopped.** The record shows *that* the jobs were halted, not *why*.
3. **Novelty.** Only "not found by our searches" can be claimed, and those searches are not saved (I3).
4. **Any wall-clock, FLOP or memory advantage.** None was measured; recorded timings suggest the opposite per step (F5).
5. **Any transformer result for EDL.** None exists (H16).
6. **Generality.** The other-operation and MNIST checks have one seed each.

**Session-only evidence** (true in the working session, not saved to disk): A3, A4, A5, A9, D8, D9, D10, D11, part of E14, F5 (concurrency), H10, H12. To make them verifiable, re-run the corresponding checks and save their outputs. That was **not** done here, per the no-computation constraint.

**Discrepancies between the repository's own docs and its artifacts** (the blog uses the artifact values)

| # | Docs say | Artifacts show |
|---|---|---|
| 1 | "1.5×", "3–4×", "≥ 6×" (`README.md`, `docs/02`, `docs/03`) | Per-seed ratios 1.25–1.75×, 2.5–4.5×, and 5.7× / > 13.6× / > 15×. "≥ 6×" is violated by seed 4 |
| 2 | "24 plain-SGD configs" at 15% (`docs/02` Amendment A) | 15 distinct configs (16 runs) |
| 3 | "best of 21 SGD configs" (`docs/01`/`docs/03`) | 24 distinct configs at 30% |
| 4 | "SGD never within 3k" for the untied MLP (`docs/03` §5) | True only for the *factored* implementation; the exact implementation's SGD reached 99% at 1,100 (H9) |
| 5 | `docs/03` cites "§8.2" | That section was never written |
| 6 | `src/loo_toy.py` docstring describes AdamW attribution only | The SGD path was added later (code-comment drift only) |
| 7 | An earlier draft of the blog's §4 said the α = 1 instability was "not anticipated" | `docs/01` §3(b), written before the runs, did predict it. **Fixed** in the delivered draft (see D6) |
| 8 | Results AdamW identity-control non-divergence (E2) and the exact untied-MLP results (H9) | Exist in `results/` but are not reported in the repository docs; the blog reports them |

## L. Figures

No image, plot or screenshot exists anywhere in the repository (inventory: no `*.png`, `*.jpg`, `*.svg`, `*.pdf` or `*.gif` outside `data/`). The blog therefore presents:
- every figure as a **data table** with the exact recorded values and their source file (Tables 1–12 and "Figure N data" captions);
- one **verbatim saved terminal output** (`results/conf/criteria.txt`) as Figure 4.

Rendered plots can be produced later from the cited files. That would be a new (if trivial) computation, and was not performed.
