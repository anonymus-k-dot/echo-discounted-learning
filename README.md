# Echo-discounted learning (EDL)

**Author manuscripts, 2 January 2027** · [arXiv version](output/submission/arxiv/main.pdf) · [SN Computer Science version](output/submission/journal/main.pdf) · [Source archives and submission guide](output/submission/README.md). Prepared for submission. No publication or acceptance is implied.

**Research draft, 1 January 2027** · [PDF](output/pdf/edl.pdf) · [Editable manuscript](paper/edl.md) · [Final comparison](docs/24_comparison.md) · [Reproduction](docs/04_code_and_results_guide.md#26-plan-27-final-comparison-and-manuscript)

On addition modulo 97 with both operand orders in the same partition, full EDL reached sustained 99% validation accuracy on 5/8 seeds. Three retained 99% on validation and test. None of eleven other methods qualified. Both planned criteria failed. Full EDL led by validation accuracy at 1,000 updates but cost substantially more time and memory. The earlier one-block timing advantage below applies to random ordered-pair splits.

A credit-assignment rule in which each training example's gradient is evaluated at the parameters minus a fraction α of that example's *own* accumulated past influence:

  g̃_i = ∇ℓ_i(θ − α·u_i),   with u_i a decayed history of example i's gradient contributions. Under momentum, the implementation credits future momentum immediately.

**Why.** Memorizing an example can weaken its training signal before the network learns a shared rule. EDL tests whether discounting the example's own gradient history helps. For scalar fixed features, squared loss and gradient flow without momentum or decay, discounted residuals evolve under K − α·diag(K). The [literature review and derivations](docs/21_novelty.md) explain the stability assumptions, the connection to sharpness-aware training and the limits of the novelty claim.

**What was found.**
- **Grokking.** On modular addition, pre-registered and run on fresh seeds, EDL reaches high test accuracy in fewer optimizer steps than the strongest tuned baseline (SGD + label smoothing). Per-seed step ratios:
  - 1.25–1.75× to 99% test at 30% train;
  - 2.5–4.5× to 99% test at 20%;
  - to 90% test at 15%: 5.7× on one seed; on the other three, label smoothing never got there in 5× the steps.

  Those pre-registered speed-ups count optimizer steps. In a later [repeated timing study](docs/09_repeat.md) on 20% modular addition, one-block EDL saved a median 34.7% in time and 42.7% in modeled arithmetic across eight new seeds against the fastest eligible analytic SGD schedule per seed.
  - [Four-seed replication on other operations](docs/16_operations.md) found earlier sustained 99% accuracy for full EDL than both plain and smoothed SGD in 24/24 comparisons across multiplication, subtraction and sum of squares. One-block EDL passed five of six settings. The comparison measured updates. The same architecture, modulus and random ordered-pair split limit the scope of the result.
- **Mechanism.** Permuting the histories across examples disrupted the modular gain. The [literature review](docs/21_novelty.md) identifies controls needed to separate the value of accumulated history from the direction of the current example's gradient.
  - [Validation gradient probes](docs/12_alignment.md) found that ordinary training gradients strongly opposed generalization during the modular addition window. EDL reduced that conflict on eight fresh seeds. On MNIST, gradients already aligned with validation on average and EDL slightly weakened their direction despite small immediate loss gains.
  - [Component ablations](docs/13_components.md) found that keeping just the perpendicular correction reached and retained 99% on all 16 modular seeds. Parallel-only training collapsed. Neither isolated component reliably recovered B1's smaller learning gain on early 10k MNIST. The ablations measure learning, with extra work to obtain both gradients.
  - [Direction controls](docs/14_directions.md) found that perpendicular-only EDL beat conventional training, random perpendicular corrections of the same length and gradients scaled to the same total length on all 16 fresh addition seeds. It saved a median 52.36% of updates against random corrections and 51.06% against scaled gradients on common hits. None of four MNIST settings showed a consistent advantage.
  - [Layer direction and temporal structure](docs/15_structure.md) found that random remapping failed to reproduce the modular gain even after matching each layer's correction length and temporal correlations in a follow-up. Scrambling the hidden layer caused the largest delay and disrupted training. It also changed the largest share of the correction.
  - [Prospective gradient forecasts](docs/20_forecast.md) identified a 20% update advantage with 81.4% balanced accuracy across 96 comparisons. A lookup based on training fraction or MNIST size and window reached 91.7%. Gradient geometry did not reliably distinguish seeds within the same setting.
- **Where it does not help.**
  - It needs an optimizer that is linear in the gradient (it diverges with Adam).
  - On [MNIST](docs/10_image_b1.md), one-block EDL retained final accuracy on 1,000 and 10,000 training images. Neither tested window consistently saved both time and arithmetic against the fastest conventional control. [Restoring full echo histories](docs/11_echo_compare.md) left the qualifying epoch unchanged in all 64 paired comparisons.
  - It is harmful with label noise.
  - On a [one-layer transformer](docs/17_transformer.md), α = 0.25 caused numerical failure on all four modular addition seeds. At α = 0.0025, EDL and the matched frozen control retained 99% on the same three seeds. EDL saved a median of zero updates on those pairs and took longer on all four runs.
  - [Transformer layer tests](docs/18_instability.md) identified the feed-forward output as the strongest early trigger at α = 0.25. Its echo alone caused numerical failure within ten updates on 7/8 seeds. Removing it still left all eight runs unstable. Five of seven sites failed independently within 200 updates on four further seeds.
  - [Adaptive echo limits](docs/19_limits.md) reduced the feed-forward output's median share of squared correction from 80.49% to 10.87% compared with a magnitude-matched global discount. Both stayed stable on all four fresh transformer seeds. Only one seed reached sustained 99% with any method, and the matched global discount got there 100 updates earlier than local limits.
  - Full details are in `docs/03`.

## Status and handover

- **Status.** The initial generality campaign stopped in October 2026. December follow-ups measured [compute costs](docs/05_compute.md), [when to switch EDL off](docs/06_windows.md) and [which layers benefit](docs/07_layers.md). [One-block echoes](docs/08_factors.md) passed the combined speed, learning and modeled arithmetic test on 8/8 modular addition seeds and 6/8 replays with matched analytic SGD.
- **Plans and open work.** Every plan, its outcome, the open work (with commands) and the decision log are in **`plan.md`**. New plans go there before work starts.
- **`blog/`.** A draft blog post and a claim-by-claim evidence checklist exist only in the local working copy, because `blog/` is excluded in `.git/info/exclude`. Their substantive content is in `docs/03` §8–§9 and `docs/04`.

## Documents

| File | Content |
|---|---|
| `plan.md` | Every plan with its outcome, current status, prioritized open work, decision log. |
| `docs/00_prior_art_and_limitations.md` | Map of existing learning principles. Derivations showing that many first-principles candidates collapse onto known methods. The targeted limitation ("self-echo"). |
| `docs/01_loo_point_learning.md` | First formulation (leave-one-out point), pre-registered predictions, and the full log of what failed and why. The theory was revised to K − αD. |
| `docs/02_confirmatory_preregistration.md` | Frozen design, Amendment A (adds the label-smoothing baseline before any confirmatory run), the confirmatory results, and post-hoc notes. |
| `docs/03_echo_discounted_learning.md` | Consolidated results, mechanism evidence, failures, novelty assessment, generality results (§8), corrections (§9). |
| `docs/04_code_and_results_guide.md` | Every module, script and result file; naming conventions; how to reproduce each number; facts recorded only in the working session; pitfalls. |
| [docs/05_compute.md](docs/05_compute.md) | Arithmetic model, image benchmarks and the time needed to break even. |
| [docs/06_windows.md](docs/06_windows.md) | Timed full-echo windows on modular addition, including matched no-echo controls. |
| [docs/07_layers.md](docs/07_layers.md) | Layer ablations during updates 201–400 with conventional timing controls. |
| [docs/08_factors.md](docs/08_factors.md) | Bounded factored echoes, conventional comparisons and a matched analytic SGD check. |
| [docs/09_repeat.md](docs/09_repeat.md) | One-block EDL versus four conventional schedules across five rounds on eight fresh seeds. |
| [docs/10_image_b1.md](docs/10_image_b1.md) | One-block image classification on 1,000 and 10,000 MNIST images with repeated timing and delayed test checks. |
| [docs/11_echo_compare.md](docs/11_echo_compare.md) | Full versus one-block MNIST training, including gradient comparisons at identical weights. |
| [docs/12_alignment.md](docs/12_alignment.md) | Echo corrections and independent validation gradients on modular addition and MNIST, with one-step and delayed outcomes. |
| [docs/13_components.md](docs/13_components.md) | Four matched training rules, perpendicular and parallel ablations, and an independent modular replication. |
| [docs/14_directions.md](docs/14_directions.md) | Five training rules with per-update magnitude controls on modular addition and MNIST. |
| [docs/15_structure.md](docs/15_structure.md) | Layer and temporal controls, selective direction changes and a corrected temporal match. |
| [docs/16_operations.md](docs/16_operations.md) | Full and one-block EDL on three other modular operations with four seeds and two training fractions. |
| [docs/17_transformer.md](docs/17_transformer.md) | Transformer transfer, discount stability, paired AdamW and frozen controls, time and memory. |
| [docs/18_instability.md](docs/18_instability.md) | Transformer layer ablations, weight swaps and delayed numerical failures. |
| [docs/19_limits.md](docs/19_limits.md) | Adaptive layer limits versus a global discount matched on every update. |
| [docs/20_forecast.md](docs/20_forecast.md) | Training-only gradient forecasts of B1 gains, simpler baselines and a fresh ranking check. |
| [docs/21_novelty.md](docs/21_novelty.md) | Literature review, mathematical connections, publication claims and proposed controls. [Search record](docs/21_search_record.md). |
| [docs/22_redundancy.md](docs/22_redundancy.md) | Source identity, predictive information and echo centering. Includes a copy-splitting proof, counterexamples and prior art. Research proposal only. |
| [docs/23_gate_return.md](docs/23_gate_return.md) | Exploratory gate interventions outside the manuscript. |
| [docs/24_comparison.md](docs/24_comparison.md) | Final grouped comparison, development choices, decisions, failure cases and measurement limits. |

## Code

| File | Content |
|---|---|
| `src/data.py` | Modular arithmetic (generated) and MNIST (local raw files). |
| `src/models.py` | `ModMLP` (main model), `MLP`, `ModTransformer`. |
| `src/loo_toy.py` | Exact analytic per-example echo for the modular-arithmetic MLP (fast; used for E1 and the confirmatory runs). |
| `src/echo_layers.py` | Exact echo bookkeeping for any network built from `EchoLinear` / `EchoTable` (MLP, untied MLP, transformer); verified against `loo_toy` to 1e-9. |
| `src/loop_mlp.py` | Scalable factored (rank-1 per layer) echo for MLPs on dense inputs (MNIST). |
| `src/loo_generic.py` | `torch.func` version; abandoned as too slow. |
| `experiments/e1_loo_grok.py` | Main toy experiment (modes `std` / `loo` / `rand`, α, adaptive κ, probes). |
| `experiments/base_grok.py` | Baselines: AdamW, SGD, label smoothing, Grokfast, ⊥Grad, Muon-style, function-space EDL. |
| `experiments/base_grok_arch.py` | Same baselines on the transformer, plus frozen-preconditioner Adam. |
| `experiments/transformer_transfer.py` | Four paired transformer arms. See [the guide](docs/04_code_and_results_guide.md#20-plan-20-transformer-transfer) for screening, replay and scoring. |
| `experiments/analyze_conf.py` | Evaluates the pre-registered criteria. |
| `experiments/diag_grok_baseline.py`, `diag_grok_readout.py` | Testbed timing; readout-vs-features diagnostic. |
| `experiments/a1_ntk_spectrum.py`, `a2_lambda_init.py` | Kernel spectrum along training; λ_min at initialization by architecture. |
| `experiments/e2_loop_mnist.py`, `e6_mnist_grok.py` | MNIST: small data and label noise; large initialization. |
| `experiments/e3_loop_mlp_modular.py`, `e5_edl_echo.py` | Untied MLP (factored / exact) and transformer trainer. |
| `experiments/e4_edl_generic.py` | Abandoned `torch.func` driver. |

`docs/04` §3–§4 says which result files each script produced and which document uses them.

## Reproduce the confirmatory result (one seed, 30% train)

Run from the repository root.

```bash
python experiments/e1_loo_grok.py --opt sgd --lr 1.0 --wd 0.02 --mode loo --alpha 0.25 --frac 0.3 --seed 1 --steps 6000 --every 200
```

```bash
python experiments/base_grok.py --method adamw --opt sgd --lr 2.0 --wd 0.01 --ls 0.3 --frac 0.3 --seed 1 --steps 30000 --full
```

Naming quirks:
- `--mode loo` is EDL.
- `--method adamw --opt sgd` is plain SGD + momentum.

The full confirmatory set and its evaluation are in `docs/04` §5. Pass explicit flags: `e1_loo_grok.py`'s defaults are from the abandoned AdamW phase.

## Setup and data

```bash
pip install -r requirements.txt
```

The scripts assume a CUDA GPU. Modular-arithmetic data is generated in code. The MNIST experiments (`e2`, `e6`, `a2`, `compute_check`, `image_b1`, `compare_echoes`) read the four standard raw IDX files from `data/MNIST/raw/`:
- `train-images-idx3-ubyte`
- `train-labels-idx1-ubyte`
- `t10k-images-idx3-ubyte`
- `t10k-labels-idx1-ubyte`

They are not included in this repository; obtain them from the standard MNIST distribution (for example, `torchvision.datasets.MNIST(root="data", download=True)` creates this layout). Nothing else is downloaded.

All numbers in the docs come from the files in `results/`.

## License

MIT; see `LICENSE`.
