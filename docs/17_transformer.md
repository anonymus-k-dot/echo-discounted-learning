# Experiment 12 — Does EDL help a transformer?

2026-12-29 · [Plan 20 and amendments](../plan.md#plan-20--experiment-12-does-edl-transfer-to-a-transformer-2026-12-29) · [Reproduction guide](04_code_and_results_guide.md#20-plan-20-transformer-transfer)

**The MLP advantage did not carry over in this test.** The original discount of 0.25 caused numerical failure on all four seeds. Reducing it to 0.0025 kept training finite. The smaller discount and its matched control each reached and retained 99% on the same three seeds. EDL was earlier once, later once and tied once. It cost more time on every pair.

## Results

Each cell gives the update of the third consecutive 99% validation check and the test accuracy 500 updates later. All eight hits also retained 99% validation accuracy at that later check. A miss means the run stayed finite through update 30,000. Failed runs stopped early. Neither received a test score.

| Seed | AdamW | Frozen control | EDL 0.25 | EDL 0.0025 | Updates saved by 0.0025 vs frozen |
|---|---:|---:|---:|---:|---:|
| 8001 | Miss | Miss | Failed | Miss | — |
| 8002 | 24,100 · 99.94% | 25,400 · 99.97% | Failed | 25,200 · 100% | +200 |
| 8003 | Miss | 26,600 · 99.09% | Failed | 27,200 · 99.54% | −600 |
| 8004 | 5,900 · 100% | 6,200 · 99.97% | Failed | 6,200 · 100% | 0 |

![Validation curves for each transformer seed](../results/transformer/v1_add97f30_tf128h4ff512_AdamW-Frozen-EDL_a25-0025_u1001-1200_lr001wd1_b90-98_v100_t30000_d500_s8001-8004.png)

Dots mark qualifying validation checks. Crosses mark the first failed weight check, with no accuracy implied. Curves stop after the delayed check or at the deadline. The two curves on seed 8004 overlap closely.

**Decision.** We required a retained hit strictly earlier than the frozen control on at least three of four seeds. The stronger criterion also required beating AdamW on those same seeds. A retained hit beats a finite miss. A tie or numerical failure earns no win. The primary arm earned zero wins. The secondary arm beat frozen on 8002 and AdamW on 8003, winning against both on **zero** seeds. On 8003 the frozen control already succeeded where AdamW missed, so that extra success cannot be credited to EDL. The median saving against frozen across common hits was zero updates.

The earlier milestones tell a similar story. At 95%, the secondary arm was 300 updates earlier, 600 later and tied on seeds 8002–8004, respectively. On 8001 no method reached sustained 90%. [Per-run scores](../results/transformer/v1_add97f30_tf128h4ff512_AdamW-Frozen-EDL_a25-0025_u1001-1200_lr001wd1_b90-98_v100_t30000_d500_s8001-8004.csv) include both 90% and 95% milestones.

## What changed

We kept the modular addition task to compare architectures on a familiar problem. Each seed determines a split of all ordered pairs modulo 97 and a shared initialization. The split has 2,822 training, 3,294 validation and 3,293 test examples. Swapped operands may fall on different splits. The one-layer transformer reads the answer at the third token in `[a, b, =]`. It has learned token and position embeddings, width 128, four attention heads, a 512-unit ReLU layer, residual connections and no LayerNorm.

- **AdamW** uses PyTorch's standard optimizer throughout. All arms use full batches, learning rate 0.001, decoupled weight decay 1, momentum 0.9, second-moment coefficient 0.98 and epsilon 1e−8.
- **Frozen control** follows the [earlier transformer baseline](03_echo_discounted_learning.md#86-transformers). It accumulates raw heavy-ball momentum, multiplying by 0.1 for the update. Only the second moment gets bias correction. After update 1,000 the diagonal scaling stays fixed. AdamW differs during warmup too, so frozen is the direct control for EDL.
- **EDL** clones the frozen control's weights and both moments at update 1,000. All per-example histories start at zero. During updates 1,001–1,200 each example sees its own discounted weights. History covers all layers and accumulates the gradient scaled by the fixed preconditioner and learning rate, divided by batch size, with decoupled decay. After 1,200 we discard histories and continue with the frozen optimizer. Relative weight distance from frozen at 1,200 was 0.398–0.498% at the smaller discount.

We evaluated ordinary weights every 100 updates. Test data was scored only at hit + 500. The older seed-0 baseline used a different threshold procedure on the combined unseen split. This comparison uses only the four new paired runs.

## Stability and verification

The primary discount came from the modular MLP. After a development failure, Plan 20a added a separate descending screen on seed 0 before evaluating seeds 8001–8004. The first discount with finite training loss and at least 99% training accuracy at both 1,200 and 1,700 qualified. Validation and test scores played no part in selection.

| Discount | Development result |
|---:|---|
| 0.25 | Nonfinite loss by 1,010 in both eager and graph execution |
| 0.025 | Nonfinite loss by 1,020 |
| 0.0025 | 2,822/2,822 correct at both checks, screen stopped |

The main run checked weights every ten updates during the window. All four primary runs failed by 1,010. We reproduced each saved warmup curve exactly and loaded the states into the original [full-token trainer](../src/echo_layers.py). Checking after every update showed nonfinite ordinary training loss at **1,005 on 8001 and 1,006 on the other three seeds**. Weights, momentum and echo histories still passed finiteness checks at those points. These are diagnostic observations from the original trainer, separate from the main run's failure checkpoints.

The fast implementation computes attention and feed-forward output only for the answer position, which suffices for one layer. CPU tests compare logits and gradients with the full model, updates with the original trainer, and histories' effects with explicit per-example autograd including repeated operands. On GPU the smaller discount stayed finite across ten original updates. The relative weight difference between original and optimized execution after ten steps ranged from 1.47×10⁻⁵ to 3.32×10⁻⁵. For the optimized implementation, ten eager and graph updates gave identical weights on every seed for both AdamW and the smaller discount. This checks short trajectories only. The original failure recurred without either optimization.

[Development screen](../results/transformer/v1_add97f30_tf128h4ff512_freeze1000_u1001-1200_lr001wd1_b90-98_a25e-2to-9_s0.json) · [Paired curves and environment](../results/transformer/v1_add97f30_tf128h4ff512_AdamW-Frozen-EDL_a25-0025_u1001-1200_lr001wd1_b90-98_v100_t30000_d500_s8001-8004.jsonl) · [Original trainer replay](../results/transformer/v1_add97f30_tf128h4ff512_AdamW-Frozen-EDL_a25-0025_u1001-1200_lr001wd1_b90-98_v100_t30000_d500_s8001-8004_verify10.json)

## Observed cost

| Seed | Frozen seconds | EDL 0.0025 seconds | Extra seconds |
|---|---:|---:|---:|
| 8001, both missed | 89.43 | 100.75 | 11.32 |
| 8002 | 77.58 | 88.06 | 10.48 |
| 8003 | 81.29 | 94.28 | 12.99 |
| 8004 | 20.17 | 31.27 | 11.10 |

The shared warmup time is charged to each frozen path. Times include graph capture, synchronized checks and any delayed evaluation. They exclude model construction and state cloning. Each path was timed once on an RTX 5060 Laptop GPU with PyTorch 2.14.0+cu130, deterministic float32 execution and reversed arm order on even seeds. These are descriptive end-to-stop observations. The study did not estimate total FLOPs or repeat the timing trials.

The histories alone occupied 2,375,356,416 bytes (2.21 GiB) during the window. Peak additional PyTorch allocations above each arm's setup were about 3.21 GB for EDL and 0.11 GB for frozen. These exclude the already allocated warmup state and do not measure total device memory.

## What this establishes

A 100-fold reduction in the discount restored numerical stability without a consistent gain in generalization speed. The experiment changed both architecture and optimizer relative to the successful MLP study. It cannot isolate which change matters or settle whether EDL helps deeper transformers or language models. A useful follow-up would measure each layer's scaled echo relative to its weights and activations during the first few updates, then test whether the frozen scaling amplifies a specific layer before the loss explodes.
