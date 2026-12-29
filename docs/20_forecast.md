# Experiment 15 — Can training gradients predict when EDL will help?

2026-12-30 · [Plan 23 and follow-ups](../plan.md#plan-23--experiment-15-can-training-gradient-geometry-predict-an-edl-gain-2026-12-30) · [Reproduction](04_code_and_results_guide.md#23-plan-23-gradient-forecasts)

**Gradient geometry distinguished broad settings but did not reliably identify which individual runs would benefit.** A classifier using only training gradients correctly called 78 of 96 outcomes. A lookup using only the training fraction for arithmetic or the sample size and training window for MNIST got 88 right. Within identical settings the geometry score ranked the successful seed higher in only 10 of 46 comparisons. A fresh check also failed to support reversing that ranking.

We tested one-block EDL (B1) against its paired no-echo training schedule. We defined a benefit as reaching sustained target accuracy in at least 20% fewer total optimizer updates and retaining it on delayed validation. A retained B1 hit also qualified if the control missed the deadline while staying finite. This experiment measured prediction of update savings. It did not measure wall time, computation, or whether B1 beats every tuned conventional schedule.

## Forecasts versus observed benefits

![Predicted scores and observed outcomes in twelve settings](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_sub-x2y2_s8501-8.png)

The dots show scores saved before measuring the evaluation outcomes. Each row uses the same eight seeds. A positive score predicts a benefit. Only four rows contained both positive and negative outcomes.

| Predictor | Balanced accuracy, all 96 | AUROC, all 96 | Balanced accuracy, 64 arithmetic pairs | AUROC, arithmetic |
|---|---:|---:|---:|---:|
| Training gradient geometry | 81.4% | 0.900 | 64.4% | 0.772 |
| Domain alone | 79.9% | 0.799 | 50.0% | 0.500 |
| Basic training information | 79.2% | 0.903 | 62.2% | 0.786 |
| Basic plus geometry | 80.2% | 0.902 | 64.8% | 0.781 |
| Calibration rate for the setting | **91.7%** | **0.935** | **84.6%** | **0.865** |

Balanced accuracy averages the fraction of benefits detected and the fraction of nonbenefits correctly rejected. AUROC measures how often a positive case receives a higher score than a negative one, with half credit for ties. These scores are rankings, not probabilities.

**The transfer criterion failed.** We required at least 70% balanced accuracy and 0.75 AUROC both overall and on arithmetic operations held out of calibration. The arithmetic balanced accuracy was 64.4%. We also required five percentage points of improvement over both domain and basic information overall. Geometry improved on them by only 1.5 and 2.2 points respectively. The setting lookup was added after calibration and before any evaluation forecasts. It was a descriptive comparator outside the original criterion.

The geometry model predicted a benefit for every subtraction case and no MNIST case. It correctly identified 39 of 46 benefits, missed seven, and gave 11 false positives. It missed six of eight benefits on sum of squares with 40% training data and incorrectly predicted six gains on subtraction at 50%. In contrast, the setting lookup produced just five false positives and three misses. It used no operation identity beyond distinguishing arithmetic and MNIST.

### What happened in training?

- B1 met the benefit criterion in 45/64 arithmetic comparisons and 1/32 MNIST comparisons. All 46 qualifying runs also passed their delayed test target. Requiring delayed test success therefore left the labels unchanged.
- Both paths hit in 95 pairs. B1 was earlier in 63, tied in 28 and later in four. One subtraction control missed the deadline at 20% training. There were no numerical failures. B1 retained the target on both delayed splits in 96/96 cases, versus 93/96 for the control.
- Three controls had already hit by the point of prediction. Excluding those ties left 80.7% balanced accuracy and 0.895 AUROC. Dropping one seed at a time without refitting gave 79.9–82.5% pooled balanced accuracy.
- The arithmetic training fraction was informative. All 16 cases at 20% qualified, compared with two of 16 at 50%. The 20% cutoff and measurement cadence matter. Seven wins lay exactly at the cutoff. A hit at 450 instead of 550 saves 18.2% and misses the criterion, while 400 instead of 550 saves 27.3% and passes.

[Evaluation scores](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_sub-x2y2_s8501-8.csv) · [Metrics and sensitivity checks](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_sub-x2y2_s8501-8.json)

## Can the score choose between seeds in the same setting?

We compared each benefit with each nonbenefit at the same operation, training size and window. The four informative settings were subtraction at 40% and 50%, sum of squares at 30%, and early MNIST 1k. Uniform outcomes in the other eight settings provided no such comparisons.

| Ranking | Correct order | Within-setting AUROC | One-sided permutation p |
|---|---:|---:|---:|
| Original geometry score, seeds 8501–8508 | 10/46 | 0.217 | 0.988 |
| Reversed score on fresh seeds 8601–8608 | 12/30 | 0.400 | 0.780 |

We required AUROC at least 0.65 and p at most 0.05. For each of the 40,320 permutations we applied the same reordering of seed scores to every setting, preserving dependence across repeated conditions. The one-sided test asks whether the specified ranking beats chance. The comparisons reuse seeds, so these counts are not independent trials.

The low original result suggested a reversed ranking. We recorded this separate hypothesis after the first evaluation, then saved 32 new forecasts using the same fitted model. Only subtraction at 40% and sum of squares at 30% had variation this time, with five benefits each. The other two settings had none. The reversal failed its prospective check. The primary direction scored 18/30 by complement on this follow-up. These data do not justify a rule for choosing individual seeds.

[Follow-up predictions](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_recheck_sub40-50_x2y230_M1kearly_s8601-8_predictions.jsonl) · [Outcomes](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_recheck_sub40-50_x2y230_M1kearly_s8601-8_outcomes.jsonl) · [Scores](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_recheck_sub40-50_x2y230_M1kearly_s8601-8.csv) · [Permutation result](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_recheck_sub40-50_x2y230_M1kearly_s8601-8.json)

## How we kept the prediction prospective

[Experiment 7](12_alignment.md) used a validation gradient to diagnose conflict. Here the predictor gets one snapshot of ordinary training gradients before enabling any echoes. It samples 512 training examples uniformly without replacement and computes their cross-entropy gradient inner products. The calculation includes biases, shared embeddings and repeated operands. CPU tests compare both model implementations with explicit per-example autograd.

Let G be the gradient Gram matrix, C its cosine matrix, d the diagonal of G and n the sample size. The six geometry features are invariant to a common rescaling of all gradients.

| Feature | Calculation |
|---|---|
| Aggregate coherence | log of the sum of G divided by its trace, with the ratio floored at 10⁻³⁰ before the logarithm |
| Mean alignment | Mean off-diagonal entry of C |
| Conflict frequency | Fraction of off-diagonal entries of C below zero |
| Conflict magnitude | Mean of max(0, −Cᵢⱼ) over all off-diagonal entries |
| Normalized effective rank | n divided by the sum of squared entries of C |
| Gradient norm participation | (sum of d)² divided by n times the sum of squared entries of d |

The basic predictor used domain, training count, start update, ordinary training accuracy, log training loss and log root mean squared per-example gradient norm. Each fitted predictor used calibration-only means and standard deviations, class-balanced least squares with labels ±1, ridge penalty 0.1 and an unpenalized intercept. Scores above zero predicted a benefit. The setting lookup used the calibration benefit fraction minus 0.5, pooling both calibration operations at each arithmetic fraction.

We calibrated on 48 pairs across seeds 8401–8404 with addition, multiplication and MNIST. Twenty qualified. We held subtraction and sum of squares out of fitting and used fresh seeds for all 96 evaluation pairs. All forecasts were written before the outcome stage. That stage read back every prediction, recreated the ordinary prefix and required exact feature agreement before paired B1 and control training. Calibration used validation outcomes and no test scores. Settings share data and model families across seeds. MNIST reused the same source dataset and test set. Holding out an operation does not establish transfer to an unrelated domain.

| Setting | EDL window | Target | Validation interval | Deadline | Retention delay |
|---|---:|---:|---:|---:|---:|
| Modulo 97 at 20%, 30%, 40%, 50% | 201–400 | 99% | 50 | 6,000 | 200 |
| MNIST 1k | 41–160 or 201–400 | 89% | 20 | 900 | 100 |
| MNIST 10k | 41–160 or 201–400 | 96% | 20 | 900 | 100 |

All times count optimizer updates from initialization. A hit is the third consecutive qualifying validation check. We forked identical weights and momentum and used the same minibatches, learning rates and label smoothing switches in both branches. The modular implementation follows [Experiment 11](16_operations.md), and MNIST follows [Experiment 5](10_image_b1.md). Full histories, transformers and alternative discounts remain outside this test.

[Calibration](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_add-mul_s8401-4.jsonl) · [Original predictions and coefficients](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_sub-x2y2_s8501-8_predictions.jsonl) · [Paired outcomes](../results/forecast/v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_sub-x2y2_s8501-8_outcomes.jsonl)

## Implication

Use the empirical setting rates as a benchmark before relying on gradient geometry for this decision. The next question is whether changes in gradient alignment during ordinary training predict **how many** updates B1 will save within a fixed setting. A continuous outcome would reduce sensitivity to the particular 20% cutoff. Any revised predictor needs fresh evaluation.
