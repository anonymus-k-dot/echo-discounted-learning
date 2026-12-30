# EDL literature search record

30 December 2026 · [Assessment, linked sources and equations](21_novelty.md) · Code reviewed at `8fdda34`

This was a targeted scoping review for the modular arithmetic paper. The search used English-language web search and arXiv literature search across titles, abstracts and full text, with no lower year limit. The queries below are a reproducible subset of the actual searches, including unsuccessful ones. The final section uses arXiv literature search. All earlier sections use general web search. Ranking and coverage can change. Rerun before submission and follow new citing papers.

**Screening.** Start with the implemented full-batch SGD recurrence, then examine alternative signs, notation and names. Include work that shares a design decision, proposes a plausible alternative explanation or competes directly on delayed generalization. Distinguish sample, group and shared state. Check whether the gradient is ordinary or shifted, how the history is aggregated, whether the perturbation is normalized or reset, and which quantity the update changes. A general optimizer family that can be configured to reproduce EDL limits conceptual novelty even without a prior publication of that configuration.

**Evidence quality.** For the closest comparisons the review used primary method text, including Baek et al. §§2.2–2.3, Park et al. Appendix G.1, the OptSAM equations in Xie et al., Becker et al. eq. 5, Liu et al. Fig. 3, Minka eqs. 11–12 and Harwani §5.1. Several broader comparator descriptions use author abstracts, including NeuralGrok, GrokAlign, Egalitarian GD, GeomDR, radial suppression, Source and ATTA. They establish relevant context only. An indexed abstract for GCAM is flagged separately because the primary OpenReview page and PDF returned a verification screen. Reviews, ratings and search snippets do not establish equivalence. The descent–ascent and negative-ridge calculations in the assessment are deductions from EDL's equations.

**Limits.** No exhaustive forward citation graph, patent search, subscription-index export, independent double screening or repository-wide search of unpublished implementations was conducted. No claim of systematic coverage or first public disclosure follows. Later preprints are competition for submission, even when they cannot establish earlier disclosure relative to a dated internal note. No new benchmark was run. External performance figures refer only to the protocols in the linked papers.

## Identity and removal

- `"Echo-Discounted Learning" gradients machine learning grokking self influence "echo"`
- `"leave-one-out" "gradients" training "self-influence" reduce memorization neural networks gradient descent excluding own example training`
- `"self-influence" removing gradient training sample own contribution neural network during training leave one out debiased gradient`
- `"power EP" fractional cavity Minka power expectation propagation deleting fraction factor`
- `catboost ordered boosting gradient leave one out training neural networks ordered gradient descent gradient bias arxiv`
- `self influence memorization aware training MAT Bayat training out of distribution models reduce memorization`
- `memory perturbation equation influence leave one out Khan examples model removal data integrated gradients attribution source sgdinfluence arxiv`
- `source scalable data attribution after SGD training gradients source influence unrolled gradient training generative influence imprints`

## Perturbations, persistence and competing optimizers

- `"per-example" historical gradients perturbation sharpness aware minimization individual history gradient accumulator instance`
- `"sharpness-aware" "simultaneous gradient descent ascent" regularized perturbation SAM gradient ascent single loop penalized formulation`
- `"OptSAM" "perturbed" gradients previous step SAM averaging momentum sharpness gradient extrapolation perturbed point past history`
- `"DP-SAT-Momentum" "perturbed" gradients "ascent" momentum similar sharpness perturbation histories batch vs per example`
- `"per-example" "OptSAM" gradients sharpness awareness per-example SAM momentum MSAM averaging`
- `"previous perturbed gradients" momentum normalized direction SAM moving average ascent perturbation sharpness per example individual SAM`
- `"Why is SAM Robust to Label Noise" per-example gradient analysis 1-sam functional Jacobian per-sample sharpness 1 SAM arxiv`
- `LookSAM orthogonal component Liu Towards Efficient and Scalable Sharpness arxiv gradient decomposition`
- `"per-example gradient regularization" PEGR SAM theory gradient norms training shortcut per example`
- `per sample momentum differential privacy "clipping bias" history gradients DPSGD sample momentum arxiv`

## Kernel and compression

- `negative ridge regularization Kobak kernel negative regularization ridgeless arxiv`
- `site:arxiv.org "negative regularization" kernels negative kernel ridge regression regularization kernel diagonal early stopping generalization overparameterized regression`
- `"rank-one" "momentum" outer product average activations gradients approximate gradient mean gradient low rank memory efficient optimizer first moment backpropagation`
- `"outer product" "mean" activations backpropagated gradients rank one approximation gradient compression mean activation gradient rank one temporal mean gradient optimizer first moment`

## Direct task competition

- `"Grokking" sharpness-aware minimization SAM accelerating grokking modular arithmetic Grokking SAM generalization`
- `GrokAlign grokking acceleration orthogonal gradient perpendicular gradients grokking slingshot stablemax arxiv`
- `"grokking" memorization per sample gradients influence self gradient example accelerates modular generalization`
- `"Understanding and Improving Grokking through Cross-Sample Gradient Interactions" paper Openreview gradient interactions`
- `site:arxiv.org "Gradient Conflict-Aware Minimization" "grokking" OR "Cross-Sample Gradient Interactions"`

## arXiv full-text discovery

- `"per-example" "SAM" perturbation individual gradient sharpness aware minimization`
- `"sharpness-aware minimization" "gradient descent-ascent" sharpness saddle point`
- `"per-instance perturbations" weight perturbation SAM instance adversarial example weights m-sharpness sample sharpness-aware`
- `"per-sample momentum" training history sharpness-aware minimization gradients sample-wise momentum memory previous iteration`
- `"sample-wise" "weight perturbations" per sample perturbation individual per-example sharpness aware minimization every training example local gradients`
- `"grokking" "per-example" gradient alignment acceleration samples gradient norms conflict regularization sharpness grokking`
- `"memorization-aware training" removing memorization approximating leave-one-out training gradients online influence logit memorization bias`
