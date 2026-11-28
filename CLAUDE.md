# Working rules for this repository

The project must stay fully documented in tracked files, so it can be handed over from the repository alone.

1. **Every new plan goes into `plan.md` before work starts.** Record the date, goal, what will be run, and the success or failure criterion. When the work ends, record the outcome and link the evidence files. Also update "Current status" and "Open work".
2. **New scripts, modules or result files** are added to `docs/04_code_and_results_guide.md` (purpose, how to run, output naming, which doc uses them).
3. **New results** go into the relevant doc. Generality-type results go into `docs/03` §8; corrections go into `docs/03` §9.
4. **Do not edit pre-registered or dated logs** (`docs/01` §1–§7, `docs/02` above "Post-hoc notes"). Append dated notes instead.
5. **Numbers in docs must come from files in `results/`.** If a number exists only in terminal output, either save it to a file or list it in `docs/04` §6.
6. **Result filenames must include every hyperparameter that varies** (older `results/e1/` names omit lr, and runs overwrote each other).
7. Run scripts from the repository root; a CUDA GPU is required. `blog/` is local only (`.git/info/exclude`).
