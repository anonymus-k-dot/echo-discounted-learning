"""Plan 18a. Correct post-projection time correlations in the output layer."""
import argparse
import json
from datetime import datetime, timezone

import torch

from direction_controls import project, rescale
from structure_controls import (GRID, LAGS, OFFSET, Q, ROOT, SEEDS, AdditionTail,
                                Structure, run)

ARMS = ("control", Q, "LT")
ITERATIONS = 10
PREFIX = "v1_add97f20_a25_m9_u201-400_t4000_valhalf_C-Q-LTfixO_i10_s7001-7016"


def correct(v, g, history, target, iterations=ITERATIONS):
    """Projected least squares on the unit sphere in the gradient's nullspace."""
    radius = v.norm()
    unit = v/radius
    for _ in range(iterations):
        error = history @ unit - target
        unit = unit - (1.5 / len(history)) * (error @ history)
        unit = rescale(project(g, unit)[1], 1.)
    return unit*radius


class Repaired(Structure):
    def adjust(self, i, grad, v):
        if i != 2:
            return v
        # The first correction is zero. Row zero belongs to update 202.
        t = len(self.vectors)-1
        if t < 0:
            return v
        if t == 0:
            self.history = v.new_empty(len(self.reference)-1, len(v))
        else:
            v = correct(v, grad, self.history[:t], self.grams["O"][t, :t])
        self.history[t].copy_(v/v.norm())
        return v


def trial(seed):
    experiment = Repaired(seed)
    tail = AdditionTail()
    row = run("add", seed, None, ARMS, experiment, tail=tail)
    row.update(structure=experiment.stats, tail_checks=tail.checked)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--geometry", action="store_true", help="seed 0, no learning results")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("use an alphanumeric tag")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ROOT.mkdir(exist_ok=True)
    if args.geometry:
        GRID["add"] = (*GRID["add"][:4], 400, .99)
        print(trial(0)["structure"]["LT"])
        return
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                started=datetime.now(timezone.utc).isoformat(), grid=GRID["add"], seeds=SEEDS,
                arms=ARMS, offset=OFFSET, lags=LAGS, deterministic=True, iterations=ITERATIONS,
                precision=torch.get_float32_matmul_precision())
    print(meta, flush=True)
    with (ROOT / (PREFIX+args.tag+".jsonl")).open("x") as f:
        print(json.dumps(meta), file=f, flush=True)
        for seed in SEEDS:
            row = trial(seed)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f, flush=True)
            print(seed, row["structure"]["LT"]["O"][1], flush=True)


if __name__ == "__main__":
    main()
