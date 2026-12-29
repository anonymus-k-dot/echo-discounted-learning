"""Experiment 11. Paired replication on three operations with the two EDL variants."""
import argparse
import copy
import json
import math
from datetime import datetime, timezone

import torch
from torch.nn import functional as F

from factor_grok import Factored, MaskedEcho, analytic_step, target
from window_grok import ModMLP, NAMES, ROOT, modular

FOLDER = ROOT / "results" / "operations"
PREFIX = "v1_mul-sub-x2y2_p97_f20-30_m9_full-a25_B1u201-400_LS400_SGD_LS0_lr1wd02_lr2wd01ls30_v50_t6000_d200_s1-4"
OPS = ("mul", "sub", "x2y2")
FRACTIONS = (.2, .3)
SEEDS = (1, 2, 3, 4)
ARMS = ("full", "SGD", "LS0", "LS400", "B1")
EVERY, DEADLINE, DELAY = 50, 6000, 200
GRID = tuple((op, frac, seed) for seed in SEEDS for frac in FRACTIONS for op in OPS)


def passed(count, size):
    return 100*count >= 99*size


def remaining(streak, count, size):
    return streak+1 if passed(count, size) else 0


class Block:
    """Replay ten identical full-batch steps five times with fixed tensor addresses."""
    def __init__(self, step):
        self.step = step
        self.graph = None

    def advance(self):
        if self.graph is None:
            # Warm up using real updates. Capture itself records without executing.
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(10):
                    self.step()
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                for _ in range(10):
                    self.step()
            repeats = 4
        else:
            repeats = 5
        for _ in range(repeats):
            self.graph.replay()


@torch.no_grad()
def train(initial, x, y, unseen, labels, arm):
    model = copy.deepcopy(initial)
    velocity = {k: torch.zeros_like(p) for k, p in zip(NAMES, model.parameters(), strict=True)}
    plain, smooth = target(y, 97, False), target(y, 97, True)
    nv = (len(labels)+1)//2
    curve = []
    hit = failure = None
    streak = 0
    block = echo = None
    for t in range(0, DEADLINE+DELAY+1, EVERY):
        if t:
            if arm == "B1" and 200 < t <= 400:
                if echo is None:
                    echo = Factored(model, x, y, velocity, "B1")
                # B1 has a step-dependent recurrence, so it is never captured.
                for _ in range(EVERY):
                    echo.step()
            else:
                if t == EVERY or (t == 450 and arm in ("B1", "LS400")):
                    if arm == "full":
                        echo = MaskedEcho(model, x, y, velocity, "EHO")
                        block = Block(echo.step)
                    else:
                        echo = None
                        early = arm in ("LS400", "B1") and t <= 400
                        lr = 1. if early else 2.
                        lab = plain if early or arm == "SGD" else smooth
                        block = Block(lambda: analytic_step(model, x, lab, velocity, lr))
                block.advance()
        logits = model(unseen)
        loss = F.cross_entropy(logits[:nv].double(), labels[:nv]).item()
        if not math.isfinite(loss) or not torch.isfinite(logits).all().item():
            failure = t
            break
        correct = logits.argmax(1) == labels
        validation = correct[:nv].sum().item()
        curve.append(dict(step=t, validation=validation, test=correct[nv:].sum().item(),
                          train=(model(x).argmax(1) == y).sum().item(), loss=loss))
        if t:
            streak = remaining(streak, validation, nv)
            if streak == 3 and hit is None:
                hit = t
            if t == (hit+DELAY if hit is not None else DEADLINE):
                break
    return dict(curve=curve, hit=hit, failure=failure)


def setup(op, frac, seed):
    torch.manual_seed(seed)
    x, y, unseen, labels = modular(97, op, frac, seed)
    initial = ModMLP(97).cuda()
    return initial, x, y, unseen, labels


def run(op, frac, seed):
    inputs = setup(op, frac, seed)
    nv = (len(inputs[-1])+1)//2
    arms = {arm: train(*inputs, arm) for arm in ARMS}
    return dict(op=op, fraction=frac, seed=seed, ntrain=len(inputs[1]), nval=nv,
                ntest=len(inputs[-1])-nv, arms=arms)


@torch.no_grad()
def verify_graph():
    # Both captured kernels must match eager training on the same CUDA tensors.
    torch.manual_seed(0)
    x, y, _, _ = modular(97, "mul", .2, 0)
    initial = ModMLP(97, 8, 16).cuda()
    errors = {}
    for arm in ("full", "plain"):
        def build():
            model = copy.deepcopy(initial)
            buf = {k: torch.zeros_like(p) for k, p in zip(NAMES, model.parameters(), strict=True)}
            state = list(model.parameters()) + list(buf.values())
            if arm == "full":
                echo = MaskedEcho(model, x, y, buf, "EHO")
                return echo.step, state+list(echo.u.values())
            lab = target(y, 97, True)
            return lambda: analytic_step(model, x, lab, buf, 2.), state
        action, actual = build()
        eager, expected = build()
        block = Block(action)
        for _ in range(2):
            block.advance()
            for _ in range(EVERY):
                eager()
        errors[arm] = max((a-b).abs().max().item() for a, b in zip(actual, expected, strict=True))
        assert errors[arm] == 0, errors
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("choose an alphanumeric replay tag")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / (PREFIX+args.tag+".jsonl")
    meta = dict(started=datetime.now(timezone.utc).isoformat(), gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), precision=torch.get_float32_matmul_precision(),
                deterministic=True, arms=ARMS, grid=GRID, every=EVERY, deadline=DEADLINE,
                delay=DELAY, graph_errors=verify_graph())
    print(meta, flush=True)
    with path.open("x") as f:
        print(json.dumps(meta), file=f, flush=True)
        for op, frac, seed in GRID:
            row = run(op, frac, seed)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f, flush=True)
            print(op, frac, seed, [a["hit"] for a in row["arms"].values()],
                  datetime.now().isoformat(timespec="seconds"), flush=True)


if __name__ == "__main__":
    main()
