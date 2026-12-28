"""Plan 15. Matched B1 trajectories and same-state validation descent probes."""
import argparse
import copy
import json
from datetime import datetime, timezone

import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector as flat

import image_b1 as image
from factor_grok import AnalyticTrial, Factored, analytic_step, target

ROOT = image.ROOT / "results" / "alignment"
PREFIX = "v1_B1-paired_a25_m9_add97f20_u201-400_t4000_mnist1k-10k_u41-160_201-400_e50_valhalf_s4001-4008"
SEEDS = tuple(range(4001, 4009))
# Training size (0 for addition), plain steps, last B1 step, cadence, horizon, target.
GRID = {"add": (0, 200, 400, 50, 4000, .99)}
for size in image.SIZES:
    for window in ("early", "direct"):
        start, stop = image.GRID["B1"+window]
        GRID[f"{size//1000}k-{window}"] = (size, start*20, stop*20, 20, 1000, image.SIZES[size][1]/10000)

PROBE = ("cos", "plain_cos", "edl_cos", "rel_norm", "predicted", "realized",
         "plain_gain", "edl_gain", "grad_norm", "val_norm", "delta_norm")
CHECK = ("train_loss", "train_acc", "val_loss", "train_cos", "score_loss", "score_acc")


def gradient(model, x, y):
    with torch.enable_grad():
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, tuple(model.parameters()))
    return flat(grad), logits.detach()


def ce(logits, y):
    # Preserve differences between nearly identical alternatives in the reduction.
    return F.cross_entropy(logits.double(), y)


def cosine(a, b):
    return torch.dot(a, b) / (a.norm()*b.norm()).clamp_min(1e-30)


def statistics(g, d, h, lr, before, plain, edl):
    return torch.stack((cosine(d, h), cosine(g, h), cosine(g+d, h),
                        d.norm()/g.norm(), lr*torch.dot(d, h), plain-edl,
                        before-plain, before-edl, g.norm(), h.norm(), d.norm()))


@torch.no_grad()
def checkpoint(model, x, y, xv, yv, xs, ys):
    train, logits = gradient(model, x, y)
    h, val = gradient(model, xv, yv)
    score = model(xs)
    return torch.stack((ce(logits, y), (logits.argmax(1) == y).double().mean(),
                        ce(val, yv), cosine(train, h), ce(score, ys),
                        (score.argmax(1) == ys).double().mean()))


def pack(steps, fields, values):
    return [dict(step=t, **dict(zip(fields, row, strict=True)))
            for t, row in zip(steps, torch.stack(values).tolist(), strict=True)]


@torch.no_grad()
def run(name, seed, raw):
    n, start, stop, every, limit, _ = GRID[name]
    if n:
        model, x, y, val, labels, _, _, order = image.prepare(raw, n, seed)
        batches = order.flatten(0, 1).unbind()
        lr = image.SIZES[n][0]
        buf = [torch.zeros_like(p) for p in model.parameters()]
        plain = F.one_hot(y, 10).float()
        smooth = plain*.9 + .01
    else:
        trial = AnalyticTrial(seed, "B1")
        model, x, y, val, labels = trial.model, trial.x, trial.y, trial.val, trial.vy
        buf, lr = list(trial.buf.values()), 1.
        plain, smooth = target(y, 97, False), target(y, 97, True)
    xv, xs = val.chunk(2)
    yv, ys = labels.chunk(2)
    assert len(xv) == len(xs) == (5000 if n else 1882)

    def advance(m, v, step, active=None):
        targets = smooth if step > stop else plain
        if n:
            image.update(m, x, targets, batches[step-1], v, lr, active)
        elif active is not None:
            active.step()
        else:
            analytic_step(m, x, targets, dict(enumerate(v)), 2. if step > stop else lr)

    def read(m):
        return checkpoint(m, x, y, xv, yv, xs, ys)

    # Share the identical prefix. The control then follows its own no-echo path.
    b1 = [read(model)]
    for t in range(1, start+1):
        advance(model, buf, t)
        if t % every == 0:
            b1.append(read(model))
    control = b1.copy()
    other = copy.deepcopy(model)
    velocity = [v.clone() for v in buf]
    echo = image.Block(model, x, lr) if n else Factored(model, x, y, trial.buf, "B1")
    fork = copy.deepcopy(model)
    scratch = [torch.empty_like(v) for v in buf]
    probes = []
    warm = 20 if n else 1
    for t in range(start+1, limit+1):
        advance(other, velocity, t)
        if t <= stop:
            # The fork is overwritten each step. No diagnostic enters the live state.
            torch._foreach_copy_(list(fork.parameters()), list(model.parameters()))
            torch._foreach_copy_(scratch, buf)
            previous = flat(buf)
            h, logits = gradient(model, xv, yv)
            advance(fork, scratch, t)
            advance(model, buf, t, echo)
            # Both incoming velocities are identical, so momentum cancels exactly
            # in real arithmetic. Use the actual FP32 buffers from the trainers.
            base = flat(scratch)
            d = flat(buf)-base
            g = base - .9*previous
            probes.append(statistics(g, d, h, lr, ce(logits, yv),
                                     ce(fork(xv), yv), ce(model(xv), yv)))
        else:
            advance(model, buf, t)
        if t % every == 0:
            b1.append(read(model))
            control.append(read(other))
    probes = pack(range(start+1, stop+1), PROBE, probes)
    for row in probes[:warm]:
        assert row["delta_norm"] == 0 and row["realized"] == 0, row
        row["cos"] = None
    assert all(row["delta_norm"] > 0 for row in probes[warm:])
    steps = range(0, limit+1, every)
    return dict(name=name, seed=seed, ntrain=len(x), nprobe=len(xv), nscore=len(xs),
                probes=probes, b1=pack(steps, CHECK, b1), control=pack(steps, CHECK, control))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("use an alphanumeric tag")
    torch.set_num_threads(1)
    # Repeated embedding indices must accumulate in the same order in both forks.
    torch.use_deterministic_algorithms(True)
    ROOT.mkdir(exist_ok=True)
    path = ROOT / (PREFIX + args.tag + ".jsonl")
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                started=datetime.now(timezone.utc).isoformat(), grid=GRID, seeds=SEEDS,
                precision=torch.get_float32_matmul_precision())
    print(meta, flush=True)
    raw = image.mnist("cpu")
    with path.open("x") as file:
        print(json.dumps(meta), file=file, flush=True)
        for name in GRID:
            for seed in SEEDS:
                row = run(name, seed, raw)
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=file, flush=True)
                print(name, seed, "saved", datetime.now().isoformat(timespec="seconds"), flush=True)


if __name__ == "__main__":
    main()
