"""Plan 16. Intervene on the global batch correction before momentum and decay."""
import argparse
import copy
import json
import math
from datetime import datetime, timezone

import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector as flat

from gradient_alignment import GRID, AnalyticTrial, Factored, analytic_step, image, target
from window_grok import NAMES

ROOT = image.ROOT / "results" / "components"
PREFIX = "v1_C-B1-P-Q_global_a25_m9_add97f20_u201-400_t4000_mnist1k-10k_u41-160_201-400_e50_valhalf_s5001-5008"
SEEDS = tuple(range(5001, 5009))
REPLICATION = "v1_C-B1-P-Q_global_a25_m9_add97f20_u201-400_t4000_valhalf_s5009-5016"
FRESH = tuple(range(5009, 5017))
ARMS = ("control", "B1", "parallel", "perpendicular")


def project(g, d):
    """Return P, Q and the signed scalar multiplier of g in P."""
    gg = g.dot(g)
    beta = g.dot(d) / torch.where(gg > 0, gg, torch.ones_like(gg))
    p = beta*g
    return p, d-p, beta


def apply_velocity(model, saved, velocity, chosen, lr, rho):
    pieces = chosen.split([v.numel() for v in velocity])
    for w, w0, v, segment in zip(model.parameters(), saved, velocity, pieces, strict=True):
        v.copy_(segment.view_as(v))
        w.copy_(w0).mul_(rho).add_(v, alpha=-lr)


@torch.no_grad()
def ablate(model, velocity, fork, scratch, plain_step, echo_step, arm, lr, rho,
           record=None, transform=None):
    assert arm in ARMS[2:]
    # The plain fork and B1 candidate see exactly the same pre-update state.
    params = list(model.parameters())
    saved = [p.clone() for p in params]
    torch._foreach_copy_(list(fork.parameters()), saved)
    torch._foreach_copy_(scratch, velocity)
    incoming = flat(velocity)
    plain_step(fork, scratch)
    echo_step()  # Advance this arm's B1 history once, even if only P or Q is applied.
    base = flat(scratch)
    g = base-image.MOM*incoming
    d = flat(velocity)-base
    p, q, beta = project(g, d)
    # Replace the proposed velocity and step, retaining the proposal history.
    correction = p if arm == "parallel" else q
    if transform is not None:
        correction = transform(g, correction)
    chosen = base + correction
    apply_velocity(model, saved, velocity, chosen, lr, rho)
    if record is not None:
        record(g, q)
    # Normalize by ||g|| ||d||, which remains well-conditioned when Q is small.
    orth = g.dot(q).abs()/(g.norm()*d.norm()).clamp_min(1e-30)
    return torch.stack((beta, orth, d.norm()))


@torch.no_grad()
def run(name, seed, raw, arms=ARMS, intervention=ablate, extra_echo=(), tail=None):
    n, start, stop, every, limit, threshold = GRID[name]
    delay = 100 if n else 200
    if n:
        initial, x, y, val, labels, xt, yt, order = image.prepare(raw, n, seed)
        batches = order.flatten(0, 1).unbind()
        lr = image.SIZES[n][0]
        rho = 1-lr*image.WD
        plain = F.one_hot(y, 10).float()
        smooth = plain*.9+.01
    else:
        trial = AnalyticTrial(seed, "B1")
        initial, x, y, val, labels = trial.model, trial.x, trial.y, trial.val, trial.vy
        xt, yt = trial.test, trial.ty
        lr, rho = 1., .98
        plain, smooth = target(y, 97, False), target(y, 97, True)
    xs, ys = val.chunk(2)[1], labels.chunk(2)[1]
    initial_v = [torch.zeros_like(w) for w in initial.parameters()]

    def step(m, v, t, block=None):
        lab = smooth if t > stop else plain
        if n:
            image.update(m, x, lab, batches[t-1], v, lr, block)
        elif block is None:
            analytic_step(m, x, lab, dict(zip(NAMES, v, strict=True)), 2. if t > stop else lr)
        else:
            block.step()

    def read(m, t):
        logits = m(xs)
        loss = F.cross_entropy(logits.double(), ys).item()
        if not math.isfinite(loss):
            return None
        return dict(step=t, score=(logits.argmax(1) == ys).sum().item(), loss=loss,
                    train=(m(x).argmax(1) == y).sum().item())

    def test(m):
        return (m(xt).argmax(1) == yt).sum().item()

    prefix = [read(initial, 0)]
    early_streak = 0
    early_hit = early_test = None
    for t in range(1, start+1):
        step(initial, initial_v, t)
        if t % every == 0:
            prefix.append(read(initial, t))
            early_streak = early_streak+1 if prefix[-1]["score"]/len(ys) >= threshold else 0
            if early_streak == 3 and early_hit is None:
                early_hit = t
            if early_hit is not None and t == early_hit+delay:
                early_test = test(initial)

    def train(arm):
        model = copy.deepcopy(initial)
        v = [w.clone() for w in initial_v]
        echo = None
        if arm in ("B1", "parallel", "perpendicular") or arm in extra_echo:
            echo = (image.Block(model, x, lr) if n else
                    Factored(model, x, y, dict(zip(NAMES, v, strict=True)), "B1"))
        custom = arm not in ("control", "B1")
        if custom:
            fork = copy.deepcopy(initial)
            scratch = [torch.empty_like(w) for w in v]
        curve = prefix.copy()
        projections = []
        hit, delayed, streak = early_hit, early_test, early_streak
        failure = None
        for t in range(start+every, limit+1, every):
            steps = range(t-every+1, t+1)
            if tail is not None and t > stop:
                tail(model, v, step, steps)
                steps = ()
            for u in steps:
                if u <= stop and custom:
                    diagnostic = intervention(
                        model, v, fork, scratch, lambda m, b: step(m, b, u),
                        lambda: step(model, v, u, echo), arm, lr, rho)
                    if diagnostic is not None:
                        projections.append(diagnostic)
                else:
                    step(model, v, u, echo if u <= stop else None)
            row = read(model, t)
            if row is None:
                failure = t
                break
            curve.append(row)
            streak = streak+1 if curve[t//every]["score"]/len(ys) >= threshold else 0
            if streak == 3 and hit is None:
                hit = t
            if hit is not None and t == hit+delay:
                delayed = test(model)
        diag = None
        if projections:
            matrix = torch.stack(projections)
            warm = 20 if n else 1
            assert matrix[:warm, 2].max().item() == 0
            finite = torch.isfinite(matrix).all(1)
            assert failure or finite.all().item()
            valid = matrix[finite & (matrix[:, 2] > 0)]
            diag = dict(steps=len(matrix), nonzero=len(valid), beta=valid[:, 0].tolist(),
                        orth_max=valid[:, 1].max().item() if len(valid) else None)
        return dict(curve=curve, hit=hit, delayed=delayed, final=test(model) if not failure else None,
                    failure=failure, diag=diag)

    results = {arm: train(arm) for arm in arms}
    return dict(name=name, seed=seed, ntrain=len(y), nscore=len(ys), ntest=len(yt),
                delay=delay, arms=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--replication", action="store_true", help="Plan 16a addition-only panel")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("use an alphanumeric tag")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ROOT.mkdir(exist_ok=True)
    prefix, seeds, grid = ((REPLICATION, FRESH, {"add": GRID["add"]}) if args.replication
                           else (PREFIX, SEEDS, GRID))
    path = ROOT / (prefix+args.tag+".jsonl")
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                started=datetime.now(timezone.utc).isoformat(), grid=grid, seeds=seeds, arms=ARMS,
                precision=torch.get_float32_matmul_precision(), deterministic=True)
    print(meta, flush=True)
    raw = None if args.replication else image.mnist("cpu")
    with path.open("x") as f:
        print(json.dumps(meta), file=f, flush=True)
        for name in grid:
            for seed in seeds:
                row = run(name, seed, raw)
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f, flush=True)
                print(name, seed, [a["hit"] for a in row["arms"].values()],
                      datetime.now().isoformat(timespec="seconds"), flush=True)


if __name__ == "__main__":
    main()
