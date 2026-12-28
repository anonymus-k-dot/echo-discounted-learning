"""Plan 13. Paired one-block image classification with shuffled minibatches."""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import mnist, subsample_balanced
from loop_mlp import LoopMLP

FOLDER = ROOT / "results" / "image_b1"
PREFIX = "v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_B1u41-160_201-400_SGD_LS0-8-20_e50_s2001-2008_r3"
SIZES = {1000: (.03, 8900, "n1000_bs50_lr03_v89"), 10000: (.10, 9600, "n10000_bs500_lr10_v96")}
# Each tuple gives the number of plain epochs and the epoch after which smoothing starts.
GRID = {"B1early": (2, 8), "LS0": (0, 0), "LS20": (20, 20),
        "B1direct": (10, 20), "LS8": (8, 8), "SGD": (50, 50)}
SEEDS = tuple(range(2001, 2009))
ALPHA, MOM, WD = .25, .9, .0005
DIMS = (784, 512, 512, 10)
TRAIN = 4*784*512 + 6*(512*512 + 512*10)
EVAL = 2*(784*512 + 512*512 + 512*10)
# Dot + bias, forward correction, delta update, then input gradient and mean maintenance.
EXTRA = 2 + sum(2*d + 5*m + (2*m + 6*d if i else 0)
                for i, (d, m) in enumerate(zip(DIMS, DIMS[1:])))


class Block:
    """One pair per example and layer, with a shared scalar age weight per example."""

    def __init__(self, model, x, lr):
        self.rho = 1 - lr*WD
        self.gain = -lr/(1-MOM)
        self.t = 0
        self.widths = [1] + [l.out_features for l in model.lins] + [l.in_features for l in model.lins[1:]]
        self.state = x.new_zeros(len(x), sum(self.widths))

    def begin(self, idx, inputs):
        self.rows = self.state.index_select(0, idx)
        mass, *vectors = self.rows.split(self.widths, dim=1)
        self.d = vectors[:len(self.widths)//2]
        self.a = [inputs, *vectors[len(self.d):]]
        self.scale = -ALPHA * self.rho**(self.t-1)
        self.inverse = self.rho**(-self.t)
        self.blend = self.inverse / mass.add_(self.inverse)

    def forward(self, i, z, a):
        dot = (self.a[i]*a).sum(1, keepdim=True).add_(1)
        return z.addcmul_(self.d[i], dot, value=self.scale)

    def backward(self, i, dx, delta):
        dot = (self.d[i]*delta).sum(1, keepdim=True)
        return dx.addcmul_(self.a[i], dot, value=self.scale)

    def push(self, idx, activations, deltas):
        for i, (a, delta) in enumerate(zip(activations, deltas, strict=True)):
            self.d[i].add_(delta, alpha=self.gain*self.inverse/len(idx))
            if i:
                self.a[i].lerp_(a, self.blend)
        self.state.index_copy_(0, idx, self.rows)
        self.t += 1


@torch.no_grad()
def update(model, x, labels, idx, velocity, lr, block=None):
    a = x.index_select(0, idx)
    if block is not None:
        block.begin(idx, a)
    inputs = []
    for i, layer in enumerate(model.lins):
        inputs.append(a)
        z = layer(a)
        if block is not None:
            block.forward(i, z, a)
        a = z.relu() if i+1 < len(model.lins) else z
    delta = a.softmax(1).sub_(labels.index_select(0, idx))
    deltas = [None]*len(inputs)
    for i in reversed(range(len(inputs))):
        deltas[i] = delta
        if i:
            dx = delta @ model.lins[i].weight
            if block is not None:
                block.backward(i, dx, delta)
            delta = dx * (inputs[i] > 0)
    for i, (layer, a, delta) in enumerate(zip(model.lins, inputs, deltas, strict=True)):
        for p, v, g in ((layer.weight, velocity[2*i], delta.T @ a),
                        (layer.bias, velocity[2*i+1], delta.sum(0))):
            v.mul_(MOM).add_(g, alpha=1/len(idx))
            p.mul_(1-lr*WD).add_(v, alpha=-lr)
    if block is not None:
        block.push(idx, inputs, deltas)


def check():
    """Autograd at explicitly discounted dense weights reconstructed from past visits."""
    torch.manual_seed(42)
    x = torch.randn(11, 7, device="cuda", dtype=torch.float64)
    y = torch.arange(11, device="cuda") % 4
    lr, rho = .03, 1-.03*WD
    model = LoopMLP(7, (8, 6), 4).double().cuda()
    params = [p.detach().clone() for p in model.parameters()]
    v = [torch.randn_like(p)*.01 for p in params]
    vr = copy.deepcopy(v)
    history = [[] for _ in x]
    block = Block(model, x, lr)
    errors = []
    for t, batch in enumerate(([2, 1, 0], [4, 1, 3], [0, 2, 4], [5, 7, 8], [1, 3, 2],
                               [4, 3, 1], [2, 4, 1], [0, 1, 2], [3, 2, 1])):
        use, smooth = 1 <= t <= 6, t > 6
        labels = F.one_hot(y, 4).double()
        if smooth:
            labels = .9*labels + .1/4
        update(model, x, labels, torch.tensor(batch, device=x.device), v, lr, block if use else None)
        grads = []
        for j in batch:
            echo = [torch.zeros_like(p) for p in params]
            if use and history[j]:
                for i in range(3):
                    weights = [rho**(t-u-1) for u, _, _ in history[j]]
                    mean = sum(w*a[i] for w, (_, a, _) in zip(weights, history[j]))/sum(weights)
                    total = sum(w*d[i] for w, (_, _, d) in zip(weights, history[j]))
                    echo[2*i+1] = -lr/(1-MOM)/len(batch)*total
                    echo[2*i] = torch.outer(echo[2*i+1], mean)
            point = [(p-ALPHA*e).requires_grad_() for p, e in zip(params, echo)]
            a, inputs, zs = x[j], [], []
            for i in range(3):
                inputs.append(a.detach())
                z = F.linear(a, point[2*i], point[2*i+1])
                zs.append(z)
                a = z.relu() if i < 2 else z
            loss = F.cross_entropy(a[None], y[j:j+1], label_smoothing=.1 if smooth else 0.)
            g = torch.autograd.grad(loss, point+zs)
            grads.append(g[:6])
            if use:
                history[j].append((t, inputs, g[6:]))
        for i, p in enumerate(model.parameters()):
            vr[i] = MOM*vr[i] + torch.stack([g[i] for g in grads]).mean(0)
            params[i] = rho*params[i]-lr*vr[i]
            errors.extend([(params[i]-p.detach()).abs().max(), (vr[i]-v[i]).abs().max()])
    err = torch.stack(errors).max().item()
    assert err < 1e-10, err
    return err


def prepare(raw, n, seed):
    x, y, xt, yt = raw
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
    val, pool = perm[:10000], perm[10000:]
    train, labels = subsample_balanced(x[pool], y[pool], n//10, seed)
    center = train.mean(0, keepdim=True)
    torch.manual_seed(seed)
    model = LoopMLP(784, (512, 512), 10).cuda()
    gen = torch.Generator().manual_seed(seed+50000)
    order = torch.stack([torch.randperm(n, generator=gen) for _ in range(50)]).view(50, 20, -1)
    return (model, *(z.cuda() for z in (train-center, labels, x[val]-center, y[val], xt-center, yt, order)))


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def train(data, name, seed, repeat, warm=False):
    initial, x, y, xv, yv, xt, yt, order = data
    n = len(x)
    lr, target, _ = SIZES[n]
    start, stop = GRID[name]
    model = copy.deepcopy(initial)
    torch.cuda.reset_peak_memory_stats()
    t0 = stamp()
    v = [torch.zeros_like(p) for p in model.parameters()]
    plain = F.one_hot(y, 10).float()
    smooth = plain*.9 + .01 if stop < 50 else None
    block = snapshot = hit = None
    rows = []
    streak = active = size = 0
    for ep, batches in enumerate(order.unbind(), 1):
        if start < ep <= stop and block is None:
            block = Block(model, x, lr)
            size = block.state.nbytes
        for idx in batches.unbind():
            update(model, x, smooth if ep > stop else plain, idx, v, lr, block)
        if block is not None:
            active += 1
            if ep == stop:
                block = None
        correct = (model(xv).argmax(1) == yv).sum().item()
        sec = stamp()-t0
        ops = ep*(n*TRAIN + len(yv)*EVAL) + active*n*EXTRA
        rows.append(dict(epoch=ep, correct=correct, sec=sec, active=active, ops=ops))
        streak = streak+1 if correct >= target else 0
        if streak == 3 and ep <= 45 and hit is None:
            hit = ep
        if hit and ep == hit+5:
            snapshot = copy.deepcopy(model)
        if warm and ep == 9:
            return
    peak = torch.cuda.max_memory_allocated()
    final = (model(xt).argmax(1) == yt).sum().item()
    delayed = (snapshot(xt).argmax(1) == yt).sum().item() if snapshot else None
    good = bool(hit and rows[hit+4]["correct"] >= target and delayed >= target)
    return dict(seed=seed, repeat=repeat, name=name, n=n, rows=rows, hit=hit, good=good,
                test=delayed, final=final, echo_bytes=size, peak_bytes=peak)


@torch.no_grad()
def check_work(paths, tag):
    """Count dispatched dense operators separately from the timed workloads."""
    from torch.utils.flop_counter import FlopCounterMode

    raw = mnist("cpu")
    result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), seed=SEEDS[0], counts={})
    for n, path in paths.items():
        model, x, y, xv, _, _, _, order = prepare(raw, n, SEEDS[0])
        velocity = [torch.zeros_like(p) for p in model.parameters()]
        plain = F.one_hot(y, 10).float()
        lr = SIZES[n][0]
        block = Block(model, x, lr)
        for idx in order[0]:
            update(model, x, plain, idx, velocity, lr, block)
        counts = {}
        for name, labels, echo in (("plain", plain, None), ("B1", plain, block),
                                   ("smoothed", plain*.9+.01, None), ("validation", None, None)):
            with FlopCounterMode(display=False) as counter:
                if labels is None:
                    model(xv)
                else:
                    update(model, x, labels, order[1, 0], velocity, lr, echo)
            counts[name] = {str(k): v for k, v in counter.get_flop_counts()["Global"].items()}
        dense = {name: sum(ops.get("aten."+op, 0) for op in ("addmm", "mm", "bmm"))
                 for name, ops in counts.items()}
        assert dense["plain"] == dense["smoothed"] == dense["B1"] == TRAIN*(n//20)
        assert dense["validation"] == EVAL*len(xv)
        verified = 0
        with path.open() as f:
            next(f)
            for trial in map(json.loads, f):
                for row in trial["rows"]:
                    products = row["epoch"] * (20*dense["plain"] + dense["validation"])
                    assert row["ops"] == products + n*row["active"]*EXTRA
                    verified += 1
        assert verified == 7200
        result["counts"][n] = dict(operators=counts, dense=dense, checkpoints=verified)
    with (FOLDER / f"{PREFIX}{tag}_n1000-10000_bs50-500_lr03-10_operators_s2001.json").open("x") as f:
        json.dump(result, f, indent=2)
    print(result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--check-work", action="store_true")
    args = ap.parse_args()
    if args.tag and not args.tag.isalnum():
        ap.error("use an alphanumeric tag")
    torch.set_num_threads(1)
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                precision=torch.get_float32_matmul_precision(), error=check(),
                schedules=GRID, dims=DIMS, alpha=ALPHA, momentum=MOM, wd=WD, smoothing=.1,
                seeds=SEEDS, train_ops=TRAIN, eval_ops=EVAL, extra_ops=EXTRA)
    print(meta, flush=True)
    if args.check:
        return
    FOLDER.mkdir(exist_ok=True)
    paths = {n: FOLDER / f"{PREFIX}{args.tag}_{suffix}.jsonl" for n, (_, _, suffix) in SIZES.items()}
    if args.check_work:
        check_work(paths, args.tag)
        return
    if any(p.exists() for p in paths.values()):
        ap.error("choose an unused tag")
    raw = mnist("cpu")
    for n, path in paths.items():
        train(prepare(raw, n, 0), "B1early", 0, 0, True)
        names = tuple(GRID)
        with path.open("x") as f:
            print(json.dumps(dict(meta={**meta, "n": n, "lr": SIZES[n][0], "target": SIZES[n][1]})),
                  file=f, flush=True)
            for r in range(3):
                for seed in SEEDS[r*3:] + SEEDS[:r*3]:
                    data = prepare(raw, n, seed)
                    seq = names if seed%2 else names[::-1]
                    i = (seed-2001+2*r)%6
                    for name in seq[i:]+seq[:i]:
                        trial = train(data, name, seed, r+1)
                        print(json.dumps(trial, separators=(",", ":"), allow_nan=False), file=f, flush=True)
                        pt = trial["rows"][(trial["hit"] or 50)-1]
                        print(n, r+1, seed, name, trial["hit"], trial["good"], trial["test"],
                              trial["final"], round(pt["sec"], 3), flush=True)
                    del data


if __name__ == "__main__":
    main()
