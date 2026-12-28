"""Plan 11. Bounded affine echoes on modular addition, with exact embedding and biases."""
import argparse
import copy
import json
import math

import torch

from layer_grok import LayerTrial, MaskedEcho, CONTROLS
from window_grok import CONFIG, ROOT, NAMES, STEP, schedule
from models import ModMLP

FOLDER = ROOT / "results" / "factors"
VERSION = "v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01"
SCREEN = ("LS400", "B1", "F4", "B2", "F8", "B4", "F16", "B8", "F32", "B16", "EHO")
DEV = "_B1-2-4-8-16_F4-8-16-32_dev_s0.jsonl"


class History:
    """Store N x K x input and N x K x output, never N dense weights."""

    def __init__(self, x, n, a, b, spec, length=200):
        self.k = int(spec[1:])
        self.block = math.ceil(length / self.k) if spec.startswith("B") else 0
        self.inputs = x.new_zeros(n, self.k, a)
        self.deltas = x.new_zeros(n, self.k, b)
        self.bias = x.new_zeros(n, b)
        self.t = 0
        self.gain = -10. / n

    @property
    def nbytes(self):
        return self.inputs.nbytes + self.deltas.nbytes + self.bias.nbytes

    @staticmethod
    def product(left, right, vector):
        weights = torch.bmm(right, vector.unsqueeze(2))
        return torch.bmm(weights.transpose(1, 2), left).squeeze(1)

    def correct(self, out, vector, backward=False):
        left, right = self.deltas, self.inputs
        if backward:
            left, right = right, left
        else:
            out.add_(self.bias, alpha=-.25)
        # Move the common decay outside both matrix-vector products.
        return out.add_(self.product(left, right, vector), alpha=-.25 * .98 ** (self.t - 1))

    def push(self, inputs, delta):
        self.bias.mul_(.98).add_(delta, alpha=self.gain)
        scale = self.gain * .98 ** (-self.t)
        if self.block:
            i, age = divmod(self.t, self.block)
            # Weighted mean input paired with sum of weighted deltas.
            w = .02 / (1 - .98 ** (age + 1))
            self.inputs[:, i].lerp_(inputs, w)
            self.deltas[:, i].add_(delta, alpha=scale)
        else:
            i = self.t % self.k
            self.inputs[:, i].copy_(inputs)
            torch.mul(delta, scale, out=self.deltas[:, i])
        self.t += 1


class Factored(MaskedEcho):
    def __init__(self, model, x, y, buf, spec, length=200):
        super().__init__(model, x, y, buf, "E")
        self.hist = {i: History(p, len(x), p.size(1), p.size(0), spec, length)
                     for i, p in (("1", self.p["w1"]), ("2", self.p["w2"]))}
        self.cache = {}

    def forward_layer(self, layer, i, inputs):
        self.cache[i] = inputs
        return self.hist[i].correct(layer(inputs), inputs)

    def backward_layer(self, i, delta):
        # This is the last use of the old history for this layer.
        hist = self.hist[i]
        grad = hist.correct(delta @ self.p["w" + i], delta, backward=True)
        hist.push(self.cache.pop(i), delta)
        return grad


def check():
    """Independent explicit history and full-model tests. Include repeated operands."""
    torch.manual_seed(42)
    errors = {}
    for spec in ("F4", "B1", "B4", "B8"):
        prototype = torch.empty((), device="cuda", dtype=torch.float64)
        hist = History(prototype, 3, 7, 5, spec)
        xs, ds = [], []
        errs = []
        for t in range(200):
            x = prototype.new_empty(3, 7).normal_()
            d = prototype.new_empty(3, 5).normal_()
            hist.push(x, d)
            xs.append(x)
            ds.append(d)
            if t not in (0, 2, 3, 4, 24, 25, 49, 50, 99, 100, 199):
                continue
            w = prototype.new_tensor([.98 ** (t-j) for j in range(t + 1)])
            a, b = torch.stack(xs), torch.stack(ds)
            bias = (-10/3) * (w[:, None, None] * b).sum(0)
            dense = prototype.new_zeros(3, 5, 7)
            if spec.startswith("F"):
                groups = [slice(j, j+1) for j in range(max(t-3, 0), t+1)]
            else:
                width = math.ceil(200 / int(spec[1:]))
                groups = [slice(j, j+width) for j in range(0, t+1, width)]
            for s in groups:
                weights = w[s, None, None]
                mean = (weights * a[s]).sum(0) / weights.sum()
                summed = (weights * b[s]).sum(0)
                dense += (-10/3) * summed[:, :, None] * mean[:, None, :]
            ref = -.25 * (torch.einsum("noi,ni->no", dense, x) + bias)
            back = -.25 * torch.einsum("noi,no->ni", dense, d)
            errs.extend([(hist.correct(torch.zeros_like(d), x) - ref).abs().max(),
                         (hist.correct(torch.zeros_like(x), d, True) - back).abs().max()])
        errors[spec] = torch.stack(errs).max().item()
        assert errors[spec] < 1e-10, errors
    x = torch.randint(7, (128, 2), device="cuda")
    y = x.sum(1) % 7
    base = ModMLP(7, 8, 12).cuda()
    for spec in ("F8", "B8"):
        buf = {k: torch.randn_like(p)*.01 for k, p in zip(NAMES, base.parameters())}
        ref = MaskedEcho(copy.deepcopy(base), x, y, copy.deepcopy(buf), "EHO")
        trial = Factored(copy.deepcopy(base), x, y, buf, spec, length=8)
        errs = []
        for _ in range(8):
            ref.step()
            trial.step()
            for key in NAMES:
                errs.extend([(trial.buf[key] - ref.buf[key]).abs().max(),
                             (trial.p[key] - ref.p[key]).detach().abs().max()])
        errors["full_" + spec] = torch.stack(errs).max().item()
        assert errors["full_" + spec] < 2e-5, errors
    return errors


class FactorTrial(LayerTrial):
    def __init__(self, seed, name):
        self.factor = name if name in SCREEN and name[0] in "BF" else None
        super().__init__(seed, name)

    def record(self):
        super().record()
        if self.factor:
            k = int(self.factor[1:])
            products = 4 * k * (256 + 512 + 512 + 97)
            vectors = 7 * 256
            for a, b in ((256, 512), (512, 97)):
                vectors += (5*a + 9*b) if self.factor.startswith("B") else (2*a + 8*b)
            row = self.rows[-1]
            row["affine_G"] += len(self.x) * self.active * products / 1e9
            row["modeled_G"] = row["affine_G"] + len(self.x) * self.active * vectors / 1e9


def target(y, classes, ls):
    result = torch.nn.functional.one_hot(y, classes).float()
    return result.mul_(.7).add_(.3 / classes) if ls else result


@torch.no_grad()
def analytic_step(model, x, labels, buf, lr):
    e = model.emb(x).flatten(1)
    a = model.fc1(e).relu()
    dz = model.fc2(a).softmax(1).sub_(labels)
    dh = (dz @ model.fc2.weight) * (a > 0)
    de = dh @ model.fc1.weight
    demb = torch.zeros_like(model.emb.weight)
    demb.index_add_(0, x.flatten(), de.reshape(len(x)*2, -1))
    grads = (demb, dh.T @ e, dh.sum(0), dz.T @ a, dz.sum(0))
    for p, v, g in zip(model.parameters(), buf.values(), grads, strict=True):
        v.mul_(.9).add_(g / len(x))
        p.mul_(.98).add_(v, alpha=-lr)


class AnalyticTrial(FactorTrial):
    def plain(self, ls):
        if not hasattr(self, "labels"):
            self.labels = {}
        if ls not in self.labels:
            self.labels[ls] = target(self.y, self.model.fc2.out_features, ls)
        analytic_step(self.model, self.x, self.labels[ls], self.buf, 2. if ls or self.tuned else 1.)


def check_plain():
    torch.manual_seed(42)
    x = torch.randint(7, (128, 2), device="cuda")
    y = x.sum(1) % 7
    model = ModMLP(7, 8, 12).cuda()
    ref = copy.deepcopy(model)
    buf = {k: torch.randn_like(p)*.01 for k, p in zip(NAMES, model.parameters())}
    velocity = copy.deepcopy(buf)
    errors = []
    for ls, lr in ((False, 1.), (False, 2.), (True, 2.)):
        analytic_step(model, x, target(y, 7, ls), buf, lr)
        ref.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(ref(x), y, label_smoothing=.3 if ls else 0.).backward()
        with torch.no_grad():
            for key, p, q in zip(NAMES, ref.parameters(), model.parameters()):
                velocity[key].mul_(.9).add_(p.grad)
                p.mul_(.98).add_(velocity[key], alpha=-lr)
                errors.extend([(p-q).abs().max(), (velocity[key]-buf[key]).abs().max()])
    error = torch.stack(errors).max().item()
    assert error < 2e-5
    return error


def run(seed, name, confirm, trial=FactorTrial):
    torch.cuda.reset_peak_memory_stats()
    t = trial(seed, name)
    start = CONTROLS.get(name, 200)
    for _ in range(start // STEP):
        t.block()
    size = 0
    if name not in CONTROLS:
        if t.factor:
            t.echo = Factored(t.model, t.x, t.y, t.buf, name)
            size = sum(v.nbytes for v in t.echo.hist.values())
        else:
            assert name == "EHO"
            t.echo = MaskedEcho(t.model, t.x, t.y, t.buf, name)
        size += sum(v.nbytes for v in t.echo.u.values())
        for _ in range(200 // STEP):
            t.block()
        t.echo = None
    spec = schedule(start, 200 if size else 0, "sgd" if t.tuned else "ls")
    r = t.finish(spec, 4000, confirm)
    r.update(name=name, echo_bytes=size, peak_bytes=torch.cuda.max_memory_allocated(),
             window_ms=(t.rows[7]["sec"]-t.rows[3]["sec"])*5)
    return r


def choose(rows, family):
    ref, empty = rows["EHO"], rows["LS400"]
    if not ref["good"] or not empty["good"] or ref["hit"]["update"] >= empty["hit"]["update"]:
        raise ValueError("Need successful development anchors and a positive saving")
    base = empty["hit"]["update"]
    saving = base - ref["hit"]["update"]

    def priority(r):
        fast = r["window_ms"] < 6.63
        retained = (base-r["hit"]["update"]) >= .8*saving
        work = r["hit"]["modeled_G"] <= ref["hit"]["modeled_G"]
        tier = 0 if fast and retained and work else 1 if fast and retained else 2 if fast else 3
        return tier, r["hit"]["update"] if tier == 2 else 0, r["hit"]["sec"]

    best = min((r for k, r in rows.items() if k.startswith(family) and r["good"]), key=priority)
    return best["name"], priority(best)[0]


def warmup(grid, trial):
    for name in grid:
        t = trial(0, name)
        if t.factor:
            t.echo = Factored(t.model, t.x, t.y, t.buf, name)
        elif t.mask:
            t.echo = MaskedEcho(t.model, t.x, t.y, t.buf, name)
        for _ in range(8):
            if t.echo is None:
                t.plain(name == "LS0")
            else:
                t.echo.step()
        del t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("check", "screen", "confirm", "analytic"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--dev", type=int, choices=range(5), default=0)
    args = ap.parse_args()
    if args.tag and not args.tag.isalnum():
        ap.error("use an alphanumeric replay tag")
    torch.set_num_threads(1)
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                precision=torch.get_float32_matmul_precision(), config={**CONFIG, "chunk": "full"},
                errors=check())
    trial = AnalyticTrial if args.mode == "analytic" else FactorTrial
    if args.mode in ("check", "analytic"):
        meta["plain_error"] = check_plain()
    print(meta, flush=True)
    if args.mode == "check":
        return
    FOLDER.mkdir(exist_ok=True)
    prefix = VERSION + args.tag
    screen = FOLDER / (prefix + DEV.replace("_s0.", f"_s{args.dev}."))
    if args.mode == "screen":
        grid, outputs = SCREEN, [(screen, [args.dev])]
    else:
        with screen.open() as f:
            next(f)
            rows = {r["name"]: r for r in map(json.loads, f)}
        assert set(rows) == set(SCREEN)
        (block, bt), (fifo, ft) = [choose(rows, fam) for fam in "BF"]
        meta["tiers"] = {block: bt, fifo: ft}
        meta["dev"] = args.dev
        grid = ("LS0", block, "LS400", "EHO", "LS200", fifo, "SGD2")
        suffix = "_analytic" if args.mode == "analytic" else ""
        outputs = [(FOLDER / f"{prefix}_dev{args.dev}_{block}_{fifo}{suffix}_s{s}-{s+3}.jsonl", range(s, s+4))
                   for s in (21, 25)]
    print(grid, meta.get("tiers"), flush=True)
    if any(path.exists() for path, _ in outputs):
        ap.error("use a fresh --tag")
    warmup(grid, trial)
    for path, seeds in outputs:
        with path.open("x") as f:
            print(json.dumps({"meta": meta}), file=f, flush=True)
            for seed in seeds:
                i = 3 * (seed-21) % len(grid) if args.mode != "screen" else 0
                for name in grid[i:] + grid[:i]:
                    r = run(seed, name, args.mode != "screen", trial)
                    print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
                    row = r["hit"] or r["last"]
                    print(seed, name, r["good"], row["update"], round(row["sec"], 3),
                          round(r["window_ms"], 3), round(row["modeled_G"]/1000, 3), flush=True)


if __name__ == "__main__":
    main()
