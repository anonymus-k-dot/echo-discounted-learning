"""Plan 27. One paired CUDA study of perturbation history on grouped modular addition."""
import argparse
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

from factor_grok import Factored, analytic_step
from window_grok import ROOT, ModMLP, NAMES, stamp

DEV = (27001, 27002)
TEST = tuple(range(27101, 27109))
RADII = (.05, .5, 2.)
SCALES = (.0025, .01, .04)
GRID = dict(SGD=(0.,), full=(.125, .25, .375), SAM=RADII, individual=RADII,
            shared=RADII, previous=SCALES, fresh=SCALES, EMA=(.5, 1., 2.),
            LS=(.1, .2, .3), LS400=(.3,), B1=(.25,), exact400=(.25,))
FOLDER = ROOT / "results" / "final"
PREFIX = ("v1_add97_group20_m9_lr1wd02_ls10-20-30lr2wd01_a125-25-375"
          "_rad05-5-2_g0025-01-04_ema98x5-1-2_win201-400_v50_t4000_d200_dev27001-2_s27101-8")
WINDOW = ("LS400", "B1", "exact400")


def split(seed):
    gen = torch.Generator().manual_seed(seed)
    diag = torch.arange(97)[torch.randperm(97, generator=gen)].repeat(2, 1).T
    pairs = torch.triu_indices(97, 97, offset=1).T
    pairs = pairs[torch.randperm(len(pairs), generator=gen)]
    blocks = []
    for d, p in zip(diag.split((19, 38, 40)), pairs.split((931, 1863, 1862)), strict=True):
        x = torch.cat((d, p, p.flip(1)))
        x = x[torch.randperm(len(x), generator=gen)]
        blocks.append((x, x.sum(1) % 97))
    assert len(torch.unique(torch.cat([x for x, _ in blocks]), dim=0)) == 97**2
    return blocks


def norm_scale(gs, radius):
    return radius / torch.stack([g.square().sum() for g in gs]).sum().sqrt().clamp_min(1e-12)


class Update:
    """Gradients at shifted weights. Store each single-example outer product as factors."""
    def __init__(self, model, x, lab, velocity, method, scale):
        self.params = tuple(model.parameters())
        self.x, self.lab, self.velocity = x, lab, tuple(velocity.values())
        self.method, self.scale = method, scale
        self.same = (x[:, :1] == x[:, 1:]).unsqueeze(-1).to(lab)
        self.history = None
        if method == "full":
            self.history = [p.new_zeros(len(x), *(p.shape if i else (2, p.size(1))))
                            for i, p in enumerate(self.params)]
        if method in ("shared", "EMA"):
            self.history = [torch.zeros_like(p) for p in self.params]

    def factors(self, params, dense=None, rank=None):
        emb, w, b, v, c = params
        e = F.embedding(self.x, emb)
        if dense is not None or rank is not None:
            de = dense[0] if dense is not None else rank[0]
            e.add_(de + self.same * de.flip(1))
        e = e.flatten(1)

        def correction(out, i, z, transpose=False):
            if dense is not None:
                mat = dense[i].transpose(1, 2) if transpose else dense[i]
                out.add_(torch.bmm(mat, z.unsqueeze(2)).squeeze(2))
                if not transpose:
                    out.add_(dense[i+1])
            elif rank is not None:
                left, right = rank[i+1], rank[i]
                if transpose:
                    left, right = right, left
                dot = (right * z).sum(1, keepdim=True)
                out.addcmul_(left, dot if transpose else dot + 1)
            return out

        a = correction(F.linear(e, w, b), 1, e).relu()
        dz = correction(F.linear(a, v, c), 3, a).softmax(1) - self.lab
        dh = correction(dz @ v, 3, dz, True) * (a > 0)
        de = correction(dh @ w, 1, dh, True).view(len(e), 2, -1)
        return de, e, dh, a, dz

    def rank(self, factors):
        de, e, dh, a, dz = factors
        scale = self.scale
        if self.method == "individual":
            # The shared embedding row receives both contributions for (i,i).
            sq = (de * (de + self.same * de.flip(1))).sum((1, 2))
            for z, d in ((e, dh), (a, dz)):
                sq.add_((z.square().sum(1)+1)*d.square().sum(1))
            scale = (scale / sq.clamp_min(1e-24).sqrt()).unsqueeze(1)
            de = de * scale.unsqueeze(2)
        else:
            de = de * scale
        return de, e, dh * scale, a, dz * scale

    def mean(self, factors):
        de, e, dh, a, dz = factors
        g = torch.zeros_like(self.params[0])
        g.index_add_(0, self.x.flatten(), de.flatten(0, 1))
        return [t / len(e) for t in (g, dh.T @ e, dh.sum(0), dz.T @ a, dz.sum(0))]

    @torch.no_grad()
    def step(self):
        method, params, hist = self.method, self.params, self.history
        if method in ("SAM", "shared"):
            gs = self.mean(self.factors(params)) if method == "SAM" else hist
            radius = norm_scale(gs, self.scale)
            factors = self.factors([p + radius*g for p, g in zip(params, gs)])
        elif method in ("individual", "fresh"):
            factors = self.factors(params, rank=self.rank(self.factors(params)))
        elif method == "previous":
            factors = self.factors(params, rank=hist)
            self.history = self.rank(factors)
        elif method == "full":
            factors = self.factors(params, dense=hist)
            gain = 10*self.scale / len(self.x)
            hist[0].mul_(.98).add_(factors[0], alpha=gain)
            for i in (1, 3):
                d = factors[i+1] * gain
                hist[i].mul_(.98).addcmul_(d.unsqueeze(2), factors[i].unsqueeze(1))
                hist[i+1].mul_(.98).add_(d)
        elif method == "EMA":
            factors = self.factors(params)
        else:
            raise ValueError(method)
        for i, (p, m, g) in enumerate(zip(params, self.velocity, self.mean(factors), strict=True)):
            if method == "shared":
                hist[i].mul_(.98).add_(g)
            if method == "EMA":
                hist[i].mul_(.98).add_(g, alpha=.02)
                g.add_(hist[i], alpha=self.scale)
            m.mul_(.9).add_(g)
            p.mul_(.98).sub_(m)


def verify():
    """Five-step independent dense autograd reference including both tied and distinct rows."""
    torch.manual_seed(777)
    x = torch.tensor([[0, 0], [0, 1], [3, 3], [2, 0], [4, 2]], device="cuda")
    y = x.sum(1) % 5
    lab = F.one_hot(y, 5).double()
    base = ModMLP(5, 6, 9).double().cuda()
    errors = {}
    for name in ("SAM", "individual", "previous", "fresh", "full", "shared", "EMA"):
        model = copy.deepcopy(base)
        buf = dict(zip(NAMES, map(torch.zeros_like, model.parameters()), strict=True))
        a = GRID[name][1]
        step = Update(model, x, lab, buf, name, a)
        ref = torch.nn.utils.parameters_to_vector(base.parameters()).detach()
        velocity = torch.zeros_like(ref)
        shifts = ref.new_zeros(len(x), len(ref))
        avg = torch.zeros_like(ref)

        def gradients(points):
            z = points.detach().requires_grad_()
            gs = []
            for row, xi, yi in zip(z, x, y):
                table, w, b, v, c = row.split([p.numel() for p in base.parameters()])
                e = table.view(5, 6)[xi].flatten()
                logits = v.view(5, 9) @ (w.view(9, 12) @ e+b).relu()+c
                gs.append(torch.autograd.grad(F.cross_entropy(logits, yi), row)[0])
            return torch.stack(gs)

        err = 0
        for _ in range(5):
            if name in ("SAM", "individual", "fresh"):
                g = gradients(ref.expand_as(shifts))
                if name == "SAM":
                    g = g.mean(0, keepdim=True)
                shifts = a * (g if name == "fresh" else F.normalize(g, dim=1))
                shifts = shifts.expand(len(x), -1)
            gs = gradients(ref + shifts)
            mean = gs.mean(0)
            if name == "full":
                shifts = .98*shifts + 10*a/len(x)*gs
            if name == "previous":
                shifts = a*gs
            if name == "shared":
                avg = .98*avg + mean
                shifts = (a*F.normalize(avg, dim=0)).expand_as(shifts)
            if name == "EMA":
                avg = .98*avg + .02*mean
                mean = mean + a*avg
            velocity = .9*velocity + mean
            ref = .98*ref - velocity
            step.step()
            err = max(err, (torch.nn.utils.parameters_to_vector(model.parameters()).detach()-ref).abs().max().item())
        errors[name] = err
        assert err < 1e-9, (name, err)
    return errors


def work(method, t):
    """Affine matrix arithmetic and outer-product state updates, 2 per multiply-add."""
    d = 256*512 + 512*97
    n = 1881
    active = max(0, min(200, t-200)) if method in WINDOW else t
    flops = d*(6*n*t + 2*(n+3764)*(t//50))
    if method in ("exact400", "full"):
        flops += 7*n*d*active
    if method == "SAM":
        flops += 6*n*d*t
    if method in ("individual", "fresh"):
        flops += 4*n*d*t
    if method in ("individual", "fresh", "previous", "B1"):
        uses = active - int(method == "previous")
        flops += 4*n*(256+512+512+97)*max(0, uses)
    return flops / 1e12


def setup(seed):
    torch.manual_seed(seed)
    blocks = [(x.cuda(), y.cuda()) for x, y in split(seed)]
    return ModMLP(97).cuda(), blocks


@torch.no_grad()
def train(initial, blocks, name, value, confirm, warm=False):
    model = copy.deepcopy(initial)
    (x, y), (vx, vy), (tx, ty) = blocks
    velocity = dict(zip(NAMES, map(torch.zeros_like, model.parameters()), strict=True))
    plain = F.one_hot(y, 97).float()
    ls = value if name == "LS" else .3
    smooth = plain*(1-ls) + ls/97
    rows = []
    hit = failure = test = rule = None
    streak = 0
    torch.cuda.reset_peak_memory_stats()
    start = stamp()
    for t in range(50, 4201, 50):
        if t == 50 and name not in (*WINDOW, "SGD", "LS"):
            rule = Update(model, x, plain, velocity, name, value)
        if name in WINDOW:
            if t == 250 and name == "B1":
                rule = Factored(model, x, y, velocity, "B1")
            if t == 250 and name == "exact400":
                rule = Update(model, x, plain, velocity, "full", value)
            if t == 450:
                rule = None
        smoothed = name == "LS" or (name in WINDOW and t > 400)
        for _ in range(50):
            if rule is not None:
                rule.step()
            else:
                analytic_step(model, x, smooth if smoothed else plain, velocity, 2. if smoothed else 1.)
        a, b = model(x), model(vx)
        if not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():
            failure = t
            break
        tr = (a.argmax(1) == y).sum().item()
        val = (b.argmax(1) == vy).sum().item()
        rows.append(dict(step=t, train=tr, val=val, sec=stamp()-start, TF=work(name, t),
                         peak=torch.cuda.max_memory_allocated()))
        streak = streak+1 if val*100 >= 99*len(vy) else 0
        if hit is None and streak == 3:
            hit = t
        if warm or t == (4000 if hit is None else hit+200):
            break
    elapsed = stamp()-start
    peak = torch.cuda.max_memory_allocated()
    if confirm and failure is None and hit is not None:
        logits = model(tx)
        test = (logits.argmax(1) == ty).sum().item() if torch.isfinite(logits).all().item() else 0
    passed = (failure is None and hit is not None and rows[-1]["val"]*100 >= 99*len(vy)
              and (not confirm or test*100 >= 99*len(ty)))
    return dict(method=name, value=value, good=passed, hit=hit, test=test, failure=failure,
                elapsed=elapsed, peak=peak, rows=rows)


def select(dev):
    def rank(name, value):
        runs = [r for r in dev if r["method"] == name and r["value"] == value]
        assert sorted(r["seed"] for r in runs) == list(DEV)
        return (-sum(r["good"] for r in runs), sum(r["hit"] if r["good"] else 4050 for r in runs),
                -sum(0 if r["failure"] else r["rows"][-1]["val"] for r in runs))
    return {name: min(values, key=lambda v: rank(name, v)) for name, values in GRID.items()}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("Use an alphanumeric replay tag")
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / (PREFIX+args.tag+".jsonl")
    if path.exists():
        parser.error("Choose a new tag. Existing evidence is preserved.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    protocol = (ROOT/"plan.md").read_text(encoding="utf-8").split("### Plan 27", 1)[1].split("\n---", 1)[0]
    meta = dict(started=datetime.now(timezone.utc).isoformat(), gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), precision=torch.get_float32_matmul_precision(),
                cuda=torch.version.cuda, deterministic=True, grid=GRID, dev=DEV, test=TEST,
                protocol=protocol, script_sha256=digest(__file__), errors=verify())
    print(meta["gpu"], meta["errors"], flush=True)
    initial, blocks = setup(777)
    for name, grid in GRID.items():
        train(initial, blocks, name, grid[0], False, warm=True)
    train(initial, blocks, "B1", .25, False)
    with path.open("x", encoding="utf-8") as f:
        def save(row):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f, flush=True)

        save(dict(meta=meta))
        dev = []
        for phase, seeds in (("dev", DEV), ("test", TEST)):
            if phase == "test":
                chosen = select(dev)
                save(dict(chosen=chosen))
                print("Locked", chosen, flush=True)
            for j, seed in enumerate(seeds):
                initial, blocks = setup(seed)
                names = list(GRID)
                offset = (5*j) % len(names)
                for pos, name in enumerate(names[offset:]+names[:offset]):
                    for value in (GRID[name] if phase == "dev" else [chosen[name]]):
                        row = train(initial, blocks, name, value, phase == "test")
                        row.update(phase=phase, seed=seed, position=pos)
                        save(row)
                        if phase == "dev":
                            dev.append(row)
                        print(seed, name, value, row["good"], row["hit"], row["failure"],
                              round(row["elapsed"], 3), flush=True)
        save(dict(finished=datetime.now(timezone.utc).isoformat()))


if __name__ == "__main__":
    main()
