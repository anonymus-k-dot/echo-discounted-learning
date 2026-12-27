"""Plan 8. Fixed diagnostic, not a replacement trainer. See docs/05_compute.md."""
import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import mnist, subsample_balanced
from loop_mlp import LoopMLP, LoopTrainer

LR, WD, MU, ALPHA = 0.03, 0.0005, 0.9, 0.1
BATCH, WIDTH, EPOCHS, EVERY = 128, 512, 200, 5
TARGETS = (85, 88, 89, 90)
SEEDS = (1, 2, 3, 4)


def cost(dims, n, embedding=False):
    """Per-example affine training arithmetic. No partial batches assumed."""
    base = full = dense = reduced = params = state = 0
    for k, (d, m) in enumerate(zip(dims, dims[1:])):
        q = int(k > 0 or embedding)
        base += 2 * d * m * (2 + q)
        dense += 2 * d * m * (1 + q)
        full += (5 + 2 * q) * d * m
        reduced += 2 * d + 7 * m + q * (2 * d + 2 * m)
        params += (d + 1) * m
        state += m + q * d
    result = dict(dims=dims, n=n, base=base, full_extra=full,
                  full_fp32_bytes=4 * n * (params + (dims[0] if embedding else 0)))
    if not embedding:
        result.update(dense_extra=dense, reduced_extra=reduced,
                      factored_fp32_bytes=4 * n * state)
    for key in list(result):
        if key.endswith("_extra"):
            ratio = 1 + result[key] / base
            result[key[:-6] + "_ratio"] = ratio
            result[key[:-6] + "_required_cut"] = 1 - 1 / ratio
    return result


def recount():
    baselines = (ROOT / "results/conf/baselines.jsonl").read_text().splitlines()
    modular = []
    for line in baselines:
        r = json.loads(line)
        a = r["args"]
        if a["ls"] != 0.3:
            continue
        f, seed = a["frac"], a["seed"]
        path, = (ROOT / "results/e1").glob(f"sgd_loo_frac{f}_*_s{seed}_conf.json")
        key = "test90" if f == 0.15 else "test99"
        e = json.loads(path.read_text())["first"][key] + 1
        b = r["first"].get(key)
        modular.append(dict(frac=f, seed=seed, target=key, edl_updates=e,
                            ls_updates=None if b is None else b + 1,
                            modeled_cost_ratio=None if b is None else (13/6) * e / (b + 1)))
    assert len({(r["frac"], r["seed"]) for r in modular}) == len(modular) == 12
    pilots = {}
    for mode, alpha in [("std", 1.0), ("loop", 0.1)]:
        path, = (ROOT / "results/e2").glob(f"{mode}_n100_noise0.0_*_a{alpha}_*_pilot.json")
        rows = json.loads(path.read_text())["rows"]
        pilots[mode] = {t: next((r["ep"] for r in rows if round(r["test"] * 10000) >= t*100),
                                None) for t in TARGETS}
    return dict(modular=modular, e2_seed0_first_epoch=pilots)


class Diagnostic:
    """Matched decoupled SGD. No echo computation or storage in the baselines."""
    def __init__(self, model, x, y, method):
        self.model, self.x, self.y, self.method = model, x, y, method
        self.vel = [torch.zeros_like(p) for p in model.parameters()]
        self.edl = method in ("dense", "reduced")
        if self.edl:
            self.last = torch.zeros(len(x), dtype=torch.long, device=x.device)
            self.c = [x.new_zeros(len(x), l.out_features) for l in model.lins]
            self.prev = [None] + [x.new_zeros(len(x), l.in_features) for l in model.lins[1:]]
        self.t = 0

    def step(self, idx):
        rho = 1 - LR * WD
        model = self.model
        model.zero_grad(set_to_none=True)
        a = self.x[idx]
        if self.edl:
            decay = (rho ** (self.t - self.last[idx]).float()).unsqueeze(1)
            saved = []
            for k, layer in enumerate(model.lins):
                c = self.c[k][idx] * decay
                prior = a if k == 0 else self.prev[k][idx]
                prod = prior * a
                if self.method == "dense":
                    s = prod @ torch.ones_like(layer.weight).T + 1
                else:
                    s = prod.sum(1, keepdim=True) + 1
                z = layer(a) - (ALPHA * c) * s
                z.retain_grad()
                saved.append((a, c, z))
                a = model.act(k, z)
        else:
            a = model(a)
        loss = F.cross_entropy(a, self.y[idx], label_smoothing=0.1 if self.method == "ls" else 0.)
        loss.backward()
        with torch.no_grad():
            for p, v in zip(model.parameters(), self.vel):
                v.mul_(MU).add_(p.grad)
                p.mul_(rho).add_(v, alpha=-LR)
            self.t += 1
            if self.edl:
                for k, (a, c, z) in enumerate(saved):
                    # z.grad already includes the mean-loss factor 1/B.
                    self.c[k][idx] = c.mul(rho).add_(z.grad, alpha=-LR/(1-MU))
                    if k:
                        self.prev[k][idx] = a
                self.last[idx] = self.t
        return loss.detach()


def parity(device):
    torch.manual_seed(7)
    x, y = torch.randn(23, 17, device=device), torch.arange(23, device=device) % 5
    model = LoopMLP(17, (19, 13), 5).to(device)
    ref = LoopTrainer(model, x, y, lr=LR, wd=WD, betas=(MU, .999), alpha=ALPHA, opt="sgd")
    checks = [Diagnostic(copy.deepcopy(model), x, y, m) for m in ("dense", "reduced")]
    errors = {d.method: {} for d in checks}
    for _ in range(5):
        for idx in torch.randperm(len(x), device=device).split(8):
            loss = ref.step(idx)
            for d in checks:
                err = errors[d.method]
                err["loss"] = max(err.get("loss", 0), abs(d.step(idx).item() - loss))
                for name, left, right in [
                    ("weights", model.parameters(), d.model.parameters()),
                    ("grad", [p.grad for p in model.parameters()], [p.grad for p in d.model.parameters()]),
                    ("c", ref.c, d.c), ("prev", ref.abar[1:], d.prev[1:]),
                    ("momentum", ref.mom, d.vel), ("last", [ref.last], [d.last])
                ]:
                    diff = max((a - b).abs().max().item() for a, b in zip(left, right, strict=True))
                    err[name] = max(err.get(name, 0), diff)
    assert all(v < 1e-5 for row in errors.values() for v in row.values()), errors
    return errors


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def micro():
    # Synthetic inputs exercise data movement and arithmetic only.
    torch.manual_seed(0)
    x = torch.randn(5000, 3072, device="cuda") * .1
    y = torch.arange(len(x), device="cuda") % 10
    model = LoopMLP(3072, (WIDTH, WIDTH), 10).cuda()
    names = ["sgd", "dense", "reduced"]
    runs = {m: Diagnostic(copy.deepcopy(model), x, y, m) for m in names}
    timings = {m: [] for m in names}
    for block in range(7):
        batches = list(torch.randperm(len(x), device="cuda").split(BATCH))[:-1]
        for m in names[block % 3:] + names[:block % 3]:
            start = stamp()
            for idx in batches:
                loss = runs[m].step(idx)
            ms = 1000 * (stamp() - start) / len(batches)
            assert torch.isfinite(loss).item()
            if block:
                timings[m].append(ms)
    return {k: dict(ms_per_step=v, median_ms=statistics.median(v)) for k, v in timings.items()}


def image_run(model, x, y, xv, yv, method, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    start = stamp()
    d = Diagnostic(copy.deepcopy(model), x, y, method)
    rows = []
    for epoch in range(1, EPOCHS + 1):
        for idx in torch.randperm(len(y), device="cuda", generator=gen).split(BATCH):
            loss = d.step(idx)
        if epoch % EVERY == 0:
            with torch.no_grad():
                hits = (d.model(xv).argmax(1) == yv).sum().item()
            rows.append(dict(epoch=epoch, correct=hits, seconds=stamp()-start))
            assert torch.isfinite(loss).item()
    targets = {}
    for t in TARGETS:
        for count in (1, 3):
            targets[f"{t}_x{count}"] = next((rows[j] for j in range(count-1, len(rows))
                                            if all(r["correct"] >= t*100
                                                   for r in rows[j-count+1:j+1])), None)
    return dict(seed=seed, method=method, targets=targets, history=rows,
                peak_allocated_bytes=torch.cuda.max_memory_allocated())


def images():
    # Split on CPU. Never evaluate the official test set.
    xa, ya, _, _ = mnist(device="cpu")
    methods = ["sgd", "ls", "reduced"]
    runs = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        perm = torch.randperm(len(ya), generator=torch.Generator().manual_seed(seed))
        val, pool = perm[:10000], perm[10000:]
        x, y = subsample_balanced(xa[pool], ya[pool], 100, seed)
        mu = x.mean(0, keepdim=True)
        data = ((x-mu).cuda(), y.cuda(), (xa[val]-mu).cuda(), ya[val].cuda())
        model = LoopMLP(784, (WIDTH, WIDTH), 10).cuda()
        if seed == SEEDS[0]:
            for m in methods:
                warm = Diagnostic(copy.deepcopy(model), *data[:2], m)
                for idx in torch.arange(1000, device="cuda").split(BATCH):
                    warm.step(idx)
                with torch.no_grad():
                    warm.model(data[2]).argmax(1)
                del warm
        j = (seed - 1) % 3
        for m in methods[j:] + methods[:j]:
            r = image_run(model, *data, m, seed)
            print(seed, m, r["targets"]["89_x3"], r["history"][-1], flush=True)
            runs.append(r)
    return runs


def linear_example():
    """Ordinary prediction coefficient for the orthogonal-input example in docs/05."""
    trace = []
    for t in range(1, 5):
        trace.append(dict(step=t, sgd_error=0.5**t,
                          edl_error=abs(1 - (1 - 0.55**t) / 0.9)))
    assert trace[2]["edl_error"] < 0.12 < trace[2]["sgd_error"]
    assert 0.1 / 0.9 < 0.12
    return trace


def summarize(report):
    micro_times = report["synthetic_rgb"]
    for method, row in micro_times.items():
        ms = row["median_ms"]
        print(method, "median ms", round(ms, 4), "time break-even cut (%)",
              round(100 * (1 - micro_times["sgd"]["median_ms"] / ms), 3))
    for method in ("sgd", "ls", "reduced"):
        runs = sorted((r for r in report["mnist_validation"] if r["method"] == method),
                      key=lambda r: r["seed"])
        assert [r["seed"] for r in runs] == list(SEEDS)
        print(method, "mean final (%)", statistics.mean(r["history"][-1]["correct"]
                                                      for r in runs) / 100)
        for key in runs[0]["targets"]:
            hits = [r["targets"][key] for r in runs]
            seconds = [h["seconds"] for h in hits if h]
            print(key, "epochs", [h and h["epoch"] for h in hits],
                  "median seconds among successes", round(statistics.median(seconds), 4)
                  if seconds else None)
    print("Linear example", linear_example())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, help="new JSON file for full CUDA run, omit for CPU checks")
    mode.add_argument("--summarize", type=Path, help="summarize an existing report without training")
    args = ap.parse_args()
    if args.summarize:
        summarize(json.loads(args.summarize.read_text()))
        return
    if args.out and args.out.exists():
        ap.error("choose a fresh output path")
    torch.set_num_threads(1)
    report = dict(torch=str(torch.__version__), cpu_parity=parity("cpu"),
                  saved=recount(), costs=dict(modular=cost([256, 512, 97], 1881, True),
                  mnist=cost([784, WIDTH, WIDTH, 10], 1000),
                  rgb5k=cost([3072, WIDTH, WIDTH, 10], 5000),
                  rgb50k=cost([3072, WIDTH, WIDTH, 10], 50000)))
    if not args.out:
        report["linear_example"] = linear_example()
        print(json.dumps(report, indent=2))
        return
    report.update(gpu=torch.cuda.get_device_name(), precision=torch.get_float32_matmul_precision(),
                  cuda=torch.version.cuda, cuda_parity=parity("cuda"),
                  config=dict(lr=LR, wd=WD, momentum=MU, alpha=ALPHA, batch=BATCH,
                              width=WIDTH, epochs=EPOCHS, every=EVERY, seeds=SEEDS))
    report["synthetic_rgb"] = micro()
    report["mnist_validation"] = images()
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
