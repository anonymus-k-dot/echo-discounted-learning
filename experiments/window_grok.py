"""Plan 9. Timed full-echo windows with zero idle echo storage or updates."""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import modular
from loo_toy import LOOTrainer
from models import ModMLP

STEP = 50
DURATIONS = (50, 100, 200, 300, 400, 500, 600)
STARTS = (0, 200, 500)
TAILS = ("sgd", "ls")
NAMES = ("emb", "w1", "b1", "w2", "b2")
CONFIG = dict(p=97, frac=.2, alpha=.25, lr=1., wd=.02, mom=.9, ls_lr=2.,
              ls_wd=.01, smoothing=.3, chunk=1024, check=STEP, delay=200)
VERSION = "v1_add97_f20_a25_lr1_wd02_m9_ls30lr2wd01"


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def schedule(start=0, length=0, tail="sgd"):
    # None denotes continuous EDL. A zero duration with a positive start is
    # the paired loss-switch control.
    return dict(start=start, length=length, tail=tail)


def label(spec):
    if spec["length"] is None:
        return "continuous"
    return "s{start}_d{length}_{tail}".format(**spec)


class Trial:
    def __init__(self, seed):
        self.seed = seed
        torch.manual_seed(seed)
        self.x, self.y, rest, targets = modular(97, "add", .2, seed)
        self.val, self.test = rest.chunk(2)
        self.vy, self.ty = targets.chunk(2)
        self.model = ModMLP(97).cuda()
        self.echo = None
        self.step = 0
        self.active = 0
        self.rows = []
        self.t0 = stamp()
        self.buf = {k: torch.zeros_like(p) for k, p in zip(NAMES, self.model.parameters(), strict=True)}

    def enter(self):
        assert self.echo is None
        self.echo = LOOTrainer(self.model, self.x, self.y, lr=1., wd=.02, mode="loo",
                               alpha=.25, opt="sgd", mom=.9, chunk=1024, seed=self.seed)
        for k, p in zip(NAMES, self.model.parameters(), strict=True):
            assert self.echo.P[k] is p
        self.echo.mom = self.buf

    def branch(self):
        # Screen only. Copy only the network and its optimizer, drop all echoes.
        b = copy.copy(self)
        b.echo = None
        elapsed = self.rows[-1]["sec"]
        b.model = copy.deepcopy(self.model)
        b.buf = {k: v.clone() for k, v in self.buf.items()}
        b.rows = self.rows.copy()
        b.t0 = stamp() - elapsed
        return b

    def plain(self, ls):
        self.model.zero_grad(set_to_none=True)
        F.cross_entropy(self.model(self.x), self.y, label_smoothing=.3 if ls else 0.).backward()
        with torch.no_grad():
            for p, v in zip(self.model.parameters(), self.buf.values(), strict=True):
                v.mul_(.9).add_(p.grad)
                p.mul_(.98).add_(v, alpha=-2. if ls else -1.)

    @torch.no_grad()
    def record(self):
        train = (self.model(self.x).argmax(1) == self.y).sum().item()
        hits = (self.model(self.val).argmax(1) == self.vy).sum().item()
        # Dense weight products only, including train/validation evaluations.
        weights = 256 * 512 + 512 * 97
        train_flops = (6 * self.step + 7 * self.active) * weights * len(self.x)
        eval_flops = 2 * weights * (len(self.x) + len(self.val)) * (self.step // STEP)
        self.rows.append(dict(update=self.step, edl=self.active, train=train, val=hits,
                              sec=stamp() - self.t0, affine_G=(train_flops + eval_flops) / 1e9))

    def block(self, ls=False):
        for _ in range(STEP):
            if self.echo is None:
                self.plain(ls)
            else:
                self.echo.step()
                self.active += 1
            self.step += 1
        self.record()

    def finish(self, spec, limit, confirm):
        start, length, tail = spec.values()
        off = start + length if length is not None else 0
        cutoff = math.ceil(.99 * len(self.val))
        hit = None
        # The last active checkpoint evaluates ordinary weights before any tail update.
        streak = int(bool(self.rows) and self.rows[-1]["val"] >= cutoff)
        while self.step < (limit if hit is None else hit["update"] + 200):
            self.block(ls=tail == "ls")
            streak = streak + 1 if self.rows[-1]["val"] >= cutoff else 0
            if streak >= 3 and hit is None:
                hit = self.rows[-1]
        delayed = hit is not None and self.rows[-1]["val"] >= cutoff
        test = None
        if confirm:
            with torch.no_grad():
                test = (self.model(self.test).argmax(1) == self.ty).sum().item()
        good = delayed and (test is None or test >= math.ceil(.99 * len(self.test)))
        assert all(r["edl"] == (r["update"] if length is None else
                   min(length, max(0, r["update"] - start))) for r in self.rows)
        assert length is None or (self.echo is None and self.step >= off)
        return dict(seed=self.seed, name=label(spec), schedule=spec, limit=limit, hit=hit,
                    delayed=delayed, test=test, good=good, last=self.rows[-1],
                    ntrain=len(self.x), nval=len(self.val), ntest=len(self.test), rows=self.rows)


def independent(seed, spec, confirm):
    t = Trial(seed)
    start, length, tail = spec.values()
    for _ in range(start // STEP):
        t.block()
    if length is None:
        t.enter()
    elif length:
        t.enter()
        for _ in range(length // STEP):
            t.block()
        t.echo = None
    limit = 4000 if length == 0 or confirm and length is not None else 1600
    return t.finish(spec, limit, confirm)


def screen_grid(start):
    t = Trial(0)
    for _ in range(start // STEP):
        t.block()
    t.enter()
    for duration in DURATIONS:
        while t.active < duration:
            t.block()
        for tail in TAILS:
            b = t.branch()
            # Prefix seconds exclude branching, printing and sibling training.
            end = stamp()
            yield b.finish(schedule(start, duration, tail), 1600, False)
            t.t0 += stamp() - end


def warmup():
    t = Trial(0)
    for ls in (False, True):
        t.block(ls)
    t.enter()
    for _ in range(4):
        t.echo.step()
    stamp()


def emit(f, r):
    print(r["seed"], r["name"], "hit", r["hit"] and r["hit"]["update"],
          "last", r["last"]["update"], round(r["last"]["val"]/r["nval"], 4),
          "test", r["test"], "ok", r["good"], round(r["last"]["sec"], 2), flush=True)
    f.write(json.dumps(r, allow_nan=False) + "\n")
    f.flush()


CONTROLS = (schedule(), schedule(tail="ls"), schedule(length=None))
EXTRA = [schedule(0, d, "ls") for d in (50, 100, 500)] + [
    schedule(s, 0, "ls") for s in (50, 100, 150, 400, 500)]
DELAYED = [schedule(tail="ls"), schedule(length=None), schedule(0, 200, "ls"),
           schedule(200, 0, "ls")]
for duration in (50, 100, 150, 200):
    DELAYED.extend([schedule(200, duration, "ls"), schedule(200 + duration, 0, "ls")])


def screen(f):
    for spec in CONTROLS:
        emit(f, independent(0, spec, False))
    for start in STARTS:
        for r in screen_grid(start):
            emit(f, r)


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def select(rows):
    assert len(rows) == 3 + len(STARTS)*len(DURATIONS)*len(TAILS)
    assert all(r["seed"] == 0 for r in rows)
    ls, = [r for r in rows if r["name"] == "s0_d0_ls"]
    limit = ls["hit"]["update"] if ls["good"] else ls["limit"] + 1
    picks = []
    for tail in TAILS:
        group = [r for r in rows if r["schedule"]["length"] and r["schedule"]["tail"] == tail]
        eligible = [r for r in group if r["good"] and r["hit"]["update"] < limit]
        if eligible:
            chosen = min(eligible, key=lambda r: (r["schedule"]["length"], r["hit"]["update"],
                                                  r["schedule"]["start"]))
        else:
            chosen = max(group, key=lambda r: r["last"]["val"])
        picks.append(chosen["schedule"])
    return picks


def confirmation_grid(rows):
    picks = select(rows)
    specs = list(CONTROLS)
    for s in picks:
        start, duration, tail = s.values()
        specs.extend([s, schedule(start, duration - 50, tail)])
        if tail == "ls":
            specs.append(schedule(start + duration, 0, "ls"))
        specs.append(schedule(200 if start == 0 else 0, duration, tail))
    return list({label(s): s for s in specs}.values())


def confirm(f, specs, first_seed=5):
    for seed in range(first_seed, first_seed + 4):
        k = ((seed - first_seed) * 3) % len(specs)
        for s in specs[k:] + specs[:k]:
            emit(f, independent(seed, s, True))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["screen", "confirm", "select", "extra", "delayed"])
    ap.add_argument("--tag", default="", help="unique replay suffix for both stages")
    args = ap.parse_args()
    if args.tag and not args.tag.isalnum():
        ap.error("use an alphanumeric tag")
    base = ROOT / "results" / "windows" / (VERSION + args.tag)
    dev = base.with_name(base.name + "_screen_s0.jsonl")
    out = dev
    if args.mode == "delayed":
        specs = DELAYED
        out = base.with_name(base.name + "_delayed_s9-12.jsonl")
    elif args.mode != "screen":
        rows = read(dev)
        specs = confirmation_grid(rows)
        print("Picks", select(rows), "grid", [label(s) for s in specs], flush=True)
        if args.mode == "select":
            return
        out = base.with_name(base.name + "_confirm_s5-8.jsonl")
        if args.mode == "extra":
            if len(read(out)) != 4 * len(specs):
                ap.error("finish confirmation before starting the exploratory follow-up")
            specs = EXTRA
            out = base.with_name(base.name + "_extra_s5-8.jsonl")
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        ap.error("choose a new --tag for a fresh run")
    torch.set_num_threads(1)
    warmup()
    with out.open("x") as f:
        meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    precision=torch.get_float32_matmul_precision(), config=CONFIG)
        print(meta, flush=True)
        if args.mode == "screen":
            screen(f)
        else:
            confirm(f, specs, 9 if args.mode == "delayed" else 5)


if __name__ == "__main__":
    main()
