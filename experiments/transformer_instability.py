"""Experiment 13. Intervene on individual transformer echoes from the same frozen state."""
import argparse
import json
import math
from datetime import datetime, timezone

import torch
from torch.nn import functional as F

import transformer_transfer as tf
from echo_layers import EchoCtx, EchoTable

SITES = ("tok", "pos", "qkv", "o", "fc1", "fc2", "unembed")
BITS = tuple(1 << i for i in range(len(SITES)))
ALL = sum(BITS)
EDGES = (ALL, 0, *BITS, *(ALL ^ b for b in BITS))
FRESH = (8101, 8102, 8103, 8104)
STEPS = 10
FOLDER = tf.ROOT / "results" / "instability"
PREFIX = "v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1010_a25_all128_s8001-4_edges_s8101-4_full0025-unit"


def names(mask):
    return [name for name, bit in zip(SITES, BITS) if mask & bit]


class MaskedHistory(tf.History):
    """Inactive modules still receive gradients, but never access per-example state."""
    def __init__(self, model, size, opt, mask, alpha, unit=False):
        self.mods = []
        self.ctx = model.ctx
        self.ctx.src = slice(None)
        self.ctx.alpha = alpha
        self.pc = ({k: torch.ones_like(p) for k, p in opt.scales.items()} if unit else opt.scales)
        for site, bit in zip(SITES, BITS):
            mod = getattr(model, site)
            if mask & bit:
                mod.setup(self.ctx, size)
                self.mods.append(mod)
            else:
                mod.ctx = EchoCtx()


def number(x):
    return x if math.isfinite(x) else None


@torch.no_grad()
def local_stats(mod, args, output):
    """Compare with the ordinary layer evaluated at the exact same incoming activations."""
    x, = args
    base = mod.P[x] if isinstance(mod, EchoTable) else F.linear(x, mod.weight, mod.bias)
    diff = output.double()-base.double()
    norm = lambda a: a.double().flatten(1).norm(dim=1)
    base_norm = norm(base)
    change = norm(diff)
    # QKV output includes the two unused query positions, just as in the actual module.
    return torch.stack([base_norm.norm()/math.sqrt(base.numel()),
                        norm(output).norm()/math.sqrt(base.numel()),
                        change.norm()/base_norm.norm().clamp_min(1e-30),
                        (change/base_norm.clamp_min(1e-30)).max(),
                        output.abs().max().double()])


@torch.no_grad()
def first_history(model, opt, x):
    """Effective scaling of the first per-example gradient, and its size vs weights."""
    result = {}
    for site in SITES:
        mod = getattr(model, site)
        if isinstance(mod, EchoTable):
            ids = (torch.cat([x, x.new_full((len(x), 1), model.p)], 1) if site == "tok" else
                   torch.arange(3, device=x.device).expand(len(x), 3))
            # Aggregate repeated row contributions once for the dense Frobenius norm.
            same = ids[:, :, None] == ids[:, None, :]
            u = torch.bmm(same.float(), mod.U)
            u.masked_fill_(same.tril(-1).any(2).unsqueeze(-1), 0.)
            parts = [(u, opt.scales[id(mod.P)][ids])]
        else:
            parts = [(mod.U, opt.scales[id(mod.weight)])]
            if mod.Ub is not None:
                parts.append((mod.Ub, opt.scales[id(mod.bias)]))
        scaled = sum(u.norm().double().square() for u, _ in parts).sqrt()
        raw = sum((u/p).norm().double().square() for u, p in parts).sqrt()
        params = list(mod.parameters())
        scale = tf.flat([opt.scales[id(p)] for p in params])
        relative = model.ctx.alpha*scaled/(math.sqrt(len(x))*tf.flat(params).double().norm())
        result[site] = dict(gain=(scaled/raw).item(), relative=relative.item(),
                            median_scale=scale.median().item(), max_scale=scale.max().item())
    return result


def trajectory(source, data, states, mask, alpha=tf.ALPHA, unit=False, steps=STEPS, trace_full=True):
    x, y = data[:2]
    model = tf.ReadoutTransformer(source)
    opt = tf.restore(model, states)
    hist = MaskedHistory(model, len(x), opt, mask, alpha, unit)
    trace = trace_full and mask == ALL
    stats = {}
    hooks = []
    if trace:
        def observe(mod, args, output):
            if model.ctx.active:
                stats[mod] = local_stats(mod, args, output)
        hooks = [m.register_forward_hook(observe) for m in hist.mods]
    rows = []
    first = None
    for i in range(1, steps+1):
        model.zero_grad(set_to_none=True)
        model.ctx.active = model.ctx.capture = True
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        model.ctx.active = model.ctx.capture = False
        row = dict(step=tf.FREEZE+i, discounted=number(loss.item()))
        rows.append(row)
        if trace:
            values = torch.stack([stats[m] for m in hist.mods]).tolist()
            row["local"] = {s: list(map(number, v)) for s, v in zip(SITES, values)}
        if row["discounted"] is None:
            break
        loss.backward()
        opt.step()
        hist.update()
        if trace and i == 1 and not unit:
            first = first_history(model, opt, x)
        with torch.no_grad():
            ordinary = model(x)
            post = F.cross_entropy(ordinary.double(), y).item()
            finite = torch.isfinite(opt.weights).all() & torch.isfinite(opt.m).all()
            row.update(ordinary=number(post), state=finite.item(),
                       correct=(ordinary.argmax(1) == y).sum().item() if math.isfinite(post) else None)
        if row["ordinary"] is None or not row["state"]:
            break
    for handle in hooks:
        handle.remove()
    return dict(mask=mask, alpha=alpha, unit=unit, curve=rows, first=first)


def panel(seed, original):
    source, data = tf.setup(seed)
    states, prefix, _ = tf.warm(source, data)
    if seed in tf.SEEDS:
        assert prefix == original[seed]["arms"]["frozen"]["curve"][:len(prefix)]
    assert prefix[-1]["train"]*100 >= 99*len(data[0])
    print(seed, "warm", prefix[-1]["train"], flush=True)
    arms = [trajectory(source, data, states, ALL, tf.SMALL),
            trajectory(source, data, states, ALL, unit=True)]
    masks = list(EDGES)
    if seed in tf.SEEDS:
        masks.extend(m for m in range(ALL+1) if m not in EDGES)
    for i, mask in enumerate(masks, 1):
        a = trajectory(source, data, states, mask)
        arms.append(a)
        if mask in EDGES or i % 32 == 0:
            last = a["curve"][-1]
            print(seed, i, mask, last["step"], last.get("correct"), flush=True)
    return dict(seed=seed, warm=prefix[-1], size=len(data[0]), arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("choose an alphanumeric tag")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    FOLDER.mkdir(exist_ok=True)
    prior, *runs = map(json.loads, (tf.FOLDER/(tf.PREFIX+".jsonl")).read_text().splitlines())
    assert prior["config"] == tf.CONFIG
    original = {r["seed"]: r for r in runs}
    meta = dict(config=tf.CONFIG, seeds=tf.SEEDS, fresh=FRESH, sites=SITES, steps=STEPS,
                small=tf.SMALL, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                precision=torch.get_float32_matmul_precision(), deterministic=True,
                local=["base_rms", "output_rms", "relative", "max_relative", "max_abs"],
                started=datetime.now(timezone.utc).isoformat())
    with (FOLDER/(PREFIX+args.tag+".jsonl")).open("x") as f:
        print(json.dumps(meta), file=f, flush=True)
        for seed in tf.SEEDS+FRESH:
            record = panel(seed, original)
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=f, flush=True)


if __name__ == "__main__":
    main()
