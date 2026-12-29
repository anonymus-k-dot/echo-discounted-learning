"""Experiment 13 follow-up. Localize the first training accuracy drop by weight transplants."""
import argparse
import json

import torch
from torch.nn import functional as F

from transformer_instability import ALL, BITS, FOLDER, FRESH, PREFIX, SITES, number, tf

SPLICE = "v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1010_a25_splice128_drop99_s8001-4_8101-4"


@torch.no_grad()
def evaluate(model, x, y):
    out = model(x)
    loss = number(F.cross_entropy(out.double(), y).item())
    return dict(ordinary=loss, correct=None if loss is None else (out.argmax(1) == y).sum().item())


@torch.no_grad()
def differences(model, control, opt):
    rows = {}
    for name in SITES:
        a = list(getattr(model, name).parameters())
        b = list(getattr(control, name).parameters())
        delta = tf.flat([p.grad for p in a]).double()-tf.flat([p.grad for p in b]).double()
        scale = tf.flat([opt.scales[id(p)] for p in a]).double()
        base = tf.flat(b).double()
        rows[name] = dict(raw=delta.norm().item(), scaled=(scale*delta).norm().item(),
                          distance=((tf.flat(a).double()-base).norm()/base.norm()).item())
    return rows


@torch.no_grad()
def transplant(target, model, control, mask):
    for site, bit in zip(SITES, BITS):
        source = model if mask & bit else control
        for p, q in zip(getattr(target, site).parameters(), getattr(source, site).parameters(), strict=True):
            p.copy_(q)


def run(record):
    seed = record["seed"]
    source, data = tf.setup(seed)
    x, y = data[:2]
    states, prefix, _ = tf.warm(source, data)
    assert prefix[-1] == record["warm"]
    full, plain, hybrid = [tf.ReadoutTransformer(source) for _ in range(3)]
    opt, base = tf.restore(full, states), tf.restore(plain, states)
    history = tf.History(full, len(x), opt)
    expected = {a["mask"]: a["curve"] for a in record["arms"]
                if not a["unit"] and a["alpha"] == tf.ALPHA}
    steps, hybrids = [], []
    for i, row in enumerate(expected[ALL]):
        if row["discounted"] is None or row["ordinary"] is None:
            break
        tf.update(plain, x, y, base)
        tf.update(full, x, y, opt, history)
        a, b = evaluate(full, x, y), evaluate(plain, x, y)
        for result, reference in ((a, row), (b, expected[0][i])):
            assert all(reference[k] == v for k, v in result.items())
        steps.append(dict(step=row["step"], full=a, frozen=b, layers=differences(full, plain, opt)))
        if a["correct"]*100 < 99*len(y):
            for mask in range(ALL+1):
                transplant(hybrid, full, plain, mask)
                hybrids.append(evaluate(hybrid, x, y))
            assert hybrids[0] == b and hybrids[ALL] == a
            break
    print(seed, steps[-1]["step"], "solo", [hybrids[m]["correct"] for m in BITS if hybrids],
          "revert", [hybrids[ALL ^ m]["correct"] for m in BITS if hybrids], flush=True)
    return dict(seed=seed, steps=steps, hybrids=hybrids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("choose an alphanumeric tag")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta, *records = map(json.loads, (FOLDER/(PREFIX+args.tag+".jsonl")).read_text().splitlines())
    assert meta["config"] == tf.CONFIG and meta["sites"] == list(SITES)
    assert tuple(r["seed"] for r in records) == tf.SEEDS+FRESH
    assert meta["gpu"] == torch.cuda.get_device_name() and meta["torch"] == str(torch.__version__)
    path = FOLDER/(SPLICE+args.tag+".json")
    if path.exists():
        parser.error("choose a new tag")
    result = dict(source=meta, records=[run(record) for record in records])
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
