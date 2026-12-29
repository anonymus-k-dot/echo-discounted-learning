"""Experiment 14. Apply local output limits or a single magnitude-matched discount."""
import argparse
import json
import math
from datetime import datetime, timezone

import torch
from torch.nn import functional as F

from transformer_instability import SITES, tf

FOLDER = tf.ROOT / "results" / "limits"
STEM = "v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_match1e-4"
SCREEN = STEM+"_caps1-3e-3to-6_d500_s0"
CAPS = (.001, .0003, .0001, .00003, .00001, .000003, .000001)
TOL = 1e-4
SEEDS = (8301, 8302, 8303, 8304)
FIELDS = ("base", "raw", "alpha", "applied", "realized")


class Limit:
    """Observe each local correction at the inputs used by the actual forward pass."""
    def __init__(self, cap, scalar=None):
        self.cap = cap
        self.scalar = scalar
        self.layers = []

    def __call__(self, base, echo):
        with torch.no_grad():
            b, u = base.norm(), echo.norm()
            if self.scalar is None:
                alpha = (self.cap*b/u.clamp_min(1e-30)).clamp(max=tf.ALPHA)
            else:
                alpha = b.new_tensor(self.scalar)
        change = alpha*echo
        output = base-change
        with torch.no_grad():
            self.layers.append(torch.stack((b, u, alpha, change.norm(), (base-output).norm())))
        return output

    def metrics(self):
        assert len(self.layers) == len(SITES)
        layers = torch.stack(self.layers).tolist()
        if not all(math.isfinite(x) for v in layers for x in v):
            return None
        return dict(layers=layers, norm=math.hypot(*(v[3] for v in layers)),
                    realized=math.hypot(*(v[4] for v in layers)))


def fit(model, x, cap, target, guess):
    """Only backpropagate the accepted forward. Refit when upstream scaling changes the inputs."""
    scalar = None if target is None else (guess if target else 0.)
    for trial in range(1, 9):
        rule = Limit(cap, scalar)
        model.ctx.alpha = rule
        logits = model(x)
        info = rule.metrics()
        if info is None:
            return None, dict(error="nonfinite_norm", trials=trial)
        if target is None or abs(info["norm"]-target) <= TOL*target:
            return logits, dict(**info, trials=trial)
        if info["norm"] == 0:
            break
        scalar *= target/info["norm"]
        del logits
    return None, dict(**info, error="match", trials=trial)


def window(source, data, prefix, cap, targets=None, validation=False):
    states, warm, elapsed = prefix
    x, y = data[:2]
    model = tf.ReadoutTransformer(source)
    opt = tf.restore(model, states)
    assert tf.read(model, data, tf.FREEZE) == warm[-1]
    memory = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = tf.stamp()
    history = tf.History(model, len(x), opt)
    trace, curve = [], []
    guess = tf.SMALL
    status = "stable"
    for i in range(tf.STOP-tf.FREEZE):
        if targets is not None and i >= len(targets):
            status = "prefix"
            break
        t = tf.FREEZE+i+1
        model.zero_grad(set_to_none=True)
        model.ctx.active = model.ctx.capture = True
        target = None if targets is None else targets[i]
        logits, row = fit(model, x, cap, target, guess)
        row["step"] = t
        trace.append(row)
        model.ctx.active = model.ctx.capture = False
        if logits is None:
            status = row["error"]
            break
        if target:
            guess = row["layers"][0][2]
        loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss).item():
            status = "discounted"
            break
        row["discounted"] = loss.item()
        loss.backward()
        opt.step()
        history.update()
        with torch.no_grad():
            train = model(x)
            ordinary = F.cross_entropy(train.double(), y).item()
            if not math.isfinite(ordinary) or not torch.isfinite(opt.weights).all().item():
                status = "ordinary"
                break
            row.update(train=(train.argmax(1) == y).sum().item(), ordinary=ordinary)
        if row["train"]*100 < 99*len(y):
            status = "drop"
            break
        if validation and t % tf.EVERY == 0:
            check = tf.read(model, data, t)
            if check is None:
                status = "validation"
                break
            curve.append(check)
    seconds = tf.stamp()-start
    record = dict(status=status, trace=trace, curve=warm+curve if validation else [],
                  seconds=elapsed+seconds, window_seconds=seconds, echo_bytes=history.nbytes,
                  extra_peak_bytes=torch.cuda.max_memory_allocated()-memory)
    history.release()
    model.ctx.alpha = 0.
    return record, model, opt


def target_norms(record):
    return [row["norm"] for row in record["trace"] if "norm" in row and "error" not in row]


def delayed_train(model, opt, data):
    x, y = data[:2]
    tf.Replay(lambda: tf.update(model, x, y, opt)).advance(tf.DELAY)
    with torch.no_grad():
        logits = model(x)
        if not torch.isfinite(logits).all().item():
            return None
        return (logits.argmax(1) == y).sum().item()


def probe(source, data, prefix, cap):
    attempt = dict(cap=cap, arms={})
    targets = None
    for name in ("adaptive", "global"):
        arm, model, opt = window(source, data, prefix, cap, targets)
        attempt["arms"][name] = arm
        if arm["status"] == "stable":
            arm["delayed"] = delayed_train(model, opt, data)
        print(cap, name, arm["status"], len(arm["trace"]), arm.get("delayed"), flush=True)
        targets = target_norms(arm)
    return attempt


def qualifies(attempt, n):
    return all(a["status"] == "stable" and (a["delayed"] or 0)*100 >= n*99
               for a in attempt["arms"].values())


def metadata():
    return dict(config=tf.CONFIG, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                started=datetime.now(timezone.utc).isoformat(), sites=SITES, fields=FIELDS,
                precision=torch.get_float32_matmul_precision(), deterministic=True, tolerance=TOL)


def args_for(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("choose an alphanumeric tag")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    FOLDER.mkdir(exist_ok=True)
    return args.tag


def selection(tag):
    saved = json.loads((FOLDER/(SCREEN+tag+".json")).read_text())
    assert saved["config"] == tf.CONFIG and saved["seed"] == 0 and saved["size"] == 2822
    tried = saved["attempts"]
    assert [a["cap"] for a in tried] == list(CAPS[:len(tried)])
    assert not any(qualifies(a, saved["size"]) for a in tried[:-1])
    if not qualifies(tried[-1], saved["size"]):
        raise ValueError("no qualifying development pair")
    return tried[-1]["cap"], tried[-2]["cap"] if len(tried) > 1 else None


def main():
    tag = args_for(__doc__)
    path = FOLDER/(SCREEN+tag+".json")
    if path.exists():
        raise FileExistsError(path)
    source, data = tf.setup(0)
    prefix = tf.warm(source, data)
    saved = dict(**metadata(), seed=0, size=len(data[0]), attempts=[])
    for cap in CAPS:
        attempt = probe(source, data, prefix, cap)
        saved["attempts"].append(attempt)
        if qualifies(attempt, saved["size"]):
            break
    with path.open("x") as f:
        json.dump(saved, f, allow_nan=False, separators=(",", ":"))
    print("selected and stress", selection(tag))


if __name__ == "__main__":
    main()
