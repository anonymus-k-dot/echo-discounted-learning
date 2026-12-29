"""Experiment 12, development seed only. Select on training stability."""
import argparse
import json
from datetime import datetime, timezone

import torch
import torch.nn.functional as F

from transformer_transfer import (CONFIG, FOLDER, FREEZE, STOP, DELAY, ALPHA, History,
                                  ReadoutTransformer, Replay, restore, setup, update, warm)

SCREEN = "v1_add97f30_tf128h4ff512_freeze1000_u1001-1200_lr001wd1_b90-98_a25e-2to-9_s0"
CANDIDATES = tuple(.25/10**i for i in range(8))


@torch.no_grad()
def checkpoint(model, x, y, t):
    logits = model(x)
    loss = F.cross_entropy(logits.double(), y)
    if not torch.isfinite(loss).item():
        return dict(step=t, train=None, loss=None)
    return dict(step=t, train=(logits.argmax(1) == y).sum().item(), loss=loss.item())


def probe(source, data, states, alpha, eager=False):
    model = ReadoutTransformer(source)
    opt = restore(model, states)
    x, y = data[:2]
    history = History(model, len(x), opt, alpha)
    replay = Replay(lambda: update(model, x, y, opt, history))
    curve = [checkpoint(model, x, y, FREEZE)]
    for t in range(FREEZE+10, STOP+1, 10):
        if eager:
            for _ in range(10):
                update(model, x, y, opt, history)
        else:
            replay.advance(10)
        row = checkpoint(model, x, y, t)
        curve.append(row)
        if row["loss"] is None or eager:
            break
    if not eager and curve[-1]["step"] == STOP and curve[-1]["loss"] is not None:
        del replay
        history.release()
        tail = Replay(lambda: update(model, x, y, opt))
        tail.advance(DELAY)
        curve.append(checkpoint(model, x, y, STOP+DELAY))
    return dict(alpha=alpha, curve=curve)


def qualifies(row, size):
    last = row["curve"][-2:]
    return ([p["step"] for p in last] == [STOP, STOP+DELAY] and
            all(p["train"] is not None and 100*p["train"] >= 99*size for p in last))


def load(tag=""):
    record = json.loads((FOLDER/(SCREEN+tag+".json")).read_text())
    assert record["config"] == CONFIG and record["seed"] == 0
    attempts = record["attempts"]
    assert attempts and tuple(r["alpha"] for r in attempts) == CANDIDATES[:len(attempts)]
    assert all(not qualifies(r, record["size"]) for r in attempts[:-1])
    if qualifies(attempts[-1], record["size"]):
        return attempts[-1]["alpha"]
    assert len(attempts) == len(CANDIDATES)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("choose an alphanumeric tag")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER/(SCREEN+args.tag+".json")
    if path.exists():
        parser.error("choose a new tag")
    source, data = setup(0)
    states, _, _ = warm(source, data)
    record = dict(seed=0, config=CONFIG, size=len(data[0]), gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), started=datetime.now(timezone.utc).isoformat(),
                  eager=probe(source, data, states, ALPHA, eager=True), attempts=[])
    print("eager", record["eager"], flush=True)
    for alpha in CANDIDATES:
        row = probe(source, data, states, alpha)
        record["attempts"].append(row)
        print(alpha, row["curve"][-1], flush=True)
        if qualifies(row, record["size"]):
            break
    with path.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    print("selected", load(args.tag))


if __name__ == "__main__":
    main()
