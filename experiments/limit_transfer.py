"""Experiment 14. Evaluate the jointly stable limit and the adjacent stress condition."""
import json

import torch

from echo_limits import FOLDER, SEEDS, STEM, args_for, metadata, selection, target_norms, tf, window


def filename(cap, stress):
    higher = "none" if stress is None else f"{stress:g}"
    return STEM+f"_local-global-frozen_c{cap:g}_stress{higher}_v100_t30000_d500_s8301-4"


def finish(arm, model, opt, data):
    """Continue the conventional frozen recurrence with no per-example state."""
    x, y, _, vy, xt, yt = data
    assert arm["status"] == "stable" and arm["curve"][-1]["step"] == tf.STOP
    assert all(p["validation"]*100 < 99*len(vy) for p in arm["curve"])
    hit = test = failure = None
    streak = 0
    start = tf.stamp()
    replay = tf.Replay(lambda: tf.update(model, x, y, opt))
    for t in range(tf.STOP+tf.EVERY, tf.LIMIT+tf.DELAY+1, tf.EVERY):
        replay.advance(tf.EVERY)
        row = tf.read(model, data, t)
        if row is None:
            failure = t
            break
        arm["curve"].append(row)
        streak = streak+1 if row["validation"]*100 >= 99*len(vy) else 0
        if hit is None and streak == 3:
            hit = t
        if t % 10000 == 0:
            print(t, row["validation"], flush=True)
        if hit is not None and t == hit+tf.DELAY:
            with torch.no_grad():
                logits = model(xt)
                assert torch.isfinite(logits).all().item()
                test = (logits.argmax(1) == yt).sum().item()
            break
        if hit is None and t == tf.LIMIT:
            break
    arm.update(hit=hit, test=test, failure=failure, seconds=arm["seconds"]+(tf.stamp()-start))


def pair(source, data, prefix, cap, main):
    result = {}
    targets = None
    states = {}
    for name in ("adaptive", "global"):
        arm, model, opt = window(source, data, prefix, cap, targets, validation=main)
        result[name] = arm
        targets = target_norms(arm)
        print("main" if main else "stress", cap, name, arm["status"], len(arm["trace"]), flush=True)
        if main and arm["status"] == "stable":
            states[name] = (model, opt)
    if main:
        for name, (model, opt) in states.items():
            print("continuing", name, flush=True)
            finish(result[name], model, opt, data)
            print(name, result[name]["hit"], result[name]["test"], flush=True)
    return result


def run(seed, cap, stress):
    source, data = tf.setup(seed)
    prefix = tf.warm(source, data)
    print(seed, prefix[1][-1], flush=True)
    check = pair(source, data, prefix, stress, False) if stress is not None else None
    arms = {}
    if seed % 2 == 0:
        arms["frozen"], _ = tf.train(source, data, "frozen", prefix)
        print(seed, "frozen", arms["frozen"]["hit"], flush=True)
    arms.update(pair(source, data, prefix, cap, True))
    if seed % 2:
        arms["frozen"], _ = tf.train(source, data, "frozen", prefix)
        print(seed, "frozen", arms["frozen"]["hit"], flush=True)
    return dict(seed=seed, ntrain=len(data[1]), nval=len(data[3]), ntest=len(data[5]),
                prefix_seconds=prefix[2], stress=check, arms=arms)


def main():
    tag = args_for(__doc__)
    cap, stress = selection(tag)
    meta = dict(**metadata(), cap=cap, stress=stress, seeds=SEEDS)
    print(meta, flush=True)
    with (FOLDER/(filename(cap, stress)+tag+".jsonl")).open("x") as f:
        print(json.dumps(meta), file=f, flush=True)
        for seed in SEEDS:
            print(json.dumps(run(seed, cap, stress), allow_nan=False, separators=(",", ":")),
                  file=f, flush=True)


if __name__ == "__main__":
    main()
