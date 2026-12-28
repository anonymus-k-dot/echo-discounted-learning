"""Validate and compare the Plan 9 JSONL files. Matplotlib is optional."""
import argparse
import math
from statistics import median

from window_grok import (CONTROLS, DELAYED, DURATIONS, EXTRA, ROOT, STARTS, TAILS, VERSION,
                         confirmation_grid, label, read, schedule, select)


def validate(r, confirm):
    start, length = r["schedule"]["start"], r["schedule"]["length"]
    assert (r["ntrain"], r["nval"], r["ntest"]) == (1881, 3764, 3764)
    assert r["name"] == label(r["schedule"])
    assert (r["test"] is not None) == confirm
    assert r["last"] == r["rows"][-1]
    cutoff = math.ceil(.99 * r["nval"])
    off = start + length if length is not None else 0
    first, streak, prev = None, 0, 0
    for j, q in enumerate(r["rows"], 1):
        n = j * 50
        k = n if length is None else min(length, max(n - start, 0))
        assert q["update"] == n and q["edl"] == k
        ops = 512 * (256 + 97) * ((6*n + 7*k) * 1881 + 2*j*(1881 + 3764))
        assert math.isclose(q["affine_G"] * 1e9, ops)
        assert q["sec"] > prev
        prev = q["sec"]
        assert 0 <= q["val"] <= r["nval"] and 0 <= q["train"] <= r["ntrain"]
        streak = streak + 1 if n >= off and q["val"] >= cutoff else 0
        if streak == 3 and first is None:
            first = q
    assert first == r["hit"]
    assert n == (first["update"] + 200 if first else r["limit"])
    assert r["delayed"] == (first is not None and q["val"] >= cutoff)
    assert r["good"] == (r["delayed"] and (not confirm or r["test"] >= cutoff))


def table(rows, seeds, expected):
    index = {}
    for r in rows:
        validate(r, seeds != [0])
        key = r["name"], r["seed"]
        if key in index:
            raise ValueError(f"Duplicate run {key}")
        index[key] = r
    if set(index) != {(label(s), seed) for s in expected for seed in seeds}:
        raise ValueError("Missing or unexpected run. Finish all stages before summarizing.")
    return {label(s): [index[label(s), seed] for seed in seeds] for s in expected}


def data(tag):
    base = ROOT / "results" / "windows" / (VERSION + tag)
    dev = read(base.with_name(base.name + "_screen_s0.jsonl"))
    raw = read(base.with_name(base.name + "_confirm_s5-8.jsonl"))
    grid = list(CONTROLS) + [schedule(a, k, t) for a in STARTS for k in DURATIONS for t in TAILS]
    confirmed = table(raw, [5, 6, 7, 8], confirmation_grid(dev))
    extra = base.with_name(base.name + "_extra_s5-8.jsonl")
    if extra.exists():
        for key, group in table(read(extra), [5, 6, 7, 8], EXTRA).items():
            confirmed.setdefault(key, group)
    return table(dev, [0], grid), confirmed, [label(s) for s in select(dev)]


def fmt(x):
    return "-" if x is None else f"{x:.3f}"


def compare(group, ref, endpoint):
    assert [r["seed"] for r in group] == [r["seed"] for r in ref]
    pairs = [(a[endpoint], b[endpoint]) for a, b in zip(group, ref, strict=True)
             if a["good"] and b["good"]]
    wins = sum(a["sec"] < b["sec"] and a["affine_G"] < b["affine_G"] for a, b in pairs)
    ratios = [median(a[k] / b[k] for a, b in pairs) if pairs else None
              for k in ("update", "sec", "affine_G")]
    earlier = sum(a["update"] < b["update"] for a, b in pairs)
    return (f"{wins}/{len(group)} joint wins, {earlier} earlier in updates, {len(pairs)} pairs, "
            "median ratios (updates, seconds, arithmetic) " + " ".join(map(fmt, ratios)))


def time_budget(rows, baseline):
    """Hold all non-EDL intervals fixed and match the same seed's LS time."""
    observed, allowed = [], []
    for r, b in zip(rows, baseline, strict=True):
        if not r["good"]:
            continue
        checkpoints = {v["update"]: v["sec"] for v in r["rows"]}
        elapsed = checkpoints[400] - checkpoints[200]
        observed.append(elapsed * 1000 / 200)
        remaining = r["hit"]["sec"] - elapsed
        cap = (b["hit"]["sec"] - remaining) * 1000 / 200 if b["good"] else None
        if cap is not None:
            allowed.append(cap)
        print("  seed", r["seed"], "window s", fmt(elapsed), "rest s", fmt(remaining),
              "break-even ms/update vs LS", fmt(cap))
    if observed:
        print("  median window ms/update", fmt(median(observed)))
    if allowed:
        print("  median allowable ms/update on matched successes", fmt(median(allowed)))


def summarize(dev, runs, picks):
    for tail in TAILS:
        print(tail, "durations", DURATIONS)
        for start in STARTS:
            rows = [dev[label(schedule(start, d, tail))][0] for d in DURATIONS]
            print(start, [r["hit"]["update"] if r["good"] else None for r in rows])
    print("Primary selections", picks)
    summarize_runs(runs)


def summarize_runs(runs):
    print("Medians among successful seeds. Times in seconds, affine work in TFLOP.")
    for name, rows in runs.items():
        ok = [r for r in rows if r["good"]]
        values = [median(r[end][k] for r in ok) / (1000 if k == "affine_G" else 1)
                  for end in ("hit", "last") for k in ("update", "sec", "affine_G")] if ok else []
        print(name, len(ok), "passed", [r["hit"] and r["hit"]["update"] for r in rows],
              "test %", [round(100*r["test"]/r["ntest"], 3) for r in rows], *map(fmt, values))
        if not ok:
            continue
        spec = rows[0]["schedule"]
        refs = ["continuous", "s0_d0_ls"]
        if spec["tail"] == "ls" and spec["length"]:
            refs.append(label(schedule(spec["start"] + spec["length"], 0, "ls")))
        if name == "s200_d200_ls":
            refs.append("s0_d200_ls")
        for ref in refs:
            if ref != name and ref in runs:
                for end in ("hit", "last"):
                    print(" ", ref, end, compare(rows, runs[ref], end))
        retained = [(b["hit"]["update"] - a["hit"]["update"]) /
                    (b["hit"]["update"] - c["hit"]["update"])
                    for a, b, c in zip(rows, runs["s0_d0_ls"], runs["continuous"])
                    if a["good"] and b["good"] and c["good"] and
                    b["hit"]["update"] > c["hit"]["update"]]
        if retained:
            print("  retained step advantage", fmt(median(retained)))
        if name == "s200_d200_ls":
            time_budget(rows, runs["s0_d0_ls"])


def plot(dev, runs, picks, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    navy, teal, blue, light = "#162f46", "#00796c", "#2862a2", "#eaf0f4"
    fig = plt.figure(figsize=(12, 9.2))
    fig.text(.05, .94, "When can EDL switch off?", fontsize=22, weight="bold", color=navy)
    fig.text(.05, .895, "Addition mod 97   /   20% training pairs   /   99% validation accuracy for three checks",
             color=navy, fontsize=12)
    fig.text(.05, .825, "A    Updates to target with a label-smoothed finish", color=navy,
             fontsize=14, weight="bold")
    ax = fig.add_axes([.21, .59, .74, .18])
    ax.set(xlim=(0, 7), ylim=(3, 0))
    ax.axis("off")
    for j, d in enumerate(DURATIONS):
        ax.text(j+.5, -.25, f"{d} EDL", color=navy, ha="center", fontsize=10)
        for i, s in enumerate(STARTS):
            r = dev[label(schedule(s, d, "ls"))][0]
            n = r["hit"]["update"] if r["good"] else None
            shade = plt.cm.BuGn(.28 + .57*(1600-n)/900) if n else light
            ax.add_patch(Rectangle((j+.025, i+.04), .95, .92, color=shade))
            ax.text(j+.5, i+.5, f"{n:,}" if n else "—", va="center", ha="center",
                    color="white" if n and n <= 1000 else navy, weight="bold")
            if j == 0:
                ax.text(-.15, i+.5, f"Start after {s}", ha="right", va="center", color=navy)
    fig.text(.05, .535, "Development seed 0. A dash means no sustained crossing by 1,600 updates. "
             "All 21 plain-SGD finishes missed.", fontsize=10, color=navy)
    fig.text(.05, .46, "B    Independent replays on seeds 5–8", fontsize=14, weight="bold", color=navy)
    choice = runs[picks[1]][0]["schedule"]
    names = ["continuous", picks[1]]
    labels = ["Continuous EDL", f"{choice['length']} EDL then LS"]
    colors = [navy, teal]
    if choice["start"] == 0:
        names.append(label(schedule(200, choice["length"], "ls")))
        labels.append(f"Delay 200, EDL {choice['length']}, LS")
        colors.append("#00625e")
    else:
        labels[1] = f"Delay {choice['start']}, EDL {choice['length']}, LS"
    names.append("s0_d0_ls")
    labels.append("LS throughout")
    colors.append(blue)
    for j, (key, title) in enumerate([("update", "Updates"), ("sec", "Elapsed seconds"),
                                      ("affine_G", "Modeled TFLOPs")]):
        ax = fig.add_axes([.225 + .259*j, .16, .212, .24])
        ax.set_title(title, loc="left", color=navy, weight="bold", fontsize=11)
        values = [[r["hit"][key] / (1000 if key == "affine_G" else 1)
                   for r in runs[n] if r["good"]] for n in names]
        top = max(v for series in values for v in series)
        ax.set(xlim=(0, top*1.31), ylim=(len(names)-.4, -.6))
        ax.axis("off")
        for i, (series, color) in enumerate(zip(values, colors)):
            if j == 0:
                ax.text(-.08*top, i, labels[i], ha="right", va="center", fontsize=11, color=navy)
            if series:
                x = median(series)
                ax.barh(i, x, height=.49, color=color)
                caption = f"{x:,.0f}" if key == "update" else f"{x:.2f}"
                ax.text(x+.04*top, i, caption, ha="left", va="center", color=navy, weight="bold")
    counts = ", ".join(f"{sum(r['good'] for r in runs[n])}/4" for n in names)
    fig.text(.05, .105, f"Medians at the third check. Successful runs in row order were {counts}. "
             "LS denotes SGD with label smoothing.", fontsize=9.7, color=navy)
    fig.text(.05, .07, "Success also required ≥99% validation and test accuracy 200 updates later. "
             "Time includes evaluation. Arithmetic counts dense layers.", fontsize=9.7, color=navy)
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--delayed", action="store_true", help="only check the independent timing replication")
    parser.add_argument("--pooled", action="store_true", help="describe shared schedules across both cohorts")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("use an alphanumeric tag")
    if args.delayed or args.pooled:
        if args.plot or (args.delayed and args.pooled):
            parser.error("choose only one of --delayed, --pooled or --plot")
        path = ROOT / "results/windows" / (VERSION + args.tag + "_delayed_s9-12.jsonl")
        replication = table(read(path), [9, 10, 11, 12], DELAYED)
        if args.pooled:
            first = data(args.tag)[1]
            summarize_runs({k: first[k] + group for k, group in replication.items() if k in first})
        else:
            summarize_runs(replication)
    else:
        evidence = data(args.tag)
        summarize(*evidence)
        if args.plot:
            plot(*evidence, ROOT / "results/windows" / (VERSION + args.tag + "_comparison.png"))
