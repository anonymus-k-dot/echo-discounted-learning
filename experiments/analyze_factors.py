"""Independent trajectory audit and matched-seed tests for Experiment 3."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "results" / "factors"
VERSION = "v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01"
DEV = "_B1-2-4-8-16_F4-8-16-32_dev_s{}.jsonl"
CONTROLS = ("LS0", "LS200", "LS400", "SGD2")
GRID = ("LS400", "B1", "F4", "B2", "F8", "B4", "F16", "B8", "F32", "B16", "EHO")


def audit(r, development):
    name, n, val = r["name"], 1881, 3764
    assert (r["ntrain"], r["nval"], r["ntest"], r["limit"]) == (n, val, val, 4000)
    start = dict(LS0=0, LS200=200, LS400=400, SGD2=0).get(name, 200)
    duration = 0 if name in CONTROLS else 200
    assert r["schedule"] == dict(start=start, length=duration, tail="sgd" if name == "SGD2" else "ls")
    weights = 180736
    if name == "EHO":
        size, product, vector = weights + 865, 7 * weights, 6982
    elif duration:
        rank = int(name[1:])
        size = 865 + 1377 * rank
        product = 5508 * rank
        vector = 1792 + (5*768 + 9*609 if name.startswith("B") else 2*768 + 8*609)
    else:
        size = product = vector = 0
    assert r["echo_bytes"] == 4 * n * size < r["peak_bytes"]
    hit, streak, prev = None, 0, 0
    for i, row in enumerate(r["rows"], 1):
        step = i * 50
        active = max(0, min(duration, step - start))
        assert (row["update"], row["edl"]) == (step, active)
        assert prev < row["sec"] < math.inf
        prev = row["sec"]
        assert 0 <= row["train"] <= n and 0 <= row["val"] <= val
        base = weights * (6 * n * step + 2 * i * (n+val))
        for key, cost in (("affine_G", product), ("modeled_G", product + vector)):
            assert abs(row[key]*1e9 - (base + active * n * cost)) < .01
        streak = streak + 1 if step >= start + duration and row["val"] >= .99*val else 0
        if streak >= 3 and hit is None:
            hit = row
    assert r["hit"] == hit and r["rows"][-1] == r["last"]
    assert r["last"]["update"] == (hit["update"] + 200 if hit else 4000)
    assert r["window_ms"] == 5 * (r["rows"][7]["sec"] - r["rows"][3]["sec"])
    assert (r["test"] is None) == development
    assert development or 0 <= r["test"] <= val
    delayed = hit is not None and r["last"]["val"] >= .99*val
    assert r["delayed"] == delayed
    assert r["good"] == (delayed and (development or r["test"] >= .99*val))


def load(path, seeds, names, development=False):
    data = {s: {} for s in seeds}
    with path.open() as f:
        meta = json.loads(next(f))["meta"]
        assert max(meta["errors"].values()) < 2e-5
        assert meta["precision"] == "highest"
        if "_analytic_s" in path.name:
            assert meta["plain_error"] < 2e-5
        for r in map(json.loads, f):
            audit(r, development)
            runs = data[r["seed"]]
            assert r["name"] not in runs
            runs[r["name"]] = r
    for seed, runs in data.items():
        i = 0 if development else 3*(seed-21) % len(names)
        assert tuple(runs) == names[i:] + names[:i]
    return data, meta


def retention(runs, name):
    if all(runs[k]["good"] for k in (name, "LS400", "EHO")):
        base = runs["LS400"]["hit"]["update"]
        diff = base - runs["EHO"]["hit"]["update"]
        if diff > 0:
            return (base - runs[name]["hit"]["update"]) / diff
    return None


def select(runs, family):
    choices = [k for k, r in runs.items() if k.startswith(family) and r["good"]]
    fast = [k for k in choices if runs[k]["window_ms"] < 6.63]
    kept = [k for k in fast if retention(runs, k) >= .8]
    strict = [k for k in kept if runs[k]["hit"]["modeled_G"] <= runs["EHO"]["hit"]["modeled_G"]]
    for tier, group in enumerate((strict, kept, fast, choices)):
        if group:
            key = lambda k: (runs[k]["hit"]["update"] if tier == 2 else 0, runs[k]["hit"]["sec"])
            return min(group, key=key), tier
    raise ValueError("No successful candidate")


def comparison(runs, name, endpoint="hit"):
    r = runs[name]
    valid = [k for k in CONTROLS if runs[k]["good"]]
    best = min(valid, key=lambda k: runs[k][endpoint]["sec"]) if valid else None
    ratio = retention(runs, name)
    fast = r["window_ms"] < 6.63
    kept = ratio is not None and ratio >= .8
    eligible = r["good"] and runs["EHO"]["good"]
    work = eligible and r[endpoint]["modeled_G"] <= runs["EHO"][endpoint]["modeled_G"]
    wins = []
    if r["good"]:
        for k in valid:
            a, b = r[endpoint], runs[k][endpoint]
            if a["sec"] < b["sec"] and a["modeled_G"] <= b["modeled_G"]:
                wins.append(k)
    return dict(ratio=ratio, fast=fast, kept=kept, work=work, best=best, wins=wins,
                core=fast and kept and work, win=best in wins,
                combined=fast and kept and work and best in wins)


def med(xs, scale=1):
    xs = [x for x in xs if x is not None]
    return round(median(xs)*scale, 4) if xs else "-"


def table(data):
    print("name passes updates seconds T_ops through_retention_s window_ms echo_MiB peak_MiB test_min%")
    for k in next(iter(data.values())):
        rows = [runs[k] for runs in data.values()]
        good = [r for r in rows if r["good"]]
        tests = [100*r["test"]/3764 for r in good if r["test"] is not None]
        print(k, len(good), med([r["hit"]["update"] for r in good]), med([r["hit"]["sec"] for r in good]),
              med([r["hit"]["modeled_G"] for r in good], .001), med([r["last"]["sec"] for r in good]),
              med([r["window_ms"] for r in rows]), round(rows[0]["echo_bytes"]/2**20, 3),
              med([r["peak_bytes"] for r in rows], 1/2**20), round(min(tests), 3) if tests else "-")


def summarize(data, name):
    print(name, "seed, window ms, savings %, no more work vs EHO, best control, wins, combined, later")
    for s, runs in data.items():
        c = comparison(runs, name)
        print(s, round(runs[name]["window_ms"], 3), med([c["ratio"]], 100), c["work"],
              c["best"], c["wins"], c["combined"], comparison(runs, name, "last")["combined"])
    for seeds in (range(21, 25), range(25, 29), range(21, 29)):
        cs = [comparison(data[s], name) for s in seeds]
        print(seeds, "savings %", med([c["ratio"] for c in cs], 100),
              {k: sum(c[k] for c in cs) for k in ("fast", "kept", "work", "core", "win", "combined")},
              "later", sum(comparison(data[s], name, "last")["combined"] for s in seeds))
    for k in (*CONTROLS, "best", "EHO"):
        ratios = []
        for runs in data.values():
            control = comparison(runs, name)["best"] if k == "best" else k
            if control and runs[name]["good"] and runs[control]["good"]:
                a, b = runs[name]["hit"], runs[control]["hit"]
                ratios.append([a[field]/b[field] for field in ("update", "sec", "modeled_G")])
        print("vs", k, len(ratios), "paired step, time, work", *[med(list(v)) for v in zip(*ratios)],
              "time+work wins", sum(t < 1 and w <= 1 for _, t, w in ratios))


def plot(data, block, fifo, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    navy, teal, gray, orange = "#193452", "#00796b", "#65778b", "#ba5a14"
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.1), sharey=True)
    fig.subplots_adjust(left=.145, right=.975, bottom=.24, top=.72, wspace=.2)
    fig.text(.045, .9, "Bounded echoes on modular addition", color=navy, weight="bold", fontsize=18)
    fig.text(.045, .825, "Updates 201–400   /   8 paired seeds   /   lower is better in each panel",
             color=navy, fontsize=11)
    names = [block, fifo, "EHO", "best"]
    labels = [f"Block ({block})", f"Recent ({fifo})", "Full EDL", "Fastest control"]
    axes[0].set_yticks(range(4), labels)
    axes[0].set_ylim(3.55, -.55)
    for i, (ax, field, title) in enumerate(zip(axes, ("window_ms", "sec", "modeled_G"),
            ("Active window · ms/update", "Time to target · s", "Modeled work · TFLOPs"))):
        ax.set_title(title, weight="bold", color=navy, fontsize=11, pad=14)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=navy, length=0, pad=6)
        ax.grid(axis="x", color="#eef1f5", linewidth=1)
        ax.set_axisbelow(True)
        for j, (name, color) in enumerate(zip(names, (teal, orange, gray, navy))):
            values = []
            for seed, runs in data.items():
                k = comparison(runs, block)["best"] if name == "best" else name
                if not k or not runs[k]["good"]:
                    continue
                r = runs[k]
                v = r[field] if i == 0 else r["hit"][field] / (1000 if i == 2 else 1)
                values.append(v)
                ax.scatter(v, j + .075*(seed-24.5), color=color, s=22, linewidths=0, alpha=.55)
            if values:
                m = median(values)
                ax.scatter(m, j, s=85, marker="D", color=color, edgecolors="white", zorder=4)
                ax.annotate(f"{m:.2f}", (m, j), xytext=(0, 15), ha="center", color=color,
                            weight="bold", fontsize=9, textcoords="offset points")
        ax.set_xlim(0, ax.get_xlim()[1]*1.04)
    axes[0].axvline(6.63, color=navy, ls="--", lw=1)
    axes[0].text(7.6, 3.4, "6.63 ms limit", color=navy, fontsize=9)
    fig.legend(handles=[Line2D([], [], color=navy, marker=m, ls="", label=l)
                        for m, l in (("o", "One passing seed"), ("D", "Median"))],
               frameon=False, ncol=2, bbox_to_anchor=(.5, .14), loc="center", labelcolor=navy)
    fig.text(.5, .035, "The control is chosen by elapsed time to target on each seed. Its window covers the same 200 updates.",
             color=navy, ha="center", fontsize=9)
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=135)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="")
    ap.add_argument("--dev", type=int, choices=range(5), default=1)
    ap.add_argument("--analytic", action="store_true")
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    if args.tag and not args.tag.isalnum():
        ap.error("use an alphanumeric replay tag")
    prefix = VERSION + args.tag
    for seed in range(args.dev+1):
        data, _ = load(ROOT / (prefix + DEV.format(seed)), [seed], GRID, True)
        print("Validation only", seed)
        table(data)
        if retention(data[seed], "EHO") is None:
            if seed == args.dev:
                if args.screen:
                    print("No valid anchor. No methods selected.")
                    return
                ap.error("Missing development anchor. Use the first eligible development seed.")
        elif seed < args.dev:
            ap.error(f"Seed {seed} already has valid anchors. Use --dev {seed}.")
    picks = dict(select(data[args.dev], fam) for fam in "BF")
    print("Picks by tier", picks)
    if args.screen:
        return
    block, fifo = picks
    grid = ("LS0", block, "LS400", "EHO", "LS200", fifo, "SGD2")
    prefix += f"_dev{args.dev}_{block}_{fifo}" + ("_analytic" if args.analytic else "")
    data = {}
    for s in (21, 25):
        rows, meta = load(ROOT / f"{prefix}_s{s}-{s+3}.jsonl", range(s, s+4), grid)
        assert meta["tiers"] == picks and meta["dev"] == args.dev
        data.update(rows)
    print(prefix)
    table(data)
    best = [r[comparison(r, block)["best"]] for r in data.values() if comparison(r, block)["best"]]
    print("Fastest control medians", {k: med([r["hit"][k] for r in best])
                                      for k in ("update", "sec", "modeled_G")})
    for s, runs in data.items():
        for k, r in runs.items():
            if not r["good"]:
                print("Failed", s, k, "hit", bool(r["hit"]), "last val/test", r["last"]["val"], r["test"])
    for name in picks:
        summarize(data, name)
    if args.plot:
        plot(data, block, fifo, ROOT / f"{prefix}_s21-28.png")


if __name__ == "__main__":
    main()
