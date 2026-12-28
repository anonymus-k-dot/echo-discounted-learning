"""Independent Plan 13 audit, accuracy guardrails and seed-level decisions."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "results" / "image_b1"
PREFIX = "v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_B1u41-160_201-400_SGD_LS0-8-20_e50_s2001-2008_r3"
FILES = {1000: "n1000_bs50_lr03_v89", 10000: "n10000_bs500_lr10_v96"}
TARGETS = {1000: (8900, 9000, 9100), 10000: (9600, 9700, 9750)}
SEEDS = tuple(range(2001, 2009))
GRID = ("B1early", "LS0", "LS20", "B1direct", "LS8", "SGD")
CONTROLS = ("SGD", "LS0", "LS8", "LS20")
START = {"B1early": 2, "B1direct": 10}
MATCH = {"B1early": "LS8", "B1direct": "LS20"}
VALIDATION = 1337344 * 10000


def crossing(rows, target):
    return next((i for i in range(3, 46)
                 if min(r["correct"] for r in rows[i-3:i]) >= target), None)


def audit(r, n):
    name, rows = r["name"], r["rows"]
    assert name in GRID and r["n"] == n and len(rows) == 50
    assert 0 <= r["final"] <= 10000
    assert r["echo_bytes"] == (n * 2059 * 4 if name in START else 0) < r["peak_bytes"]
    prev = 0
    for i, row in enumerate(rows, 1):
        k = max(0, min(i-2, 6)) if name == "B1early" else max(0, min(i-10, 10)) if name == "B1direct" else 0
        assert row["epoch"] == i and row["active"] == k
        assert prev < row["sec"] < math.inf and 0 <= row["correct"] <= 10000
        prev = row["sec"]
        assert row["ops"] == i*(3209216*n + VALIDATION) + k*15976*n
    target = TARGETS[n][0]
    hit = crossing(rows, target)
    assert hit == r["hit"] and (r["test"] is None) == (hit is None)
    assert hit is None or 0 <= r["test"] <= 10000
    assert r["good"] == bool(hit and min(rows[hit+4]["correct"], r["test"]) >= target)


def read(n, tag=""):
    data = {s: [{} for _ in range(3)] for s in SEEDS}
    path = ROOT / f"{PREFIX}{tag}_{FILES[n]}.jsonl"
    with path.open() as f:
        meta = json.loads(next(f))["meta"]
        assert meta["target"] == TARGETS[n][0] and meta["lr"] == (.03 if n == 1000 else .1)
        assert meta["n"] == n and meta["error"] < 1e-10 and meta["precision"] == "highest"
        assert (meta["momentum"], meta["alpha"], meta["wd"], meta["smoothing"]) == (.9, .25, .0005, .1)
        assert meta["dims"] == [784, 512, 512, 10]
        assert meta["schedules"] == dict(B1early=[2, 8], B1direct=[10, 20], LS0=[0, 0],
                                         LS8=[8, 8], LS20=[20, 20], SGD=[50, 50])
        trials = list(map(json.loads, f))
    if len(trials) != 144:
        raise ValueError(f"{n}: found {len(trials)} runs, expected 144")
    for j, r in enumerate(trials):
        rep, slot = divmod(j, 48)
        offset, pos = divmod(slot, 6)
        s = SEEDS[(3*rep+offset)%8]
        order = GRID if s % 2 else GRID[::-1]
        name = order[(s-2001+2*rep+pos)%6]
        assert (r["repeat"], r["seed"], r["name"]) == (rep+1, s, name)
        audit(r, n)
        data[s][rep][name] = r
    return data


def point(r, extra=0):
    if not r["good"]:
        return None
    row = r["rows"][r["hit"]-1+extra]
    return dict(hit=r["hit"], sec=row["sec"], ops=row["ops"],
                training=row["ops"]-row["epoch"]*VALIDATION, test=r["test"], final=r["final"])


def typical(values):
    good = [v for v in values if v is not None]
    if len(good) < 2:
        return None
    return {k: median(x[k] for x in good) for k in good[0]}


def pair(points, method, controls):
    eligible = [m for m in controls if points[m] is not None]
    best = min(eligible, key=lambda m: points[m]["sec"], default=None)
    x, y = points[method], points.get(best)
    valid = x is not None and y is not None
    out = dict(control=best, comparable=valid, affected=bool(x and x["hit"] > START[method]+1))
    for k in ("hit", "sec", "ops", "training"):
        out[k+"_ratio"] = x[k]/y[k] if valid else None
    for k in ("test", "final"):
        out[k+"_pp"] = (x[k]-y[k])/100 if valid else None
    out["accuracy"] = valid and min(out["test_pp"], out["final_pp"]) >= -.5
    out["faster"] = valid and x["sec"] < y["sec"]
    out["less"] = valid and x["ops"] < y["ops"]
    out["win"] = all(out[k] for k in ("affected", "accuracy", "faster", "less"))
    return out


def compare(rounds, method, controls=CONTROLS, extra=0):
    trials = [{m: point(r, extra) for m, r in grid.items()} for grid in rounds]
    points = {m: typical([p[m] for p in trials]) for m in GRID}
    seed = pair(points, method, controls)
    pairs = [pair(p, method, controls) for p in trials]
    count = sum(r["win"] for r in pairs)
    return dict(**seed, round_wins=count, seed_win=seed["win"] and count >= 2,
                points=points, pairs=pairs)


def med(seq, factor=1):
    xs = [v for v in seq if v is not None]
    return round(median(xs)*factor, 5) if xs else None


def fixed(rounds, m):
    return dict(final=median(g[m]["final"] for g in rounds),
                sec=median(g[m]["rows"][-1]["sec"] for g in rounds),
                ops=rounds[0][m]["rows"][-1]["ops"])


def window_ms(grid, method, early_or_direct):
    first = START[early_or_direct]
    end = 8 if first == 2 else 20
    rows = grid[method]["rows"]
    return (rows[end-1]["sec"]-rows[first-1]["sec"])*1000/(20*(end-first))


def timing_budget(data):
    """What common active cost would tie the fastest seed median at the same hits?"""
    print("Early B1: seed, observed ms, matched ms, break-even ms, lower median work")
    budgets = []
    for seed, rounds in data.items():
        c = compare(rounds, "B1early")
        if not c["comparable"]:
            continue
        successes = [g for g in rounds if g["B1early"]["good"]]
        if any(g["B1early"]["hit"] < 8 for g in successes):
            continue
        window = [window_ms(g, "B1early", "B1early") for g in successes]
        outside = [point(g["B1early"])["sec"] - ms*.120 for g, ms in zip(successes, window)]
        budget = (c["points"][c["control"]]["sec"] - median(outside))/.120
        matched = median(window_ms(g, "LS8", "B1early") for g in successes)
        print(seed, med(window), round(matched, 5), round(budget, 5), c["less"])
        budgets.append(budget)
    print("Median break-even ms", med(budgets))


def seed_record(n, s, rounds, m):
    c = compare(rounds, m)
    result = dict(n=n, seed=s, method=m, passes=sum(g[m]["good"] for g in rounds))
    result.update({k: v for k, v in c.items() if k not in ("points", "pairs")})
    for key, name in (("b1", m), ("baseline", c["control"])):
        p = c["points"].get(name)
        for k in ("hit", "sec", "ops", "test", "final"):
            result[key+"_"+k] = p[k] if p else None
    for i, p in enumerate(c["pairs"], 1):
        result.update({f"r{i}_{k}": v for k, v in p.items()})
    f = {k: fixed(rounds, k) for k in GRID}
    best = max(CONTROLS, key=lambda k: f[k]["final"])
    result.update(fixed_test=f[m]["final"], best_final_control=best,
                  b1_window_ms=median(window_ms(g, m, m) for g in rounds),
                  matched_window_ms=median(window_ms(g, MATCH[m], m) for g in rounds),
                  fixed_gap_pp=(f[m]["final"]-f[best]["final"])/100,
                  fixed_time_ratio=f[m]["sec"]/min(f[k]["sec"] for k in CONTROLS),
                  fixed_ops_ratio=f[m]["ops"]/f[best]["ops"],
                  matched_win=compare(rounds, m, (MATCH[m],))["seed_win"],
                  delayed_win=compare(rounds, m, extra=5)["seed_win"])
    return result


def summarize(n, data):
    print("\nMNIST", n)
    print("name good missed retention eligible epoch sec TFLOPs delayed% all_final% fixed_sec fixed_T peakMiB")
    for m in GRID:
        trials = [g[m] for rounds in data.values() for g in rounds]
        pts = [typical([point(g[m]) for g in d]) for d in data.values()]
        eligible = [p for p in pts if p]
        all_final = [fixed(d, m) for d in data.values()]
        print(m, sum(r["good"] for r in trials), sum(r["hit"] is None for r in trials),
              sum(not r["good"] and bool(r["hit"]) for r in trials), len(eligible),
              *[med([p[k] for p in eligible], scale) for k, scale in
                (("hit", 1), ("sec", 1), ("ops", 1e-12), ("test", .01))],
              med([p["final"] for p in all_final], .01), med([p["sec"] for p in all_final]),
              med([p["ops"] for p in all_final], 1e-12), med([r["peak_bytes"] for r in trials], 1/2**20))
    for m in START:
        print(m, "seed good hit control hit time_ratio ops_ratio test_pp final_pp wins seed_win")
        records = [seed_record(n, s, d, m) for s, d in data.items()]
        for r in records:
            print(r["seed"], r["passes"], r["b1_hit"], r["control"], r["baseline_hit"],
                  *[med([r[k]]) for k in ("sec_ratio", "ops_ratio", "test_pp", "final_pp")],
                  r["round_wins"], r["seed_win"])
        print("vs best final: median pp, within margin, time ratio vs fastest; arithmetic ratio",
              med([r["fixed_gap_pp"] for r in records]), sum(r["fixed_gap_pp"] >= -.5 for r in records),
              med([r["fixed_time_ratio"] for r in records]), med([r["fixed_ops_ratio"] for r in records]))
        print("Window ms B1/matched/ratio",
              med([r["b1_window_ms"] for r in records]), med([r["matched_window_ms"] for r in records]),
              med([r["b1_window_ms"]/r["matched_window_ms"] for r in records]))
        print("hit before effect", sum(bool(g[m]["hit"] and g[m]["hit"] <= START[m]+1)
                                       for d in data.values() for g in d))
        print("vs  round pairs/time/work/accuracy/win  seed pairs/wins by cohort  paired ratios and gaps")
        for label in ("best", "later", *CONTROLS):
            controls = CONTROLS if label in ("best", "later") else (label,)
            cs = [compare(d, m, controls, 5 if label == "later" else 0) for d in data.values()]
            pairs = [p for c in cs for p in c["pairs"]]
            print(label, *[sum(p[k] for p in pairs) for k in ("comparable", "faster", "less", "accuracy", "win")],
                  sum(c["comparable"] for c in cs), [sum(c["seed_win"] for c in group) for group in (cs[:4], cs[4:])],
                  *[med([c[k] for c in cs]) for k in
                    ("sec_ratio", "ops_ratio", "training_ratio", "test_pp", "final_pp")])
    timing_budget(data)
    for target in TARGETS[n][1:]:
        print("Validation-only diagnostic", target)
        for name in GRID:
            passed, seeds = [], []
            for s, rounds in data.items():
                count = 0
                for g in rounds:
                    rows = g[name]["rows"]
                    h = crossing(rows, target)
                    if h and rows[h+4]["correct"] >= target:
                        passed.append(rows[h-1])
                        count += 1
                if count >= 2:
                    seeds.append(s)
            print(name, len(passed), *[med([r[k] for r in passed]) for k in ("epoch", "sec")], seeds)


def plot(records, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    navy, teal, amber = "#16354b", "#00796e", "#b14a1a"
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.45), sharey=True)
    fig.subplots_adjust(left=.16, right=.97, bottom=.265, top=.72, wspace=.15)
    fig.text(.04, .91, "One-block EDL on handwritten digits", color=navy, weight="bold", fontsize=19)
    fig.text(.04, .836, "MNIST   /   8 seeds per size   /   3 timing rounds   /   lower ratios mean less cost",
             color=navy, fontsize=11)
    labels = ["1k   ·   early", "1k   ·   direct", "10k   ·   early", "10k   ·   direct"]
    axes[0].set_yticks(range(4), labels)
    axes[0].set_ylim(3.5, -.5)
    groups = [(n, m) for n in FILES for m in START]
    for ax, key, title in zip(axes, ("sec_ratio", "ops_ratio", "fixed_gap_pp"),
                              ("Time to target", "Modeled work to target", "Test gap at epoch 50")):
        ratio = key.endswith("ratio")
        ax.set_title(title, weight="bold", color=navy, fontsize=11, pad=12)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=navy, labelsize=10)
        ax.axvline(1 if ratio else -.5, color=navy, lw=1, ls="--")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
        if ratio:
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.axvline(0, color=navy, lw=.7, alpha=.4)
        for j, (n, m) in enumerate(groups):
            if j % 2 == 0:
                ax.axhspan(j-.5, j+.5, color="#eef4f6", zorder=-1)
            vals = []
            for r in records:
                if r["n"] != n or r["method"] != m or r[key] is None:
                    continue
                x = r[key]
                ok = x < 1 if ratio else x >= -.5
                vals.append(x)
                ax.scatter(x, j+.078*(r["seed"]-2004.5), color=teal if ok else amber,
                           s=29, alpha=.77, linewidths=0)
            if vals:
                ax.scatter(median(vals), j, s=70, color=navy, marker="D", edgecolors="white", zorder=4)
            else:
                ax.text(.5, j, "No eligible pairs", ha="center", va="center",
                        transform=ax.get_yaxis_transform(), color=navy, fontsize=9)
        ax.set_xlabel("vs. fastest eligible control" if ratio else "vs. best final control (pp)",
                      fontsize=9, color=navy, labelpad=8)
    items = [(teal, "o", "Meets panel criterion"), (amber, "o", "Misses panel criterion"),
             (navy, "D", "Median across seeds")]
    fig.legend(handles=[Line2D([], [], ls="", marker=k, color=c, label=l) for c, k, l in items],
               loc="center", bbox_to_anchor=(.5, .095), ncol=3, frameon=False, labelcolor=navy, fontsize=10)
    fig.text(.5, .028, "Each dot is one seed. Dashed lines mark cost parity and the 0.5 percentage point accuracy margin.",
             ha="center", fontsize=9, color=navy)
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=135)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="")
    ap.add_argument("--csv", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    if args.tag and not args.tag.isalnum():
        ap.error("use an alphanumeric tag")
    data = {n: read(n, args.tag) for n in FILES}
    for n, d in data.items():
        summarize(n, d)
    records = [seed_record(n, s, rounds, m) for n, d in data.items() for m in START for s, rounds in d.items()]
    base = ROOT / f"{PREFIX}{args.tag}_n1000-10000_bs50-500_lr03-10_v89-96"
    if args.csv:
        with base.with_suffix(".csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    if args.plot:
        plot(records, base.with_suffix(".png"))


if __name__ == "__main__":
    main()
