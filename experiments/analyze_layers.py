"""Independently audit Plan 10 trajectories and summarize successful pairs."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

FOLDER = Path(__file__).resolve().parents[1] / "results" / "layers"
VERSION = "v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_grid"
MASKS = ("E", "H", "O", "EH", "EO", "HO", "EHO")
CONTROLS = ("LS0", "LS200", "LS400", "SGD2")
SIZES = {"E": 256, "H": 257 * 512, "O": 513 * 97}
DENSE = {"E": 0, "H": 256 * 512, "O": 512 * 97}
EXTRA = {"E": 1792, "H": 3584, "O": 1606}


def audit(r):
    name, mask = r["name"], r["mask"]
    assert name in MASKS + CONTROLS and mask == (name if name in MASKS else "")
    n, v = r["ntrain"], r["nval"]
    assert (n, v, r["ntest"], r["limit"]) == (1881, 3764, 3764, 4000)
    start = {"LS0": 0, "LS200": 200, "LS400": 400, "SGD2": 0}.get(name, 200)
    off = 400 if mask else start
    assert r["schedule"] == dict(start=start, length=off-start, tail="sgd" if name == "SGD2" else "ls")
    assert r["echo_bytes"] == 4 * n * sum(SIZES[m] for m in mask)
    assert r["peak_bytes"] > r["echo_bytes"]
    streak, hit, prev = 0, None, 0
    for i, row in enumerate(r["rows"], 1):
        step = i * 50
        active = min(200, max(0, step - 200)) if mask else 0
        assert (row["update"], row["edl"]) == (step, active)
        assert 0 <= row["train"] <= n and 0 <= row["val"] <= v
        assert prev < row["sec"] < math.inf
        prev = row["sec"]
        dense = sum(DENSE.values()) * (step * n * 6 + i * 2 * (n + v))
        dense += 7 * active * n * sum(DENSE[m] for m in mask)
        assert row["affine_G"] == dense / 1e9
        assert row["modeled_G"] == (dense + n * active * sum(EXTRA[m] for m in mask)) / 1e9
        streak = streak + 1 if step >= off and row["val"] >= .99 * v else 0
        if streak == 3 and hit is None:
            hit = row
    assert hit == r["hit"] and r["last"] == r["rows"][-1]
    assert r["last"]["update"] == (hit["update"] + 200 if hit else 4000)
    assert r["window_ms"] == 5 * (r["rows"][7]["sec"] - r["rows"][3]["sec"])
    delayed = hit is not None and r["last"]["val"] >= .99 * v
    assert 0 <= r["test"] <= v and delayed == r["delayed"]
    assert r["good"] == (delayed and r["test"] >= .99 * v)


def read(tag):
    data = {}
    for s in (13, 17):
        with (FOLDER / f"{VERSION}{tag}_s{s}-{s+3}.jsonl").open() as f:
            meta = json.loads(next(f))["meta"]
            assert max(meta["max_errors"].values()) < 2e-5
            assert meta["config"]["alpha"] == .25 and meta["precision"] == "highest"
            for line in f:
                row = json.loads(line)
                seed, name = row["seed"], row["name"]
                assert s <= seed <= s + 3
                assert name not in data.setdefault(seed, {})
                audit(row)
                data[seed][name] = row
    assert sorted(data) == list(range(13, 21))
    for runs in data.values():
        assert set(runs) == set(MASKS + CONTROLS)
    return data


def fraction(runs, mask):
    if all(runs[k]["good"] for k in (mask, "EHO", "LS400")):
        empty = runs["LS400"]["hit"]["update"]
        saving = empty - runs["EHO"]["hit"]["update"]
        if saving > 0:
            return (empty - runs[mask]["hit"]["update"]) / saving
    return None


def paired(runs, name, baseline, when):
    choices = CONTROLS if baseline == "best" else (baseline,)
    good = [runs[k][when] for k in choices if runs[k]["good"]]
    if not good or not runs[name]["good"]:
        return None
    base = min(good, key=lambda r: r["sec"])
    m = runs[name][when]
    return m["sec"] / base["sec"], m["modeled_G"] / base["modeled_G"]


def med(xs, scale=1):
    return round(median(xs) * scale, 3) if xs else "-"


def summary(data):
    print("\nSeeds", sorted(data))
    print("name passes updates seconds TFLOPs retained_s retained_T active_ms MiB test_min%")
    for name in CONTROLS + MASKS:
        all_rows = [runs[name] for runs in data.values()]
        rows = [r for r in all_rows if r["good"]]
        print(name, len(rows), med([r["hit"]["update"] for r in rows]),
              med([r["hit"]["sec"] for r in rows]), med([r["hit"]["modeled_G"] for r in rows], .001),
              med([r["last"]["sec"] for r in rows]), med([r["last"]["modeled_G"] for r in rows], .001),
              med([r["window_ms"] for r in all_rows]), round(all_rows[0]["echo_bytes"] / 2**20, 2),
              round(min(r["test"] for r in rows) * 100 / 3764, 2) if rows else "-")
    print("mask preserved/eligible median%   joint wins/pairs against", *CONTROLS,
          "best best_later   preserved+joint at target/later   median paired time,cost vs best")
    for mask in MASKS:
        shares = [fraction(r, mask) for r in data.values()]
        valid = [v for v in shares if v is not None]
        kept = [v is not None and v >= .8 for v in shares]
        out = [mask, f"{sum(kept)}/{len(valid)}", med(valid, 100)]
        combined = []
        for control in (*CONTROLS, "best", "best_later"):
            later = control == "best_later"
            pairs = [paired(r, mask, "best" if later else control, "last" if later else "hit")
                     for r in data.values()]
            joint = [p is not None and p[0] < 1 and p[1] <= 1 for p in pairs]
            out.append(f"{sum(joint)}/{sum(p is not None for p in pairs)}")
            if control.startswith("best"):
                combined.append(sum(a and b for a, b in zip(kept, joint)))
            if control == "best":
                ratios = [med([p[i] for p in pairs if p]) for i in range(2)]
        print(*out, *combined, *ratios)


def details(data):
    print("\nSteps per seed. Failed runs are marked with *.", *CONTROLS, *MASKS)
    for seed, runs in data.items():
        steps = [str((r["hit"] or r["last"])["update"]) + ("" if r["good"] else "*")
                 for r in (runs[k] for k in CONTROLS + MASKS)]
        print(seed, *steps)
    print("mask   preserved on   joint win on   allowance ms/update vs fastest control")
    for m in MASKS:
        keep, wins, budget = [], [], []
        for seed, runs in data.items():
            v = fraction(runs, m)
            if v is not None and v >= .8:
                keep.append(seed)
            p = paired(runs, m, "best", "hit")
            if p:
                if p[0] < 1 and p[1] <= 1:
                    wins.append(seed)
                r = runs[m]
                budget.append(r["window_ms"] + 5 * r["hit"]["sec"] * (1 / p[0] - 1))
        print(m, keep, wins, med(budget))
    print("Removed group, paired seeds, median added updates, slower in updates, median ms saved")
    for group in "EHO":
        reduced = "EHO".replace(group, "")
        pairs = [(r["EHO"], r[reduced]) for r in data.values() if r["EHO"]["good"] and r[reduced]["good"]]
        delta = [b["hit"]["update"] - a["hit"]["update"] for a, b in pairs]
        print(group, len(pairs), med(delta), sum(d > 0 for d in delta),
              med([a["window_ms"] - b["window_ms"] for a, b in pairs]))
    print("seed, fastest control, seconds, EHO seconds, EHO ms per update, break-even ms")
    for seed, runs in data.items():
        passed = [k for k in CONTROLS if runs[k]["good"]]
        if not passed or not runs["EHO"]["good"]:
            continue
        best = min(passed, key=lambda k: runs[k]["hit"]["sec"])
        seconds = runs[best]["hit"]["sec"]
        full = runs["EHO"]
        t = full["hit"]["sec"]
        print(seed, best, round(seconds, 3), round(t, 3), round(full["window_ms"], 3),
              round(full["window_ms"] + 5 * (seconds - t), 3))
    print("Failures: seed, method, hit, final validation %, final test %")
    for seed, runs in data.items():
        for r in runs.values():
            if not r["good"]:
                print(seed, r["name"], r["hit"]["update"] if r["hit"] else "-",
                      round(100 * r["last"]["val"] / r["nval"], 3),
                      round(100 * r["test"] / r["ntest"], 3))


def plot(data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(12, 5.7), sharey=True)
    fig.subplots_adjust(left=.18, right=.975, top=.74, bottom=.185, wspace=.14)
    navy, teal, amber = "#18334a", "#00796f", "#ad5417"
    fig.text(.055, .91, "Which layers need an echo?", weight="bold", fontsize=19, color=navy)
    fig.text(.055, .851, "Modular addition   /   EDL on updates 201–400   /   8 paired seeds",
             color=navy, fontsize=11)
    labels = ("Embedding", "Hidden", "Output", "Embedding + hidden", "Embedding + output",
              "Hidden + output", "All three")
    axes[0].set_yticks(range(7), labels, color=navy)
    axes[0].set_ylim(6.6, -.6)
    for col, (ax, title) in enumerate(zip(axes, ("Step savings retained", "Elapsed time", "Modeled arithmetic"))):
        threshold = .8 if col == 0 else 1
        ax.set_title(title, fontsize=11, pad=12, color=navy, weight="bold")
        ax.axvline(threshold, ls="--", lw=1, color=navy, alpha=.6)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=navy, labelsize=9)
        for i, mask in enumerate(MASKS):
            if i % 2 == 0:
                ax.axhspan(i-.5, i+.5, color="#f1f5f7", zorder=-1)
            vals = []
            for seed, runs in data.items():
                pair = paired(runs, mask, "best", "hit")
                value = fraction(runs, mask) if col == 0 else (pair[col-1] if pair else None)
                if value is None:
                    continue
                vals.append(value)
                ax.scatter(value, i + (seed - 16.5)*.076, s=20, alpha=.55, color=navy, linewidths=0)
            if vals:
                mid = median(vals)
                ok = mid >= .8 if col == 0 else (mid < 1 if col == 1 else mid <= 1)
                ax.scatter(mid, i, marker="D", s=65, color=teal if ok else amber,
                           edgecolors="white", zorder=4)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0) if col == 0
                                     else matplotlib.ticker.StrMethodFormatter("{x:g}×"))
        ax.set_xlabel("vs. matched switch  ·  ≥80%" if col == 0 else "vs. fastest control  ·  lower is better",
                      fontsize=9, color=navy, labelpad=9)
    markers = [Line2D([], [], marker=shape, color=c, ls="", label=label)
               for shape, c, label in [("o", navy, "Eligible seed"), ("D", teal, "Median meets threshold"),
                                       ("D", amber, "Median misses threshold")]]
    fig.legend(handles=markers, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=navy)
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("use an alphanumeric replay tag")
    data = read(args.tag)
    for first in (13, 17):
        summary({s: data[s] for s in range(first, first + 4)})
    summary(data)
    details(data)
    if args.plot:
        plot(data, FOLDER / f"{VERSION}{args.tag}_s13-20.png")
