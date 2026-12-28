"""Audit and summarize Plan 12 without importing the trainer or requiring CUDA."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from analyze_factors import audit, CONTROLS

FOLDER = Path(__file__).resolve().parents[1] / "results" / "repeat"
PREFIX = "v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_analytic_B1_LS0-200-400_SGD2_s1001-1008_r5"
SEEDS = tuple(range(1001, 1009))
METHODS = ("B1", "LS0", "LS400", "SGD2", "LS200")
ROUNDS = range(1, 6)
FIELDS = ("sec", "modeled_G", "update")


def read(path):
    data = {s: {i: {} for i in ROUNDS} for s in SEEDS}
    with path.open() as f:
        meta = json.loads(next(f))["meta"]
        assert tuple(meta["seeds"]) == SEEDS and tuple(meta["methods"]) == METHODS
        assert meta["repeats"] == 5 and meta["trainer"] == "AnalyticTrial"
        assert meta["precision"] == "highest" and meta["plain_error"] < 2e-5
        assert max(meta["errors"].values()) < 2e-5
        assert meta["config"] == dict(p=97, frac=.2, alpha=.25, lr=1., wd=.02, mom=.9,
                                      ls_lr=2., ls_wd=.01, smoothing=.3, chunk="full", check=50, delay=200)
        rows = list(map(json.loads, f))
    if len(rows) != 200:
        raise ValueError(f"expected 200 runs, found {len(rows)}")
    for j, row in enumerate(rows):
        r, slot = divmod(j, 40)
        offset, pos = divmod(slot, 5)
        seed = SEEDS[(3*r + offset) % 8]
        assert (row["repeat"], row["seed"], row["position"]) == (r+1, seed, pos+1)
        name = row["name"]
        order = METHODS if seed % 2 else METHODS[::-1]
        assert name == order[(seed-1001 + 2*r + pos) % 5]
        assert name not in data[seed][r+1]
        audit(row, False)
        data[seed][r+1][name] = row
    for rounds in data.values():
        for name in METHODS:
            assert {grid[name]["position"] for grid in rounds.values()} == set(ROUNDS)
    return data


def typical(rounds, name, endpoint):
    passed = [grid[name][endpoint] for grid in rounds.values() if grid[name]["good"]]
    if len(passed) < 4:
        return None
    return {k: median(x[k] for x in passed) for k in FIELDS}


def beats(a, b):
    return a is not None and b is not None and a["sec"] < b["sec"] and a["modeled_G"] < b["modeled_G"]


def ratios(a, b):
    if a is None or b is None:
        return dict.fromkeys(FIELDS)
    return {k: a[k] / b[k] for k in FIELDS}


def compare(rounds, endpoint="hit", controls=CONTROLS):
    """Seed medians use reliable methods. Each round uses its own fastest pass."""
    med = {m: typical(rounds, m, endpoint) for m in ("B1", *controls)}
    eligible = [m for m in controls if med[m] is not None]
    best = min(eligible, key=lambda m: med[m]["sec"], default=None)
    least = min(eligible, key=lambda m: med[m]["modeled_G"], default=None)
    a, b = med["B1"], med.get(best)
    matched = []
    for i, grid in rounds.items():
        other = min((m for m in controls if grid[m]["good"]),
                    key=lambda m: grid[m][endpoint]["sec"], default=None)
        x = grid["B1"][endpoint] if grid["B1"]["good"] else None
        y = grid[other][endpoint] if other else None
        matched.append(dict(repeat=i, control=other, win=beats(x, y), **ratios(x, y)))
    count = sum(r["win"] for r in matched)
    win = beats(a, b) and count >= 3
    return dict(medians=med, best=best, least=least, ratios=ratios(a, b), matched=matched,
                median_win=beats(a, b), count=count, win=win,
                both_minima=win and a["modeled_G"] < med[least]["modeled_G"])


def seed_record(seed, rounds, endpoint):
    c = compare(rounds, endpoint)
    out = dict(seed=seed, endpoint=endpoint, fastest=c["best"], least_work=c["least"],
               round_wins=c["count"], seed_win=c["win"], beats_both_minima=c["both_minima"])
    for name, point in c["medians"].items():
        out[name+"_passes"] = sum(g[name]["good"] for g in rounds.values())
        for field in FIELDS:
            out[name+"_"+field] = point[field] if point else None
    out.update({"ratio_"+k: v for k, v in c["ratios"].items()})
    for item in c["matched"]:
        i = item["repeat"]
        out.update({f"r{i}_{k}": v for k, v in item.items() if k != "repeat"})
    return out


def describe(values, scale=1):
    values = [v * scale for v in values if v is not None]
    if not values:
        return "n/a"
    return "/".join(f"{v:.4f}" for v in (min(values), median(values), max(values)))


def summarize(data, endpoint):
    print("\nEndpoint", endpoint, "  Ranges are min/median/max")
    print("method passes/40 eligible/8 steps seconds TFLOPs (ranges of qualifying seed medians)")
    for name in METHODS:
        trials = [grid[name] for rounds in data.values() for grid in rounds.values()]
        points = [p for rounds in data.values() if (p := typical(rounds, name, endpoint))]
        print(name, sum(r["good"] for r in trials), len(points),
              *[describe([p[k] for p in points], scale)
                for k, scale in (("update", 1), ("sec", 1), ("modeled_G", .001))])
    print("seed B1_pass best least B1_steps control_steps B1_s control_s B1_T control_T round_wins decision")
    results = {s: compare(d, endpoint) for s, d in data.items()}
    for seed, c in results.items():
        a, b = c["medians"]["B1"], c["medians"].get(c["best"])
        print(seed, sum(g["B1"]["good"] for g in data[seed].values()), c["best"], c["least"],
              *[round(p[k] * scale, 4) if p else "-" for k, scale in
                (("update", 1), ("sec", 1), ("modeled_G", .001)) for p in (a, b)], c["count"], c["win"])
    cohorts = [sum(results[s]["win"] for s in SEEDS[j:j+4]) for j in (0, 4)]
    print("Cohorts", cohorts, "consistent", min(cohorts) >= 3,
          "beat both minima", sum(c["both_minima"] for c in results.values()))
    print("comparator eligible median_wins seed_wins round_wins comparable_rounds paired ratios sec/work/steps")
    for m in ("fastest", *CONTROLS):
        cs = list(results.values()) if m == "fastest" else [compare(d, endpoint, (m,)) for d in data.values()]
        print(m, sum(c["ratios"]["sec"] is not None for c in cs), sum(c["median_win"] for c in cs),
              sum(c["win"] for c in cs), sum(c["count"] for c in cs),
              sum(x["sec"] is not None for c in cs for x in c["matched"]),
              *[describe([c["ratios"][field] for c in cs]) for field in FIELDS])
    pairs = [x for c in results.values() for x in c["matched"] if x["sec"] is not None]
    print("Round time wins", sum(x["sec"] < 1 for x in pairs),
          "work wins", sum(x["modeled_G"] < 1 for x in pairs),
          "clean sweeps", sum(c["count"] == 5 for c in results.values()))
    print("Round B1 ratios time, work, steps, average seconds/update",
          *[describe([x[k] for x in pairs]) for k in FIELDS],
          describe([x["sec"]/x["update"] for x in pairs]))
    print("Round joint wins by repeat",
          [sum(x["win"] for x in pairs if x["repeat"] == i) for i in ROUNDS])
    margins = []
    for rounds in data.values():
        for grid in rounds.values():
            valid = [grid[m][endpoint] for m in CONTROLS if grid[m]["good"]]
            if valid and grid["B1"]["good"]:
                least = min(valid, key=lambda p: p["modeled_G"])
                b1 = grid["B1"][endpoint]
                margins.append((least["modeled_G"] - b1["modeled_G"], least["update"] - b1["update"]))
    print("Round wins vs least work", sum(w > 0 for w, _ in margins),
          "minimum update saving", min((n for _, n in margins), default=None))
    print("Seed ratios vs least modeled work",
          describe([c["medians"]["B1"]["modeled_G"] / c["medians"][c["least"]]["modeled_G"]
                    for c in results.values() if c["least"] and c["medians"]["B1"]]))
    print("Median comparator seconds, work, steps",
          *[describe([c["medians"][c["best"]][k] for c in results.values() if c["best"]]) for k in FIELDS])


def diagnostics(data):
    print("Method: missed cutoff, failed retention, delayed test % among passes, window ms across all runs")
    for m in METHODS:
        rows = [g[m] for d in data.values() for g in d.values()]
        print(m, sum(r["hit"] is None for r in rows),
              sum(r["hit"] is not None and not r["good"] for r in rows),
              describe([r["test"]/r["ntest"] for r in rows if r["good"]], 100),
              describe([r["window_ms"] for r in rows]))
    for s, d in data.items():
        print(s, "B1 time range", describe([g["B1"]["hit"]["sec"] for g in d.values() if g["B1"]["good"]]),
              "updates", [(g["B1"]["hit"] or g["B1"]["last"])["update"] for g in d.values()])
        for i, g in d.items():
            if not g["B1"]["good"]:
                r = g["B1"]
                print("B1 failed", s, i, bool(r["hit"]), r["last"]["val"], r["test"])


def plot(data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    navy, teal, amber, pale = "#16354b", "#00756b", "#af4912", "#eef4f6"
    results = [compare(d) for d in data.values()]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4), sharey=True)
    fig.subplots_adjust(left=.105, right=.875, bottom=.215, top=.765, wspace=.1)
    fig.text(.045, .92, "One-block EDL vs. conventional training", fontsize=19,
             color=navy, weight="bold")
    fig.text(.045, .86, "Modular addition   /   8 paired seeds   /   5 rounds each   /   lower is better",
             fontsize=11, color=navy)
    axes[0].set_yticks(range(len(data)), list(map(str, data)))
    axes[0].set_ylim(len(data)-.5, -.5)
    axes[0].text(-.12, 1.045, "Seed", transform=axes[0].transAxes,
                 ha="center", color=navy, weight="bold")
    axes[1].text(1.145, 1.045, "Joint wins", transform=axes[1].transAxes,
                 ha="center", color=navy, weight="bold")
    for ax, field, title in zip(axes, ("sec", "modeled_G"), ("Time to target", "Modeled arithmetic")):
        ax.set_title(title, weight="bold", color=navy, pad=12, fontsize=12)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, labelsize=10, colors=navy)
        ax.axvline(1, color=navy, lw=1, ls="--")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6))
        for j, c in enumerate(results):
            if j % 2 == 0:
                ax.axhspan(j-.5, j+.5, color=pale, zorder=-1)
            for r in c["matched"]:
                x = r[field]
                if x is not None:
                    ax.scatter(x, j + .12*(r["repeat"]-3), s=26, linewidths=0,
                               color=teal if x < 1 else amber, alpha=.7)
            ratio = c["ratios"][field]
            if ratio is not None:
                ax.scatter(ratio, j, color=navy, s=66, marker="D", zorder=4,
                           edgecolors="white", linewidths=.85)
            if field == "modeled_G":
                ax.text(1.145, j, f"{c['count']} / 5", transform=ax.get_yaxis_transform(),
                        ha="center", va="center", color=teal if c["win"] else amber, weight="bold")
        ax.set_xlim(0, max(1.12, ax.get_xlim()[1]))
    legend = [Line2D([], [], color=c, marker=m, label=label, ls="", markersize=7)
              for c, m, label in ((teal, "o", "Round below control"), (amber, "o", "Round at or above control"),
                                  (navy, "D", "Ratio of seed medians"))]
    fig.legend(handles=legend, frameon=False, loc="center", ncol=3, bbox_to_anchor=(.5, .11),
               labelcolor=navy, fontsize=10)
    fig.text(.5, .036, "100% = fastest qualifying control for the round or seed. A joint win needs both ratios below 100% in the same round.",
             color=navy, fontsize=9, ha="center")
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=135)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--csv", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("use an alphanumeric replay tag")
    base = FOLDER / (PREFIX + args.tag)
    data = read(base.with_suffix(".jsonl"))
    for endpoint in ("hit", "last"):
        summarize(data, endpoint)
    diagnostics(data)
    if args.csv:
        records = [seed_record(s, rounds, endpoint) for endpoint in ("hit", "last") for s, rounds in data.items()]
        with base.with_suffix(".csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    if args.plot:
        plot(data, base.with_suffix(".png"))


if __name__ == "__main__":
    main()
