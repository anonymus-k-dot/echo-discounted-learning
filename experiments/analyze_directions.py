"""Plan 17. Check the magnitude replays and score paired learning outcomes."""
import argparse
import csv
import json
from math import hypot, isfinite
from statistics import median

from analyze_components import audit, milestone, retained
from direction_controls import ARMS, FIELDS, GRID, OFFSET, PREFIX, ROOT, SEEDS

Q = "perpendicular"
CONTROLS = ("control", "random", "matched")


def audit_norms(name, trace):
    n, start, stop, *_ = GRID[name]
    warm = 20 if n else 1
    assert tuple(trace) == FIELDS
    assert all(len(x) == stop-start and all(map(isfinite, x)) for x in trace.values())
    errors = []
    for i, (g, q, total, cq, r, cr, m, cm) in enumerate(zip(*trace.values(), strict=True)):
        assert min(g, total, m) > 0
        if i < warm:
            assert q == r == 0 and g == total
        else:
            assert min(q, r) > 0
        errors.append((abs(cq), abs(cr), abs(1-cm), abs(r/q-1) if q else 0,
                       abs(m/total-1), abs(hypot(g, q)/total-1)))
    worst = tuple(map(max, zip(*errors)))
    assert max(worst) < 1e-5, (name, worst)
    return worst


def load(tag=""):
    with (ROOT / (PREFIX+tag+".jsonl")).open() as f:
        meta = json.loads(next(f))
        assert meta["grid"] == {k: list(v) for k, v in GRID.items()}
        assert meta["seeds"] == {k: list(v) for k, v in SEEDS.items()}
        assert tuple(meta["arms"]) == ARMS and meta["random_offset"] == OFFSET
        assert meta["deterministic"] and meta["precision"] == "highest"
        data = [json.loads(line) for line in f]
    assert [(r["name"], r["seed"]) for r in data] == [
        (name, seed) for name, seeds in SEEDS.items() for seed in seeds]
    errors = []
    for r in data:
        audit(r, ARMS)
        errors.append(audit_norms(r["name"], r["norms"]))
    print("Max |cos Q|, |cos R|, |1-cos M|, relative R, M and Pythagorean errors",
          *map(max, zip(*errors)))
    return data


def win(q, other, ntest):
    return (q["retained"] and not other["failure"]
            and (other["hit"] is None or q["hit"] < other["hit"])
            and 200*(other["final"] - q["final"]) <= ntest)


def summarize(r, target=None):
    name = r["name"]
    _, _, _, every, _, primary = GRID[name]
    row = dict(name=name, seed=r["seed"], target=target or primary)
    info = {}
    for arm, a in r["arms"].items():
        hit, keep = (milestone(r, a, target) if target is not None else
                     (a["hit"], retained(r, a)))
        info[arm] = dict(hit=hit, retained=keep, final=a["final"], failure=a["failure"])
    q = info[Q]
    # A hit before the first repeated example cannot be affected by the intervention.
    n, start, *_ = GRID[name]
    row["hit_before_correction"] = int(q["hit"] is not None and q["hit"] <= start+(20 if n else 1))
    row["joint_win"] = int(all(win(q, info[k], r["ntest"]) for k in CONTROLS))
    trace = r["norms"]
    row["median_q_over_g"] = median(qnorm/g for qnorm, g in zip(trace["q"], trace["g"])
                                    if qnorm > 0)
    for arm, a in r["arms"].items():
        p = info[arm]
        dt = p["hit"]-q["hit"] if p["hit"] and q["hit"] else None
        acc = a["curve"][1000//every]["score"]/r["nscore"] if len(a["curve"]) > 1000//every else None
        values = dict(hit=p["hit"], retained=int(p["retained"]), failure=p["failure"],
                      score1000=acc, delayed=a["delayed"]/r["ntest"] if target is None
                      and a["delayed"] is not None else None,
                      final=p["final"]/r["ntest"] if p["final"] is not None else None)
        if arm != Q:
            values.update(q_saved=dt, q_win=int(win(q, p, r["ntest"])))
        row.update({arm+"_"+key: val for key, val in values.items()})
    return row


def report(rows):
    for name, target in dict.fromkeys((r["name"], r["target"]) for r in rows):
        group = [r for r in rows if (r["name"], r["target"]) == (name, target)]
        count = sum(r["joint_win"] for r in group)
        print(name, target, "joint", count, "/", len(group), "passed", 4*count >= 3*len(group),
              "median Q/g", round(median(r["median_q_over_g"] for r in group), 5),
              "already hit before correction", sum(r["hit_before_correction"] for r in group))
        for arm in ARMS:
            def values(key):
                return [r[arm+"_"+key] for r in group if r[arm+"_"+key] is not None]
            print(arm, "hits", len(values("hit")), "retained", sum(values("retained")),
                  "failures", len(values("failure")), "medians",
                  {k: round(median(values(k)), 6) for k in ("hit", "score1000", "delayed", "final")
                   if values(k)})
            if arm != Q:
                savings = values("q_saved")
                fractions = [r[arm+"_q_saved"]/r[arm+"_hit"] for r in group
                             if r[arm+"_q_saved"] is not None]
                print("  Q wins", sum(values("q_win")), "common hits earlier/tie/later",
                      sum(s > 0 for s in savings), savings.count(0), sum(s < 0 for s in savings),
                      "median Q saving", median(savings) if savings else None,
                      "median %", round(100*median(fractions), 2) if fractions else None)


def plot(data, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    group = [r for r in data if r["name"] == "add"]
    steps = [p["step"] for p in group[0]["arms"]["control"]["curve"]]
    ink = "#192D45"
    colors = ("#516277", "#1667BE", "#007D64", "#C75122", "#8B4BB0")
    labels = ("Conventional", "One-block EDL", "Perpendicular EDL", "Random perpendicular",
              "Matched gradient")
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.9))
    fig.subplots_adjust(top=.68, bottom=.205, left=.065, right=.97, wspace=.24)
    fig.text(.06, .91, "Does the direction of the correction matter?", fontsize=21,
             color=ink, weight="bold")
    fig.text(.06, .852, "Modular addition   /   16 paired seeds   /   Shading marks the intervention at updates 201–400",
             color=ink, fontsize=11)
    for arm, color, label, style in zip(ARMS, colors, labels, ("-", "-", "-", "--", ":"),
                                        strict=True):
        scores = [median(r["arms"][arm]["curve"][i]["score"]/r["nscore"] for r in group)
                  for i in range(len(steps))]
        hits = [r["arms"][arm]["hit"] for r in group]
        cumulative = [sum(h is not None and h <= t for h in hits) for t in steps]
        left.plot(steps, scores, color=color, linestyle=style, label=label, lw=2.5)
        right.step(steps, cumulative, color=color, linestyle=style, where="post", lw=2.5)
    fig.legend(*left.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .788),
               ncol=5, frameon=False, fontsize=10.5, labelcolor=ink)
    left.set_ylim(-.03, 1.035)
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.set_ylim(-.45, 16.6)
    right.set_yticks(range(0, 17, 4))
    for ax, title in zip((left, right), ("Median scoring accuracy", "Seeds reaching the 99% target")):
        ax.set_title(title, loc="left", color=ink, weight="bold", pad=11)
        ax.axvspan(200, 400, color="#F4EADC", zorder=0)
        ax.set_xlim(0, 4000)
        ax.set_xticks(range(0, 4001, 1000))
        ax.set_xlabel("Optimizer updates", color=ink, labelpad=7)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DEE5EC", lw=.85)
        ax.tick_params(length=0, pad=6, colors=ink)
    fig.text(.06, .053, "A seed counts at its third consecutive check at or above 99%. "
             "The separate retention test comes 200 updates later.", color=ink, fontsize=10.5)
    with path.open("xb") as f:
        fig.savefig(f, dpi=140, format="png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--csv", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("use an alphanumeric tag")
    data = load(args.tag)
    rows = [summarize(r) for r in data]
    rows.extend(summarize(r, t) for t in (.90, .95) for r in data if r["name"] == "add")
    report(rows)
    if args.csv:
        with (ROOT / (PREFIX+args.tag+".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.plot:
        plot(data, ROOT / (PREFIX+args.tag+".png"))


if __name__ == "__main__":
    main()
