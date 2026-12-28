"""Audit and summarize Plan 15 without rerunning training or using any test labels."""
import argparse
import csv
import json
from math import isclose, isfinite
from statistics import mean, median

from gradient_alignment import ROOT, PREFIX, GRID, SEEDS, PROBE, CHECK


def audit(r):
    n, start, stop, every, limit, _ = GRID[r["name"]]
    assert r["ntrain"] == (n or 1881)
    assert r["nscore"] == r["nprobe"] == (5000 if n else 1882)
    assert [p["step"] for p in r["probes"]] == list(range(start+1, stop+1))
    for p in r["probes"]:
        warm = p["step"] <= start+(20 if n else 1)
        assert (p["cos"] is None) == warm
        assert all(isfinite(p[k]) for k in PROBE if k != "cos" or not warm)
        assert (p["delta_norm"] == 0) == warm
        assert not warm or (p["realized"] == p["predicted"] == 0)
        assert isclose(p["realized"], p["edl_gain"]-p["plain_gain"], abs_tol=1e-12)
        if not warm:
            lr = {0: 1., 1000: .03, 10000: .1}[n]
            expected = lr*p["cos"]*p["val_norm"]*p["delta_norm"]
            assert isclose(p["predicted"], expected, rel_tol=1e-5, abs_tol=1e-11)
    for key in ("b1", "control"):
        assert [p["step"] for p in r[key]] == list(range(0, limit+1, every))
        for p in r[key]:
            assert all(isfinite(p[k]) for k in CHECK)
            assert 0 <= p["score_acc"] <= 1 and 0 <= p["train_acc"] <= 1
    prefix = start//every+1
    assert r["b1"][:prefix] == r["control"][:prefix]


def load(tag=""):
    with (ROOT / (PREFIX+tag+".jsonl")).open() as f:
        meta = json.loads(next(f))
        assert meta["grid"] == {k: list(v) for k, v in GRID.items()}
        assert meta["seeds"] == list(SEEDS)
        data = [json.loads(line) for line in f]
    assert [(r["name"], r["seed"]) for r in data] == [(k, s) for k in GRID for s in SEEDS]
    for r in data:
        audit(r)
    return data


def hit(curve, threshold):
    streak = 0
    for row in curve:
        if row["step"] == 0:
            continue
        streak = streak+1 if row["score_acc"] >= threshold else 0
        if streak == 3:
            return row["step"]
    return None


def parallel(p):
    # ||g+d||/||g|| follows from projecting g+d onto h two ways.
    # Avoid a nearly zero divisor in reconstructing cos(g,d) from FP32 data.
    ratio = p["rel_norm"]
    if abs(p["edl_cos"])*ratio < 1e-4:
        return None
    length = (p["plain_cos"] + ratio*p["cos"])/p["edl_cos"]
    gd = (length**2-1-ratio**2)/(2*ratio)
    assert length > 0 and abs(gd) <= 1.001
    return gd*p["plain_cos"]


def parts(r):
    valid = [row for row in r["probes"] if row["cos"] is not None]
    for i in range(4):
        yield valid[i*len(valid)//4:(i+1)*len(valid)//4]


def summarize(r):
    _, start, stop, every, _, threshold = GRID[r["name"]]
    p = [v for v in r["probes"] if v["cos"] is not None]
    out = dict(name=r["name"], seed=r["seed"], updates=len(p))
    out.update({k: mean(v[k] for v in p) for k in PROBE})
    out["helpful"] = mean(v["realized"] > 0 for v in p)
    out["joint"] = int(out["cos"] > 0 and out["realized"] > 0)
    out["direction_gain"] = out["edl_cos"]-out["plain_cos"]
    proj = [(v["cos"], a) for v in p if (a := parallel(v)) is not None]
    out["excluded"] = len(p)-len(proj)
    out["parallel"] = mean(a for _, a in proj)
    out["orthogonal"] = mean(c-a for c, a in proj)
    for i, part in enumerate(parts(r), 1):
        for key in ("cos", "realized", "plain_cos", "edl_cos"):
            out[f"q{i}_{key}"] = mean(v[key] for v in part)
    for key in ("b1", "control"):
        out[key+"_hit"] = hit(r[key], threshold)
    for stage, i in (("start", start//every), ("off", stop//every),
                     ("later", (2*stop-start)//every), ("end", -1)):
        a, b = r["b1"][i], r["control"][i]
        out[stage+"_train"] = a["train_acc"]
        out[stage+"_acc"] = a["score_acc"]
        out[stage+"_base"] = b["score_acc"]
        out[stage+"_acc_gain"] = a["score_acc"]-b["score_acc"]
        out[stage+"_loss_gain"] = b["score_loss"]-a["score_loss"]
    return out


def wins(rows):
    totals = [0]*4
    for r in rows:
        a, b = r["b1_hit"], r["control_hit"]
        if a is None and b is None:
            totals[3] += 1
        elif a == b:
            totals[1] += 1
        elif b is None or (a is not None and a < b):
            totals[0] += 1
        else:
            totals[2] += 1
    return totals


def report(summary):
    panels = {}
    for name in GRID:
        rows = [r for r in summary if r["name"] == name]
        med = {k: median(r[k] for r in rows) for k in rows[0]
               if k not in ("name", "seed", "b1_hit", "control_hit")}
        panels[name] = med
        print(name, "positive both", sum(r["joint"] for r in rows),
              "excluded", sum(r["excluded"] for r in rows), "earlier/tie/later/neither", wins(rows))
        print("hits", [(r["b1_hit"], r["control_hit"]) for r in rows])
        common = [r["control_hit"]-r["b1_hit"] for r in rows
                  if r["control_hit"] and r["b1_hit"]]
        print("paired median updates saved on common hits", median(common) if common else None,
              "improved direction", sum(r["direction_gain"] > 0 for r in rows))
        for keys in (PROBE, ("helpful", "direction_gain", "parallel", "orthogonal"),
                     tuple(f"q{i}_cos" for i in range(1, 5)),
                     tuple(f"q{i}_realized" for i in range(1, 5))):
            print(" ".join(f"{k}={med[k]:.6g}" for k in keys))
        for stage in ("start", "off", "later", "end"):
            print(" ".join(f"{k}={v:.6g}" for k, v in med.items() if k.startswith(stage+"_")))
    strong = sum(r["joint"] for r in summary if r["name"] == "add") >= 7
    print("Primary criterion", strong and all(panels["add"][k] > panels[name][k]
          for name in GRID if name != "add" for k in ("cos", "realized")))


def checkpoints(data):
    print("active steps", sum(len(r["probes"]) for r in data),
          "nonzero corrections", sum(p["cos"] is not None for r in data for p in r["probes"]))
    for name, (_, start, stop, every, limit, _) in GRID.items():
        group = [r for r in data if r["name"] == name]
        stages = sorted({0, start, stop, 2*stop-start, 1000, limit})
        print(name, "ordinary full-training gradient alignment on B1/control paths")
        for t in stages:
            print(t, *(round(median(r[k][t//every]["train_cos"] for r in group), 4)
                       for k in ("b1", "control")))


def plot(data, rows, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ink, blue, red, gold = "#172A42", "#00786D", "#B9462C", "#8A5B00"
    groups = {name: [r for r in rows if r["name"] == name] for name in GRID}
    labels = ["Addition", "1k early", "1k direct", "10k early", "10k direct"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.4))
    fig.subplots_adjust(left=.095, right=.965, bottom=.105, top=.83, hspace=.51, wspace=.25)
    fig.text(.04, .94, "What does EDL change on unseen examples?", size=21, weight="bold", color=ink)
    fig.text(.04, .894, "Eight seeds per setting   /   Positive cosine points toward lower validation loss under gradient descent.",
             color=ink, size=11)
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE4EB")
        ax.tick_params(length=0, pad=6, colors=ink)
    ax, q = axes[0]
    ax.set_title("Alignment with the validation gradient", loc="left", fontweight="bold", color=ink, pad=12)
    ax.axhline(0, color=ink, lw=1)
    for j, (key, label, color) in enumerate((("plain_cos", "Plain", red), ("cos", "Correction", gold),
                                              ("edl_cos", "Corrected", blue))):
        vals = [median(r[key] for r in group) for group in groups.values()]
        ax.bar([i+.24*(j-1) for i in range(5)], vals, .21, color=color, label=label)
    ax.set_xticks(range(5), labels)
    ax.set_ylim(-.69, .52)
    ax.legend(ncol=3, frameon=False, loc="lower right", fontsize=9)
    q.set_title("Correction alignment through the active window", loc="left", fontweight="bold", color=ink, pad=12)
    for label, group, color, marker in zip(labels, groups.values(), (ink, red, "#AD698D", blue, "#6176BA"), "os^Dv"):
        vals = [median(r[f"q{i}_cos"] for r in group) for i in range(1, 5)]
        q.plot(range(1, 5), vals, marker=marker, lw=2, color=color, label=label)
    q.set_xticks(range(1, 5), ["First ¼", "Second", "Third", "Last ¼"])
    q.axhline(0, color=ink, lw=.8)
    q.set_xlim(.86, 5.35)
    q.legend(frameon=False, loc="upper right", fontsize=9)
    for ax, name, title, floor in zip(axes[1], ("add", "10k-early"),
                                      ("Addition", "MNIST 10k early"), (0, .81)):
        group = [r for r in data if r["name"] == name]
        _, start, stop, every, limit, _ = GRID[name]
        steps = range(0, limit+1, every)
        ax.axvspan(start, stop, color="#EAE6D5", label="Echo window")
        for key, label, color in (("control", "Control", red), ("b1", "EDL", blue)):
            vals = [median(r[key][i]["score_acc"] for r in group) for i in range(len(steps))]
            ax.plot(steps, vals, lw=2.2, color=color, label=label)
        ax.set_title(title+"  ·  Independent scoring accuracy", loc="left", fontweight="bold", color=ink, pad=10)
        ax.set_xlim(start if floor else 0, limit)
        ax.set_ylim(floor, 1.01 if not floor else .98)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Optimizer updates", color=ink)
        ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.text(.04, .017, "Top panels show medians of within-seed means after the first visit. Bottom panels show checkpoint medians on separate data. Scales differ.",
             size=9.5, color=ink)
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
        parser.error("use an alphanumeric tag")
    data = load(args.tag)
    rows = [summarize(r) for r in data]
    report(rows)
    checkpoints(data)
    if args.csv:
        with (ROOT / (PREFIX+args.tag+".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.plot:
        plot(data, rows, ROOT / (PREFIX+args.tag+".png"))


if __name__ == "__main__":
    main()
