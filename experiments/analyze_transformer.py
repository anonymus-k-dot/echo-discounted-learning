"""Audit Experiment 12 and optionally export the paired scores and learning curves."""
import argparse
import csv
import json
import math
from statistics import median

from transformer_screen import load
from transformer_transfer import (ALPHA, ARMS, CONFIG, DELAY, EVERY, FOLDER, FREEZE, LIMIT,
                                  PREFIX, SEEDS, SMALL, STOP)


def milestone(curve, n, target):
    streak = 0
    for row in curve:
        if row["step"] > LIMIT:
            break
        streak = streak+1 if row["step"] and row["validation"]*100 >= target*n else 0
        if streak == 3:
            return row["step"]


def wins(a, b):
    return a["retained"] and (b["status"] == "miss" or
                              (b["retained"] and a["hit"] < b["hit"]))


def score(run, name):
    arm = run["arms"][name]
    nv, nt = run["nval"], run["ntest"]
    curve, fail, test = arm["curve"], arm["failure"], arm["test"]
    for i, row in enumerate(curve):
        assert row["step"] == i*EVERY
        assert 0 <= row["train"] <= run["ntrain"] and 0 <= row["validation"] <= nv
        assert all(0 <= row[key] < math.inf for key in ("train_loss", "val_loss"))
    end = curve[-1]
    hit = milestone(curve, nv, 99)
    assert hit == arm["hit"]
    if fail is not None:
        assert end["step"] < fail <= end["step"]+EVERY and test is None
        assert fail <= (LIMIT if hit is None else hit+DELAY)
        status = "nonfinite"
    elif hit is None:
        assert end["step"] == LIMIT and test is None
        status = "miss"
    else:
        assert end["step"] == hit+DELAY and 0 <= test <= nt
        status = "retained" if test*100 >= 99*nt and end["validation"]*100 >= 99*nv else "lost"
    echo = arm["echo_bytes"]
    assert (echo > 0) == (name in ("EDL", "small"))
    assert arm["extra_peak_bytes"] >= echo and 0 < arm["seconds"] < math.inf
    return dict(seed=run["seed"], arm=name, alpha={"EDL": ALPHA, "small": SMALL}.get(name),
                status=status, failure=fail, v90=milestone(curve, nv, 90), v95=milestone(curve, nv, 95),
                hit=hit, retained=status == "retained", last_check=end["step"],
                validation=end["validation"]/nv, test=None if test is None else test/nt,
                best_validation=max(r["validation"] for r in curve)/nv,
                seconds=arm["seconds"], echo_bytes=echo, extra_peak_bytes=arm["extra_peak_bytes"],
                relative_change=run["relative_change"].get(name))


def audit(tag):
    assert load(tag) == SMALL
    meta, *runs = map(json.loads, (FOLDER/(PREFIX+tag+".jsonl")).read_text().splitlines())
    assert meta["config"] == CONFIG and meta["secondary"] == SMALL and meta["deterministic"]
    assert tuple(meta["arms"]) == ARMS and tuple(meta["seeds"]) == SEEDS
    assert tuple(r["seed"] for r in runs) == SEEDS
    check = json.loads((FOLDER/(PREFIX+"_verify10"+tag+".json")).read_text())
    assert check["source"] == meta
    rows = []
    for run, replay in zip(runs, check["records"], strict=True):
        assert (run["ntrain"], run["nval"], run["ntest"]) == (2822, 3294, 3293)
        assert replay["seed"] == run["seed"] and replay["prefix_matches"]
        assert replay["small_graph_equal"] and replay["AdamW_graph_equal"]
        assert replay["small"]["failure"] is None and math.isfinite(replay["small_relative_error"])
        for key, alpha in (("primary", ALPHA), ("small", SMALL)):
            diagnostic = replay[key]
            assert diagnostic["alpha"] == alpha
            checks = diagnostic["checks"]
            assert [c["step"] for c in checks] == list(range(FREEZE+1, FREEZE+len(checks)+1))
            bad = [c["step"] for c in checks if c["loss"] is None or not math.isfinite(c["loss"])
                   or not all(c[k] for k in ("weights", "momentum", "history"))]
            assert bad == ([] if diagnostic["failure"] is None else [checks[-1]["step"]])
            assert (bad[0] if bad else None) == diagnostic["failure"]
            assert len(checks) == 10 or (bad and len(checks) < 10)
        arms = run["arms"]
        assert tuple(arms) == (ARMS if run["seed"] % 2 else ARMS[::-1])
        for name in ("EDL", "small", "AdamW"):
            size = 1 if name == "AdamW" else FREEZE//EVERY+1
            assert arms[name]["curve"][:size] == arms["frozen"]["curve"][:size]
        scores = {name: score(run, name) for name in ARMS}
        for name, row in scores.items():
            edl = name in ("EDL", "small")
            if edl and row["last_check"] >= STOP:
                assert 0 < row["relative_change"] < math.inf
            for control in ("frozen", "AdamW"):
                base = scores[control]
                row["beats_"+control] = wins(row, base) if edl else None
                paired = edl and row["retained"] and base["retained"]
                row["saved_"+control] = base["hit"]-row["hit"] if paired else None
            row["joint"] = row["beats_frozen"] and row["beats_AdamW"]
            rows.append(row)
            print(row["seed"], name, row["status"], row["v90"], row["v95"], row["hit"],
                  row["test"], round(row["seconds"], 3))
    for name in ("EDL", "small"):
        group = [r for r in rows if r["arm"] == name]
        print(name, "wins vs frozen, AdamW, both", [sum(r[k] for r in group)
                                                   for k in ("beats_frozen", "beats_AdamW", "joint")])
        paired = [r["saved_frozen"] for r in group if r["saved_frozen"] is not None]
        if paired:
            print("paired updates saved vs frozen", paired, "median", median(paired))
    return runs, rows


def plot(runs, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharex=True, sharey=True)
    fig.subplots_adjust(top=.78, bottom=.13, left=.085, right=.97, hspace=.36, wspace=.1)
    styles = [("AdamW", "AdamW", "#69558d", "-"), ("frozen", "Frozen control", "#1467ae", "-"),
              ("small", "EDL 0.0025", "#db7314", "--")]
    for ax, r in zip(axes.flat, runs, strict=True):
        ax.set_title("Seed "+str(r["seed"]), loc="left", fontsize=11, weight="bold")
        ax.axhline(99, color="#93a4ae", linewidth=1, linestyle=":")
        for arm, label, color, line in styles:
            a = r["arms"][arm]
            x = [p["step"]/1000 for p in a["curve"]]
            y = [100*p["validation"]/r["nval"] for p in a["curve"]]
            ax.plot(x, y, color=color, ls=line, lw=2)
            if a["hit"]:
                ax.scatter(a["hit"]/1000, y[a["hit"]//EVERY], color=color, s=24, zorder=5)
        ax.plot(r["arms"]["EDL"]["failure"]/1000, 0, "x", color="#b32f46", ms=8, mew=2, zorder=6)
        ax.set(ylim=(-5, 106), xlim=(0, 30.5), yticks=[0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#e3e9ef")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(.085, .94, "Transformer validation accuracy on modular addition", fontsize=17, weight="bold")
    handles = [Line2D([], [], label=label, color=c, ls=ls, lw=2) for _, label, c, ls in styles]
    handles.append(Line2D([], [], label="EDL 0.25 failed by update 1,010",
                          marker="x", mew=2, color="#b32f46", ls=""))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.075, .915), ncol=4, frameon=False)
    fig.supylabel("Validation accuracy (%)", fontsize=11, x=.015, y=.46)
    fig.supxlabel("Optimizer updates (thousands)", fontsize=11, y=.045)
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--csv", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("choose an alphanumeric tag")
    runs, rows = audit(args.tag)
    if args.csv:
        with (FOLDER/(PREFIX+args.tag+".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if args.plot:
        plot(runs, FOLDER/(PREFIX+args.tag+".png"))


if __name__ == "__main__":
    main()
