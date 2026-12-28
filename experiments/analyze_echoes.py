"""Audit Experiment 6 and compare compression errors with actual learning outcomes."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

import analyze_image_b1 as prior

ROOT = Path(__file__).resolve().parents[1] / "results" / "echo_compare"
PREFIX = "v1_mnist_h512x2_b20_m9_wd0005_a25_ls10_full-B1u41-160_201-400_SGD_LS0-8-20_e50"
CONTROLS = ("LS0", "LS8", "LS20", "SGD")
WINDOWS = {"early": (2, 8, "LS8"), "direct": (10, 20, "LS20")}
METHODS = ("SGD", "LS0", "LS8", "LS20", "B1early", "Fullearly", "B1direct", "Fulldirect")
FIELDS = ("hidden_forward", "output_forward", "hidden_backward", "output_backward",
          "gradient", "echo_signal")


def audit(r, n):
    assert r["n"] == n and r["name"] in METHODS and len(r["rows"]) == 50
    for e, row in enumerate(r["rows"], 1):
        assert row["epoch"] == e and 0 <= row["correct"] <= 10000
        assert 0 <= row["loss"] < math.inf
    target = prior.TARGETS[n][0]
    h = prior.crossing(r["rows"], target)
    assert r["hit"] == h and (h is None) == (r["test"] is None)
    assert 0 <= r["final"] <= 10000 and (not h or 0 <= r["test"] <= 10000)
    assert bool(h and min(r["rows"][h+4]["correct"], r["test"]) >= target) == r["good"]
    probes = r["probes"]
    assert len(probes) == (0 if r["name"] in CONTROLS else 4 if r["name"].endswith("early") else 8)
    for epoch in probes:
        assert len(epoch) == len(FIELDS)
        for full, b1, diff, dot in epoch:
            assert all(map(math.isfinite, (full, b1, diff, dot))) and min(full, b1, diff) >= 0
            assert abs(full+b1-2*dot-diff) <= 2e-5*(full+b1)+1e-12
        # Subtracting the same ordinary gradient should leave the same error.
        assert math.isclose(epoch[4][2], epoch[5][2], rel_tol=1e-4, abs_tol=1e-12)


def replay_equal(a, b):
    return (all(a[k] == b[k] for k in ("hit", "good", "test", "final"))
            and [x["correct"] for x in a["rows"]] == [x["correct"] for x in b["rows"]])


def load(n, first, tag=""):
    path = ROOT / f"{PREFIX}{tag}_{prior.FILES[n]}_s{first}-{first+7}.jsonl"
    with path.open() as f:
        meta = json.loads(next(f))["meta"]
        assert meta["first"] == first and meta["n"] == n and meta["target"] == prior.TARGETS[n][0]
        assert meta["lr"] == (.03 if n == 1000 else .1) and meta["precision"] == "highest"
        assert meta["full_error"] < 1e-10 and meta["b1_error"] < 1e-10
        assert meta["dims"] == [784, 512, 512, 10] and tuple(meta["fields"]) == FIELDS
        assert (meta["alpha"], meta["momentum"], meta["wd"], meta["smoothing"]) == (.25, .9, .0005, .1)
        assert meta["schedules"] == dict(B1early=[2, 8], B1direct=[10, 20], LS0=[0, 0],
                                         LS8=[8, 8], LS20=[20, 20], SGD=[50, 50])
        rows = list(map(json.loads, f))
    if len(rows) != 64:
        raise ValueError(f"{path.name}: expected 64 records, found {len(rows)}")
    data = {s: {} for s in range(first, first+8)}
    for i, r in enumerate(rows):
        assert r["seed"] == first+i//8 and r["name"] == METHODS[i%8]
        audit(r, n)
        data[r["seed"]][r["name"]] = r
    for runs in data.values():
        for w, (start, _, matched) in WINDOWS.items():
            full, b1 = runs["Full"+w], runs["B1"+w]
            assert full["rows"][:start+2] == b1["rows"][:start+2]
            assert b1["rows"][:start+1] == runs[matched]["rows"][:start+1]
    if first == 2001:
        old = prior.read(n)
        matches = sum(replay_equal(runs[m], g[m]) for s, runs in data.items()
                      for m in prior.GRID for g in old[s])
        print(n, "matching archived accuracy traces and endpoints", matches, "/144")
    return data


def signal(r):
    """Pool squared norms and dot products before taking ratios, within seed."""
    result = {}
    for i, field in enumerate(FIELDS):
        full, b1, diff, dot = map(sum, zip(*(epoch[i] for epoch in r["probes"])))
        result[field+"_rel"] = math.sqrt(diff/full) if full else None
        result[field+"_cos"] = dot/math.sqrt(full*b1) if full*b1 else None
        result[field+"_norm"] = math.sqrt(full)
    return result


def earlier(x, y):
    return x["good"] and y["good"] and x["hit"] < y["hit"]


def retained_validation(trial, target):
    h = prior.crossing(trial["rows"], target)
    return h if h and trial["rows"][h+4]["correct"] >= target else None


def accurate(x, y):
    return x["good"] and y["good"] and x["test"] >= y["test"]-50 and x["final"] >= y["final"]-50


def compare(runs, window):
    start, stop, matched = WINDOWS[window]
    f, b = runs["Full"+window], runs["B1"+window]
    good = [m for m in CONTROLS if runs[m]["good"]]
    best = min(good, key=lambda m: runs[m]["hit"], default=None)
    # Equal epoch counts use the fixed control order. Also check every tied control.
    tied = [m for m in good if runs[m]["hit"] == runs[best]["hit"]]
    both = f["good"] and b["good"]
    affected = bool(f["hit"] and f["hit"] > start+2)
    rescue = bool(best and affected and earlier(f, b) and accurate(f, b)
                  and earlier(f, runs[best]) and accurate(f, runs[best]))
    out = dict(n=f["n"], seed=f["seed"], window=window, best=best, matched=matched,
               both=both, affected=affected, rescue=rescue,
               all_ties=rescue and all(accurate(f, runs[m]) for m in tied))
    for label, name in (("full", f["name"]), ("b1", b["name"]), ("switch", matched), ("control", best)):
        for k in ("hit", "good", "test", "final"):
            out[label+"_"+k] = runs[name][k] if name else None
    out["epochs_saved"] = b["hit"]-f["hit"] if both else None
    out["full_beats_switch"] = earlier(f, runs[matched])
    out["b1_beats_switch"] = earlier(b, runs[matched])
    out["full_beats_best"] = bool(best and earlier(f, runs[best]))
    out["b1_beats_best"] = bool(best and earlier(b, runs[best]))
    out["delayed_gap_pp"] = (f["test"]-b["test"])/100 if both else None
    out["final_gap_pp"] = (f["final"]-b["final"])/100
    # First epoch where compression can matter through five epochs after switch-off.
    epochs = range(start+2, stop+5)
    out["val_gap_pp"] = mean(f["rows"][i]["correct"]-b["rows"][i]["correct"] for i in epochs)/100
    out["val_loss_gap"] = mean(f["rows"][i]["loss"]-b["rows"][i]["loss"] for i in epochs)
    for label, r in (("full", f), ("b1", b)):
        for target in prior.TARGETS[f["n"]][1:]:
            out[f"{label}_validation_{target}"] = retained_validation(r, target)
        out.update({label+"_"+k: v for k, v in signal(r).items()})
    return out


def describe(values):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    return "/".join(f"{v:.6g}" for v in (min(values), median(values), max(values)))


def summarize(rows):
    print("\n", rows[0]["n"], rows[0]["window"], rows[0]["seed"], "to", rows[-1]["seed"])
    print("seed: full B1 matched best hit, saved, final gap, rescue")
    for r in rows:
        print(r["seed"], *[str(r[k+"_hit"]) + ("" if r[k+"_good"] else "*")
                           for k in ("full", "b1", "switch", "control")],
              r["best"], r["epochs_saved"], r["final_gap_pp"], r["rescue"])
    print("counts", {k: sum(bool(r[k]) for r in rows) for k in
          ("both", "affected", "rescue", "all_ties", "full_beats_switch", "b1_beats_switch",
           "full_beats_best", "b1_beats_best", "switch_good")})
    saves = [r["epochs_saved"] for r in rows if r["both"]]
    print("full earlier/tie/later", sum(x > 0 for x in saves), saves.count(0), sum(x < 0 for x in saves))
    print("rescue counts by cohort",
          [sum(r["rescue"] for r in rows[i:i+4]) for i in range(0, len(rows), 4)])
    for k in ("epochs_saved", "delayed_gap_pp", "final_gap_pp", "val_gap_pp", "val_loss_gap"):
        print(k, describe([r[k] for r in rows]))
    for label in ("full", "b1"):
        print("history", label, "median relative errors %", *[round(100*median(
            r[label+"_"+k+"_rel"] for r in rows), 4) for k in FIELDS])
        print("signal cosine", describe([r[label+"_echo_signal_cos"] for r in rows]))
    for target in prior.TARGETS[rows[0]["n"]][1:]:
        pairs = [(r[f"full_validation_{target}"], r[f"b1_validation_{target}"]) for r in rows]
        print(target, "validation only, full-only/B1-only/full-earlier/tie/later/neither",
              sum(a is not None and b is None for a, b in pairs),
              sum(b is not None and a is None for a, b in pairs),
              sum(a < b for a, b in pairs if a and b), sum(a == b for a, b in pairs if a and b),
              sum(a > b for a, b in pairs if a and b), pairs.count((None, None)))


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    navy, teal, orange = "#12354b", "#00776d", "#b54c12"
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.8), sharey=True)
    fig.subplots_adjust(left=.15, right=.97, wspace=.18, top=.71, bottom=.26)
    fig.text(.045, .91, "How much does one-block compression change learning?",
             fontsize=18, color=navy, weight="bold")
    fig.text(.045, .84, "MNIST   /   8 replayed splits and 8 fresh splits per condition",
             fontsize=11, color=navy)
    groups = [(n, w) for n in prior.FILES for w in WINDOWS]
    axes[0].set_yticks(range(4), ["1k  ·  early", "1k  ·  direct", "10k  ·  early", "10k  ·  direct"])
    axes[0].set_ylim(3.48, -.48)
    for ax, (field, title) in zip(axes, (("full_output_forward_rel", "Output correction error"),
                                         ("full_gradient_rel", "Batch gradient error"),
                                         ("final_gap_pp", "Test accuracy at epoch 50"))):
        gap = field == "final_gap_pp"
        ax.set_title(title, color=navy, fontsize=11, weight="bold", pad=14)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=navy, labelsize=10, pad=7)
        ax.axvline(0, lw=1, ls="--", color=navy, alpha=.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
        for i, (n, w) in enumerate(groups):
            if i % 2 == 0:
                ax.axhspan(i-.5, i+.5, color="#edf3f5", zorder=-1)
            for first, color, dy in ((2001, teal, -.18), (3001, orange, .18)):
                pts = [r[field]*(1 if gap else 100) for r in rows
                       if r["n"] == n and r["window"] == w and first <= r["seed"] < first+8]
                for j, v in enumerate(pts):
                    ax.scatter(v, i+dy+(j-3.5)*.037, color=color, alpha=.55, s=24, linewidths=0)
                ax.scatter(median(pts), i+dy, color=color, marker="D", s=72, edgecolors="white", zorder=4)
        ax.set_xlabel("Full minus B1 (percentage points)" if gap else "Relative to full (%)",
                      color=navy, fontsize=9, labelpad=10)
    keys = [(teal, "o", "Replayed"), (orange, "o", "Fresh"), (navy, "D", "Group median")]
    fig.legend(handles=[Line2D([], [], ls="", marker=m, color=c, label=label) for c, m, label in keys],
               ncol=3, frameon=False, labelcolor=navy, loc="center", bbox_to_anchor=(.5, .10))
    fig.text(.5, .033, "Errors compare both rules at the full model’s weights and history. Accuracy compares separately trained networks.",
             ha="center", color=navy, fontsize=9)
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
    rows = []
    for first in (2001, 3001):
        for n in prior.FILES:
            panel = load(n, first, args.tag)
            for window in WINDOWS:
                group = [compare(r, window) for r in panel.values()]
                summarize(group)
                rows.extend(group)
    path = ROOT / f"{PREFIX}{args.tag}_n1000-10000_bs50-500_lr03-10_v89-96_s2001-2008_3001-3008"
    if args.csv:
        with path.with_suffix(".csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
    if args.plot:
        plot(rows, path.with_suffix(".png"))


if __name__ == "__main__":
    main()
