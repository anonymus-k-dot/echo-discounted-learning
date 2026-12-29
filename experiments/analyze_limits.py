"""Recompute the Experiment 14 stability, magnitude matching and learning decisions."""
import argparse
import csv
import json
import math
from statistics import median

from analyze_transformer import milestone, wins
from echo_limits import FIELDS, FOLDER, SCREEN, SEEDS, SITES, TOL, selection, tf
from limit_transfer import filename
from limit_reference import compare_prior, reference_name

N = 2822
LENGTH = tf.STOP-tf.FREEZE


def check_layers(row, cap, local):
    layers = row["layers"]
    assert len(layers) == len(SITES)
    for base, raw, alpha, applied, realized in layers:
        assert all(0 <= x < math.inf for x in (base, raw, alpha, applied, realized))
        assert math.isclose(applied, alpha*raw, rel_tol=2e-5)
        if local:
            expected = min(tf.ALPHA, cap*base/max(1e-30, raw))
            assert math.isclose(alpha, expected, rel_tol=1e-6)
            assert applied <= (1+2e-5)*cap*base
        else:
            assert alpha == layers[0][2]
    assert math.isclose(row["norm"], math.hypot(*(v[3] for v in layers)))
    assert math.isclose(row["realized"], math.hypot(*(v[4] for v in layers)))


def check_window(arm, cap, local):
    trace = arm["trace"]
    status = arm["status"]
    assert status in ("stable", "drop", "prefix", "ordinary", "discounted", "validation")
    assert 0 < len(trace) <= LENGTH
    assert 0 < arm["window_seconds"] <= arm["seconds"]
    assert arm["extra_peak_bytes"] >= arm["echo_bytes"] > 0
    for i, row in enumerate(trace, 1):
        assert row["step"] == tf.FREEZE+i and 1 <= row["trials"] <= 8
        check_layers(row, cap, local)
        assert (row["norm"] == 0) == (i == 1)
        if "train" not in row:
            assert i == len(trace) and status in ("ordinary", "discounted")
            continue
        assert 0 <= row["ordinary"] < math.inf and 0 <= row["discounted"] < math.inf
        assert 0 <= row["train"] <= N
        assert (row["train"]*100 < 99*N) == (i == len(trace) and status == "drop")
    if status == "stable":
        assert len(trace) == LENGTH
    if status == "prefix":
        assert not local and len(trace) < LENGTH


def mismatch(a, b):
    if not a:
        return 0 if b == 0 else math.inf
    return abs(a-b)/a


def check_pair(arms, cap):
    a, g = arms["adaptive"], arms["global"]
    check_window(a, cap, True)
    check_window(g, cap, False)
    aa, gg = a["trace"], g["trace"]
    assert len(gg) <= len(aa)
    if g["status"] == "prefix":
        assert len(gg) == len(aa) and a["status"] != "stable"
    assert aa[0]["ordinary"] == gg[0]["ordinary"] and aa[0]["train"] == gg[0]["train"]
    errors = [mismatch(x["norm"], y["norm"]) for x, y in zip(aa, gg)]
    realized = [mismatch(x["realized"], y["realized"]) for x, y in zip(aa, gg)]
    assert max(errors) <= TOL
    return dict(local=a["status"], shared=g["status"], paired=len(gg), cap=cap,
                max_error=max(errors), max_realized_error=max(realized),
                stability_win=a["status"] == "stable" and g["status"] != "stable")


def score(run, name):
    arm = run["arms"][name]
    curve, nv, nt = arm["curve"], run["nval"], run["ntest"]
    status = arm.get("status", "stable")
    result = dict(seed=run["seed"], arm=name, status=status, retained=False,
                  v90=None, v95=None, hit=None, end=None, validation=None, test=None,
                  seconds=arm["seconds"], window_seconds=arm.get("window_seconds"),
                  extra_peak_bytes=arm["extra_peak_bytes"], echo_bytes=arm["echo_bytes"])
    assert arm["seconds"] > 0 and (arm["echo_bytes"] == 0) == (name == "frozen")
    for i, row in enumerate(curve):
        assert row["step"] == i*tf.EVERY
        assert 0 <= row["train"] <= N and 0 <= row["validation"] <= nv
        assert all(0 <= row[key] < math.inf for key in ("train_loss", "val_loss"))
        if name != "frozen" and tf.FREEZE < row["step"] <= tf.STOP:
            obs = arm["trace"][row["step"]-tf.FREEZE-1]
            assert obs["train"] == row["train"] and obs["ordinary"] == row["train_loss"]
    if status != "stable":
        assert "hit" not in arm and "test" not in arm
        result["end"] = arm["trace"][-1]["step"]
        return result
    end, test = curve[-1], arm["test"]
    hit = milestone(curve, nv, 99)
    assert arm["hit"] == hit
    if arm["failure"] is not None:
        assert test is None and end["step"] < arm["failure"] <= end["step"]+tf.EVERY
        status = "nonfinite"
    elif hit is None:
        assert end["step"] == tf.LIMIT and test is None
        status = "miss"
    else:
        assert end["step"] == hit+tf.DELAY and 0 <= test <= nt
        status = "retained" if test*100 >= 99*nt and end["validation"]*100 >= 99*nv else "lost"
    result.update(status=status, retained=status == "retained", hit=hit, end=end["step"],
                  v90=milestone(curve, nv, 90), v95=milestone(curve, nv, 95),
                  validation=end["validation"]/nv, test=None if test is None else test/nt)
    return result


def validate_meta(meta):
    assert meta["config"] == tf.CONFIG and meta["tolerance"] == TOL
    assert tuple(meta["sites"]) == SITES and tuple(meta["fields"]) == FIELDS
    assert meta["deterministic"] and meta["precision"] == "highest"


def audit(tag):
    cap, stress = selection(tag)
    dev = json.loads((FOLDER/(SCREEN+tag+".json")).read_text())
    validate_meta(dev)
    checks = []
    for attempt in dev["attempts"]:
        assert set(attempt["arms"]) == {"adaptive", "global"}
        checks.append(dict(seed=0, panel="screen", **check_pair(attempt["arms"], attempt["cap"])))
    stem = filename(cap, stress)
    meta, *runs = map(json.loads, (FOLDER/(stem+tag+".jsonl")).read_text().splitlines())
    validate_meta(meta)
    assert meta["cap"] == cap and meta["stress"] == stress
    assert tuple(r["seed"] for r in runs) == SEEDS == tuple(meta["seeds"])
    rows = []
    for run in runs:
        seed, arms = run["seed"], run["arms"]
        assert (run["ntrain"], run["nval"], run["ntest"]) == (N, 3294, 3293)
        assert set(arms) == {"adaptive", "global", "frozen"}
        length = tf.FREEZE//tf.EVERY+1
        assert all(a["curve"][:length] == arms["frozen"]["curve"][:length] for a in arms.values())
        if stress is not None:
            checks.append(dict(seed=seed, panel="stress", **check_pair(run["stress"], stress)))
        checks.append(dict(seed=seed, panel="main", **check_pair(arms, cap)))
        scores = {name: score(run, name) for name in ("adaptive", "global", "frozen")}
        for name, row in scores.items():
            for base in ("global", "frozen"):
                paired = name == "adaptive" and row["retained"] and scores[base]["retained"]
                row["beat_"+base] = wins(row, scores[base]) if name == "adaptive" else None
                row["saved_"+base] = scores[base]["hit"]-row["hit"] if paired else None
            row["joint"] = row["beat_global"] and row["beat_frozen"]
            rows.append(row)
            print(seed, name, row["status"], row["hit"], row["test"], round(row["seconds"], 2))
    for panel in ("main", "stress"):
        sub = [c for c in checks if c["panel"] == panel]
        if sub:
            print(panel, "paired steps", sum(c["paired"] for c in sub), "stability wins",
                  sum(c["stability_win"] for c in sub), "max errors",
                  max(c["max_error"] for c in sub), max(c["max_realized_error"] for c in sub))
    print("joint learning wins", sum(bool(r["joint"]) for r in rows))
    for base in ("global", "frozen"):
        paired = [r["saved_"+base] for r in rows if r["saved_"+base] is not None]
        print(base, "paired savings", paired, "median", median(paired) if paired else None)
    return stem, runs, rows, checks


def audit_reference(tag):
    cap, _ = selection(tag)
    saved = json.loads((FOLDER/(reference_name(cap)+tag+".json")).read_text())
    validate_meta(saved["meta"])
    assert saved["meta"]["cap"] == cap
    record = saved["record"]
    compare_prior(record)
    assert record["seed"] not in SEEDS and record["stress"] is None
    assert (record["ntrain"], record["nval"], record["ntest"]) == (N, 3294, 3293)
    print("Separate reference", record["seed"], check_pair(record["arms"], cap))
    for name in ("adaptive", "global", "frozen"):
        row = score(record, name)
        print(name, row["status"], row["hit"], row["test"])


def by_site(runs):
    rows = []
    for run in runs:
        for name in ("adaptive", "global"):
            trace = run["arms"][name]["trace"][1:]
            if not trace:
                continue
            for i, site in enumerate(SITES):
                vals = [r["layers"][i] for r in trace]
                ratios = [v[3]/v[0] for v in vals]
                rows.append(dict(seed=run["seed"], arm=name, site=site, n=len(vals),
                                 median_ratio=median(ratios), max_ratio=max(ratios),
                                 median_alpha=median(v[2] for v in vals),
                                 clipped=sum(v[2] < tf.ALPHA for v in vals) if name == "adaptive" else None,
                                 share=sum(v[3]**2 for v in vals)/sum(p["norm"]**2 for p in trace)))
    return rows


def plot(runs, sites, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    styles = {"frozen": ("Frozen", "#606b83", "-"), "global": ("Matched global", "#ca5918", "-"),
              "adaptive": ("Layer limits", "#06746e", "--")}
    fig = plt.figure(figsize=(11, 8.4))
    layout = fig.add_gridspec(3, 2, height_ratios=(1.1, 1, 1), left=.095, right=.96,
                              bottom=.095, top=.85, hspace=.55, wspace=.18)
    fig.text(.065, .942, "Matched echo magnitude on a one-layer transformer", weight="bold", fontsize=18)
    fig.text(.065, .884, "Direct correction as a fraction of each site’s output", weight="bold", fontsize=12)
    ax = fig.add_subplot(layout[0, :])
    labels = ["Token", "Position", "Attention\nQKV", "Attention\noutput", "Feed-forward\ninput",
              "Feed-forward\noutput", "Readout"]
    ax.set_yscale("log")
    ax.set_ylabel("Parts per million")
    ax.set_xticks(range(7), labels)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e2e8ec")
    for key, marker, offset in (("global", "o", -.095), ("adaptive", "s", .095)):
        for i, site in enumerate(SITES):
            points = [r["median_ratio"]*1e6 for r in sites if r["arm"] == key and r["site"] == site]
            if points:
                color = styles[key][1]
                ax.vlines(i+offset, min(points), max(points), color=color, linewidth=2)
                ax.scatter(i+offset, median(points), color=color, marker=marker, s=55, zorder=4)
    ax.legend(handles=[Line2D([], [], ls="", color=styles[key][1], marker=marker,
                              label=styles[key][0]) for key, marker in (("global", "o"), ("adaptive", "s"))],
              loc="upper left", bbox_to_anchor=(0, 1.02), frameon=False, ncol=2, fontsize=9)
    peak = max(100*p["validation"]/r["nval"] for r in runs for a in r["arms"].values()
               for p in a["curve"])
    limit = max(25, math.ceil(peak/25)*25)
    for index, run in enumerate(runs):
        ax = fig.add_subplot(layout[1+index//2, index%2])
        ax.set_title(f"Seed {run['seed']}", loc="left", weight="bold", fontsize=11)
        ax.set(xlim=(0, 30.5), ylim=(-.03*limit, 1.04*limit),
               yticks=range(0, limit+1, 5 if limit == 25 else 25))
        ax.grid(axis="y", color="#e2e8ec")
        ax.spines[["top", "right"]].set_visible(False)
        for key, (label, color, line) in styles.items():
            arm = run["arms"][key]
            xs = [p["step"]/1000 for p in arm["curve"]]
            ys = [100*p["validation"]/run["nval"] for p in arm["curve"]]
            ax.plot(xs, ys, label=label, color=color, ls=line, lw=2)
            if arm.get("hit"):
                ax.scatter(arm["hit"]/1000, ys[arm["hit"]//tf.EVERY], color=color, s=22, zorder=3)
            if arm.get("status", "stable") != "stable":
                ax.plot(arm["trace"][-1]["step"]/1000, 0, "x", color=color, ms=9, mew=2)
        if index % 2 == 0:
            ax.set_ylabel("Validation (%)")
        if index >= 2:
            ax.set_xlabel("Updates (thousands)")
    fig.legend(handles=[Line2D([], [], label=l, color=c, ls=s, lw=2) for l,c,s in styles.values()],
               loc="lower center", ncol=3, frameon=False)
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--csv", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--reference", action="store_true", help="also verify the separate post-hoc replay")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("choose an alphanumeric tag")
    stem, runs, rows, checks = audit(args.tag)
    if args.reference:
        audit_reference(args.tag)
    sites = by_site(runs)
    if args.csv:
        for suffix, data in (("_runs", rows), ("_match", checks), ("_sites", sites)):
            with (FOLDER/(stem+suffix+args.tag+".csv")).open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(data)
    if args.plot:
        plot(runs, sites, FOLDER/(stem+args.tag+".png"))


if __name__ == "__main__":
    main()
