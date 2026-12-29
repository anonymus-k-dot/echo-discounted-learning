"""Plan 16. Verify the four arms, score retained gains and compare paired outcomes."""
import argparse
import csv
import json
from math import isfinite
from statistics import median

from component_ablation import ARMS, GRID, PREFIX, ROOT, SEEDS, FRESH, REPLICATION


def audit(r, arms=ARMS, extra_echo=()):
    n, start, stop, every, limit, threshold = GRID[r["name"]]
    assert r["ntrain"] == (n or 1881)
    assert r["nscore"] == (5000 if n else 1882)
    assert r["ntest"] == (10000 if n else 3764)
    assert r["delay"] == (100 if n else 200)
    assert tuple(r["arms"]) == arms
    common = start//every+1+(1 if n else 0)
    ref = r["arms"]["control"]["curve"]
    for arm, a in r["arms"].items():
        curve = a["curve"]
        assert curve[:common] == ref[:common]
        fail = a["failure"]
        end = fail-every if fail else limit
        assert not fail or start < fail <= limit
        assert [p["step"] for p in curve] == list(range(0, end+1, every))
        hit = None
        streak = 0
        for p in curve:
            assert isfinite(p["loss"]) and 0 <= p["score"] <= r["nscore"]
            assert 0 <= p["train"] <= r["ntrain"]
            if p["step"]:
                streak = streak+1 if p["score"]/r["nscore"] >= threshold else 0
                if streak == 3 and hit is None:
                    hit = p["step"]
        assert hit == a["hit"]
        assert (a["delayed"] is not None) == (hit is not None and hit+r["delay"] <= end)
        assert (a["final"] is None) == bool(fail)
        assert all(v is None or 0 <= v <= r["ntest"] for v in (a["delayed"], a["final"]))
        d = a["diag"]
        if arm not in ("parallel", "perpendicular") and arm not in extra_echo:
            assert d is None
        else:
            assert d["steps"] == min(stop, fail or limit)-start
            assert d["nonzero"] == len(d["beta"])
            assert all(isfinite(b) for b in d["beta"])
            assert d["orth_max"] is None or d["orth_max"] < 1e-4
            assert fail or d["nonzero"] == stop-start-(20 if n else 1)


def load(tag="", replication=False):
    prefix, seeds, grid = ((REPLICATION, FRESH, {"add": GRID["add"]}) if replication
                           else (PREFIX, SEEDS, GRID))
    with (ROOT / (prefix+tag+".jsonl")).open() as f:
        meta = json.loads(next(f))
        assert meta["grid"] == {k: list(v) for k,v in grid.items()}
        assert tuple(meta["arms"]) == ARMS and tuple(meta["seeds"]) == seeds
        data = [json.loads(line) for line in f]
    assert [(r["name"], r["seed"]) for r in data] == [(k,s) for k in grid for s in seeds]
    for r in data:
        audit(r)
    return data


def retained(r, a):
    if a["failure"] or a["delayed"] is None:
        return False
    _, _, _, every, _, threshold = GRID[r["name"]]
    check = a["curve"][(a["hit"]+r["delay"])//every]
    return check["score"]/r["nscore"] >= threshold and a["delayed"]/r["ntest"] >= threshold


def recovered(saved, benchmark, passed, delayed_gap, final_gap):
    return (passed and benchmark > 0 and 5*saved >= 4*benchmark
            and delayed_gap >= -.5 and final_gap >= -.5)


def milestone(r, a, threshold):
    """Scoring-only sensitivity check. Never reuse the primary delayed test here."""
    streak = 0
    for i, p in enumerate(a["curve"][1:], 1):
        streak = streak+1 if p["score"]/r["nscore"] >= threshold else 0
        if streak == 3:
            later = i+r["delay"]//GRID[r["name"]][3]
            passed = (not a["failure"] and later < len(a["curve"]) and
                      a["curve"][later]["score"]/r["nscore"] >= threshold)
            return p["step"], passed
    return None, False


def summary(r, threshold=None):
    arms = r["arms"]
    b1 = arms["B1"]
    _, _, stop, every, _, _ = GRID[r["name"]]
    result = dict(name=r["name"], seed=r["seed"], target=threshold or GRID[r["name"]][-1])
    info = {k: (a["hit"], retained(r, a)) if threshold is None else milestone(r, a, threshold)
            for k,a in arms.items()}
    base_hit = info["control"][0]
    b1_hit, b1_pass = info["B1"]
    eligible = base_hit is not None and b1_pass and b1_hit < base_hit
    result["eligible"] = int(eligible)
    for k, a in arms.items():
        hit, passed = info[k]
        def gap(field):
            if a[field] is not None and b1[field] is not None:
                return 100*(a[field]-b1[field])/r["ntest"]
        saved = base_hit-hit if base_hit and hit else None
        at_off = a["curve"][stop//every] if len(a["curve"]) > stop//every else None
        at_1k = a["curve"][1000//every] if len(a["curve"]) > 1000//every else None
        vals = dict(hit=hit, saved=saved, retained=int(passed), failure=a["failure"],
                    acc1000=at_1k["score"]/r["nscore"] if at_1k else None,
                    off_acc=at_off["score"]/r["nscore"] if at_off else None,
                    off_loss=at_off["loss"] if at_off else None,
                    delayed=a["delayed"]/r["ntest"] if threshold is None and a["delayed"] is not None else None,
                    final=a["final"]/r["ntest"] if a["final"] is not None else None,
                    delayed_gap_pp=gap("delayed") if threshold is None else None, final_gap_pp=gap("final"))
        if k in ARMS[2:]:
            gain = base_hit-b1_hit if eligible else None
            vals["fraction"] = saved/gain if eligible and saved is not None else None
            delayed_gap = gap("delayed") if threshold is None else 0
            vals["recovered"] = int(recovered(saved, gain, passed, delayed_gap, gap("final"))) if eligible else None
            beta = a["diag"]["beta"]
            vals["median_beta"] = median(beta) if beta else None
            vals["reversals"] = sum(b < -1 for b in beta)
        result.update({k+"_"+key: v for key,v in vals.items()})
    # Positive interaction means the joint saving exceeds the sum in isolation.
    result["interaction"] = None
    if all(value[0] for value in info.values()):
        result["interaction"] = result["B1_saved"]-result["parallel_saved"]-result["perpendicular_saved"]
    return result


def verdict(rows):
    eligible = sum(r["eligible"] for r in rows)
    counts = {a: sum(r[a+"_recovered"] or 0 for r in rows) for a in ARMS[2:]}
    if eligible < 6:
        return "No consistent B1 gain"
    successful = [a for a,c in counts.items() if 4*c >= 3*eligible]
    return " and ".join(successful) if successful else "Neither alone"


def report(rows):
    for name,target in dict.fromkeys((r["name"],r["target"]) for r in rows):
        sub = [r for r in rows if r["name"] == name and r["target"] == target]
        def med(key):
            vals = [r[key] for r in sub if r[key] is not None]
            return round(median(vals), 6) if vals else None
        print(name, target, verdict(sub), "eligible", sum(r["eligible"] for r in sub),
              "interaction", med("interaction"))
        for a in ARMS:
            savings = [r[a+"_saved"] for r in sub if r[a+"_saved"] is not None]
            print("earlier/tied/later vs control on common hits",
                  sum(v > 0 for v in savings), savings.count(0), sum(v < 0 for v in savings))
            print(a, "hits", [r[a+"_hit"] for r in sub],
                  "retained", sum(r[a+"_retained"] for r in sub),
                  "recovered", sum(r.get(a+"_recovered") or 0 for r in sub))
            metrics = ["hit", "saved", "off_acc", "off_loss", "acc1000", "delayed", "final"]
            if a in ARMS[2:]:
                metrics.extend(["fraction", "median_beta", "reversals"])
            print(" ".join(f"{k}={med(a+'_'+k)}" for k in metrics))
        diff = [r["B1_hit"]-r["perpendicular_hit"] for r in sub if r["B1_hit"] and r["perpendicular_hit"]]
        print("Q vs B1 savings on common hits", diff)


def plot(panels, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ink = "#162943"
    colors = ("#525E72", "#1867BB", "#BD4927", "#008267")
    labels = ("Conventional", "One-block EDL", "Parallel only", "Perpendicular only")
    fig = plt.figure(figsize=(12.5, 8.3))
    grid = fig.add_gridspec(2, 2, left=.085, right=.97, top=.815, bottom=.125,
                            hspace=.50, wspace=.2, height_ratios=[1, 1.1])
    fig.text(.065, .935, "Which part of the echo correction drives learning?", fontsize=20,
             weight="bold", color=ink)
    fig.text(.065, .892, "Modular addition   /   Eight fresh seeds per panel   /   Shaded region marks updates 201–400",
             color=ink, fontsize=11)
    for col, group in enumerate(panels):
        ax = fig.add_subplot(grid[0, col])
        ax.axvspan(200, 400, color="#F2E9DA")
        for arm, color, label in zip(ARMS, colors, labels):
            steps = [p["step"] for p in group[0]["arms"][arm]["curve"]]
            values = [median(r["arms"][arm]["curve"][i]["score"]/r["nscore"]
                             for r in group) for i in range(len(steps))]
            ax.plot(steps, values, lw=2.3, color=color, label=label)
        ax.set_ylim(-.03, 1.04)
        ax.set_xlim(0, 4000)
        ax.set_xticks(range(0,4001,1000))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(("First panel" if col == 0 else "Replication")+"  ·  Median scoring accuracy",
                     loc="left", weight="bold", pad=10, color=ink)
        ax.set_xlabel("Optimizer updates", color=ink)
        if not col:
            fig.legend(*ax.get_legend_handles_labels(), ncol=4, frameon=False, loc="center",
                       bbox_to_anchor=(.5,.86), fontsize=10)
    ax = fig.add_subplot(grid[1, :])
    ax.set_title("Updates to three successive checks at 99%   ·   Lower is earlier",
                 loc="left", weight="bold", pad=10, color=ink)
    ax.axvline(7.5, color="#B4BCC5", lw=1.1)
    ax.axhspan(4170, 4630, color="#F9EFE7")
    for i, r in enumerate(panels[0]+panels[1]):
        for j, (arm, color, marker) in enumerate(zip(ARMS, colors, "os^D")):
            value = r["arms"][arm]["hit"]
            ax.scatter(i+(j-1.5)*.18, value or 4400, color=color, marker=marker,
                       s=38, zorder=3)
    ax.set_xlim(-.55, 15.55)
    ax.set_ylim(0,4700)
    ax.set_xticks(range(16), [str(r["seed"]) for r in panels[0]+panels[1]])
    ax.set_yticks([0,1000,2000,3000,4000,4400], ["0","1,000","2,000","3,000","4,000","Miss"])
    ax.set_xlabel("Seed", color=ink, labelpad=8)
    for ax in fig.axes:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE4EB", linewidth=.8)
        ax.tick_params(length=0, pad=6, colors=ink)
    fig.text(.065, .035, "A miss means the scoring target was not sustained by update 4,000. Delayed scoring and test retention are assessed separately.",
             color=ink, fontsize=10)
    with path.open("xb") as f:
        fig.savefig(f, dpi=135, format="png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--csv", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("use an alphanumeric tag")
    panels = [load(args.tag, replication) for replication in (False, True)]
    for prefix, data in zip((PREFIX, REPLICATION), panels, strict=True):
        rows = [summary(r) for r in data]
        rows.extend(summary(r, t) for t in (.90, .95) for r in data if r["name"] == "add")
        print(prefix)
        report(rows)
        if args.csv:
            with (ROOT / (prefix+args.tag+".csv")).open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    if args.plot:
        plot([[r for r in data if r["name"] == "add"] for data in panels],
             ROOT / (REPLICATION.replace("5009", "5001")+args.tag+".png"))


if __name__ == "__main__":
    main()
