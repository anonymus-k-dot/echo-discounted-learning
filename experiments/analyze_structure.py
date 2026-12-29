"""Plan 18. Validate layer and time matches before interpreting learning outcomes."""
import argparse
import csv
import json
from statistics import median

from analyze_components import audit, milestone, retained
from analyze_directions import win
from structure_controls import ARMS, GRID, LAGS, LAYERS, MAPS, MASKS, OFFSET, PREFIX, Q, ROOT, SEEDS
import temporal_repair as repair

FIX = "LTfix"
ALL = (*ARMS, FIX)
OUTPUT = PREFIX.replace("LT_", "LT-LTfixOi10_")
CONTRASTS = (("GF", "GT"), ("LF", FIX), ("GF", "LF"), ("GT", FIX))
LABELS = ("all", *LAYERS)


def fidelity(arm, stats):
    if arm == FIX:
        arm = "LT"
    if stats["norm_max"] >= 1e-4 or stats["angle_max"] >= 1e-4:
        return False
    if arm not in MAPS:
        return True
    labels = LABELS if arm.startswith("L") else ("all",)
    if arm.endswith("T"):
        return all(stats[k][1] < .01 for k in labels)
    return all(stats[k][0] < .02 for k in labels)


def validate(r, arms=ARMS):
    audit(r, arms, MASKS)
    assert r["tail_checks"] == len(arms)
    assert tuple(r["structure"]) == arms[1:]
    for arm, stats in r["structure"].items():
        assert 0 <= stats["angle_max"] <= 2 and 0 <= stats["norm_max"] < float("inf")
        assert len(stats["energy"]) == 3 and min(stats["energy"]) > 0
        assert abs(sum(stats["energy"])-1) < 1e-5
        for k in LABELS:
            absolute, error, *lags = stats[k]
            assert 0 <= absolute <= 1.00001 and 0 <= error <= 2.00001
            assert len(lags) == len(LAGS) and all(abs(c) <= 1.00001 for c in lags)
            if arm == Q:
                assert error == 0
        if arm in ("LF", "LT"):
            diffs = [abs(x-y) for x, y in zip(stats["energy"], r["structure"][Q]["energy"])]
            assert max(diffs) < 1e-5


def panel(prefix, arms, tag):
    with (ROOT / (prefix+tag+".jsonl")).open() as f:
        meta = json.loads(next(f))
        assert tuple(meta["grid"]) == GRID["add"] and tuple(meta["seeds"]) == SEEDS
        assert tuple(meta["arms"]) == arms and tuple(meta["lags"]) == LAGS
        if prefix == repair.PREFIX:
            assert meta["iterations"] == repair.ITERATIONS
        assert meta["offset"] == OFFSET and meta["deterministic"] and meta["precision"] == "highest"
        data = [json.loads(line) for line in f]
    assert [(r["name"], r["seed"]) for r in data] == [("add", s) for s in SEEDS]
    for r in data:
        validate(r, arms)
    return data


def merge(r, followup):
    assert r["seed"] == followup["seed"]
    for k in ("control", Q):
        assert r["arms"][k] == followup["arms"][k]
    assert r["structure"][Q] == followup["structure"][Q]
    r["arms"][FIX] = followup["arms"]["LT"]
    r["structure"][FIX] = followup["structure"]["LT"]


def load(tag=""):
    data = panel(PREFIX, ARMS, tag)
    extra = panel(repair.PREFIX, repair.ARMS, tag)
    for r, followup in zip(data, extra, strict=True):
        merge(r, followup)
    return data


def recovery(base, q, arm, ntest):
    if (base["failure"] or not q["retained"] or base["hit"] is None or q["hit"] >= base["hit"]):
        return None
    return int(arm["retained"] and 200*(q["final"]-arm["final"]) <= ntest and
               5*(base["hit"]-arm["hit"]) >= 4*(base["hit"]-q["hit"]))


def summarize(r, target=None):
    info = {}
    for k, a in r["arms"].items():
        hit, keep = milestone(r, a, target) if target else (a["hit"], retained(r, a))
        info[k] = dict(hit=hit, retained=keep, final=a["final"], failure=a["failure"])
    q, base = info[Q], info["control"]
    rows = []
    for k, a in r["arms"].items():
        state = info[k]
        hit = state["hit"]
        common = q["hit"] is not None and hit is not None
        stats = r["structure"].get(k)
        valid = fidelity(Q, r["structure"][Q]) and (stats is None or fidelity(k, stats))
        off = a["curve"][8] if len(a["curve"]) > 8 else None
        rows.append(dict(seed=r["seed"], target=target or .99, arm=k, valid=int(valid),
                         hit=hit, retained=int(state["retained"]), failure=a["failure"],
                         train400=off["train"]/r["ntrain"] if off else None,
                         score400=off["score"]/r["nscore"] if off else None,
                         score1000=a["curve"][20]["score"]/r["nscore"] if len(a["curve"]) > 20 else None,
                         delayed=a["delayed"]/r["ntest"] if target is None and a["delayed"] is not None else None,
                         final=a["final"]/r["ntest"] if a["final"] is not None else None,
                         q_saved=hit-q["hit"] if common else None,
                         q_win=int(win(q, state, r["ntest"])),
                         recovered=recovery(base, q, state, r["ntest"])))
    return rows


def decision(group):
    eligible = [x for x in group if x["recovered"] is not None]
    wins = sum(x["q_win"] for x in group)
    count = sum(x["recovered"] for x in eligible)
    if not all(x["valid"] for x in group):
        return "match failed"
    outcomes = []
    if wins >= 12:
        outcomes.append("Q earlier")
    if len(eligible) >= 12 and 4*count >= 3*len(eligible):
        outcomes.append("recovered")
    return " + ".join(outcomes) or "inconclusive"


def med(group, field):
    vals = [x[field] for x in group if x[field] is not None]
    return round(median(vals), 6) if vals else None


def report(rows):
    for target in (.99, .90, .95):
        groups = {k: [r for r in rows if r["arm"] == k and r["target"] == target] for k in ALL}
        print("Target", target)
        for k, group in groups.items():
            print(k, "hits/retained", sum(x["hit"] is not None for x in group),
                  sum(x["retained"] for x in group), "Q wins", sum(x["q_win"] for x in group),
                  "recovered", sum(x["recovered"] or 0 for x in group), "/",
                  sum(x["recovered"] is not None for x in group), decision(group) if k != Q else "reference",
                  "medians", *(med(group, f) for f in
                               ("hit", "q_saved", "train400", "score400", "score1000", "delayed", "final")))
        for first, second in CONTRASTS:
            pairs = list(zip(groups[first], groups[second], strict=True))
            assert all(a["seed"] == b["seed"] for a, b in pairs)
            if not all(a["valid"] and b["valid"] for a, b in pairs):
                print(second, "vs", first, "match failed")
                continue
            diffs = [a["hit"]-b["hit"] for a, b in pairs if a["hit"] and b["hit"]]
            print(second, "vs", first, "earlier/tied/later on common hits",
                  sum(x > 0 for x in diffs), diffs.count(0), sum(x < 0 for x in diffs),
                  "median saved", median(diffs) if diffs else None, "only second/only first/neither",
                  sum(bool(b["hit"]) and not a["hit"] for a,b in pairs),
                  sum(bool(a["hit"]) and not b["hit"] for a,b in pairs),
                  sum(not a["hit"] and not b["hit"] for a,b in pairs))


def diagnostics(data):
    for arm in ALL[1:]:
        group = [r["structure"][arm] for r in data]
        print(arm, "failed matches", [r["seed"] for r, s in zip(data, group) if not fidelity(arm, s)],
              "max norm/angle errors", *(max(x[k] for x in group) for k in ("norm_max", "angle_max")))
        print(" median energy E/H/O", *(round(median(v), 5) for v in zip(*(x["energy"] for x in group))))
        for k in LABELS if arm in (Q, "LT", "LF", FIX) else ("all",):
            columns = list(zip(*(x[k] for x in group)))
            print(" ", k, "max absolute/error", *(round(max(v), 6) for v in columns[:2]),
                  "median absolute/error/lags", *(round(median(v), 6) for v in columns))


def plot(rows, path):
    import matplotlib.pyplot as plt

    # Leave the failed LT match in the raw file and CSV for auditing.
    labels = {"control": "Conventional", Q: "Perpendicular EDL",
              "GF": "Global, fresh", "GT": "Global, fixed",
              "LF": "Within layers, fresh", FIX: "Within layers, fixed*",
              "E": "Scramble embedding", "H": "Scramble hidden",
              "O": "Scramble output", "EHO": "Scramble all three"}
    ink, grey, green = "#172C45", "#50627B", "#007E65"
    fig = plt.figure(figsize=(12, 7.4))
    ax = fig.add_axes([.235, .195, .56, .61])
    fig.text(.045, .925, "Which changes delay generalization?", fontsize=21, color=ink, weight="bold")
    fig.text(.045, .87, "Modular addition   /   Each dot is one seed. Diamonds mark median updates among hits.",
             fontsize=11.5, color=ink)
    for x, title in ((.855, "Hits"), (.943, "Retained")):
        fig.text(x, .82, title, ha="center", color=ink, weight="bold", fontsize=11)
    ax.axvspan(4190, 4610, color="#F8EAE4")
    for i, (arm, label) in enumerate(labels.items()):
        group = [r for r in rows if r["target"] == .99 and r["arm"] == arm]
        assert len(group) == len(SEEDS) and all(r["valid"] for r in group)
        color = (grey if arm == "control" else green if arm == Q else
                 "#2167A8" if i < 6 else "#A45023")
        for j, r in enumerate(group):
            ax.scatter(r["hit"] or 4400, i + (j-7.5)*.035, s=22, color=color,
                       alpha=.56, edgecolors="none", zorder=3)
        middle = med(group, "hit")
        if middle is not None:
            ax.scatter(middle, i, color=color, marker="D", s=70, edgecolors="white", zorder=4)
        hits = sum(r["hit"] is not None for r in group)
        retained_count = sum(r["retained"] for r in group)
        for x, count in ((.855, hits), (.943, retained_count)):
            fig.text(x, .805-(i+.5)*.061, f"{count}/16", ha="center", va="center",
                     fontsize=11, color=color, weight="bold" if arm == Q else "normal")
        if i in (1, 5):
            ax.axhline(i+.5, color="#BAC7D1", lw=1)
    ax.set_xlim(0, 4610)
    ax.set_ylim(9.5, -.5)
    ax.set_yticks(range(10), list(labels.values()))
    ax.set_xticks([0, 1000, 2000, 3000, 4000, 4400], ["0", "1,000", "2,000", "3,000", "4,000", "Miss"])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=9, colors=ink, labelsize=11)
    ax.grid(axis="x", color="#DCE4E9", linewidth=.9)
    ax.set_xlabel("Updates to three consecutive scoring checks at 99%", color=ink, labelpad=10, fontsize=11)
    fig.text(.045, .057, "* Follow-up with corrected output correlations. Retention requires 99% on scoring and test 200 updates later.",
             color=grey, fontsize=10.5)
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
    diagnostics(data)
    rows = [row for t in (None, .90, .95) for r in data for row in summarize(r, t)]
    report(rows)
    if args.csv:
        with (ROOT / (OUTPUT+args.tag+".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.plot:
        plot(rows, ROOT / (OUTPUT+args.tag+".png"))


if __name__ == "__main__":
    main()
