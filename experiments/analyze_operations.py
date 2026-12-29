"""Experiment 11. Check the paired runs and evaluate each operation separately."""
import argparse
import csv
import json
from math import isfinite
from statistics import median

from operation_replication import (ARMS, DEADLINE, DELAY, EVERY, FOLDER, FRACTIONS,
                                   GRID, OPS, PREFIX, SEEDS, modular, passed)

COMPARATORS = {"full": ("SGD", "LS0"), "B1": ("SGD", "LS0", "LS400")}


def audit(r):
    assert tuple(r["arms"]) == ARMS
    n = int(97**2*r["fraction"])
    unseen = 97**2-n
    assert (r["ntrain"], r["nval"], r["ntest"]) == (n, (unseen+1)//2, unseen//2)
    baseline = r["arms"]["LS400"]["curve"]
    for arm, a in r["arms"].items():
        c = a["curve"]
        assert c and c[0] == baseline[0]
        if arm == "B1":
            assert c[:5] == baseline[:5]
        for p in c:
            assert isfinite(p["loss"]) and p["loss"] >= 0
            for field, size in (("train", n), ("validation", r["nval"]), ("test", r["ntest"])):
                assert type(p[field]) is int and 0 <= p[field] <= size
        # Reconstruct hits from raw counts, independently of the training counter.
        hit = next((c[i]["step"] for i in range(3, len(c))
                    if min(row["validation"] for row in c[i-2:i+1])*100 >= 99*r["nval"]), None)
        assert hit == a["hit"] and (hit is None or hit <= DEADLINE)
        end = hit+DELAY if hit is not None else DEADLINE
        if a["failure"] is not None:
            assert EVERY <= a["failure"] <= end and a["failure"] % EVERY == 0
            end = a["failure"]-EVERY
        assert [p["step"] for p in c] == list(range(0, end+1, EVERY))


def load(tag=""):
    with (FOLDER / (PREFIX+tag+".jsonl")).open() as f:
        meta = json.loads(next(f))
        assert tuple(meta["arms"]) == ARMS and tuple(map(tuple, meta["grid"])) == GRID
        assert (meta["every"], meta["deadline"], meta["delay"]) == (EVERY, DEADLINE, DELAY)
        assert meta["precision"] == "highest" and meta["deterministic"]
        assert meta["graph_errors"] == {"full": 0., "plain": 0.}
        data = [json.loads(line) for line in f]
    assert tuple((r["op"], r["fraction"], r["seed"]) for r in data) == GRID
    for r in data:
        audit(r)
    return data


def orbit(op, a, b):
    if op == "x2y2":
        a, b = min(a, (-a) % 97), min(b, (-b) % 97)
    return min(a, b), max(a, b)


def coverage(r):
    op = r["op"]
    train, _, rest, _ = modular(97, op, r["fraction"], r["seed"], device="cpu")
    test = rest[r["nval"]:]
    assert len(test) == r["ntest"]
    seen = {orbit(op, a, b) for a, b in train.tolist()}
    return sum(orbit(op, a, b) in seen for a, b in test.tolist())


def unrelated_floor(total, covered, correct):
    """Conservative accuracy on the remaining pairs from aggregate counts."""
    if covered < total:
        return max(0, correct-covered)/(total-covered)
    return None


def outcome(r, a):
    last = a["curve"][-1]
    valid = a["hit"] is not None and a["failure"] is None
    retained = valid and passed(last["validation"], r["nval"]) and passed(last["test"], r["ntest"])
    first = next((p["step"] for p in a["curve"][1:]
                  if passed(p["validation"]+p["test"], r["nval"]+r["ntest"])), None)
    return dict(hit=a["hit"], retained=int(retained), failure=a["failure"], first_unseen=first,
                delayed_val=last["validation"]/r["nval"] if valid else None,
                delayed_test=last["test"]/r["ntest"] if valid else None)


def wins(candidate, control):
    return bool(candidate["retained"] and control["failure"] is None and
                (control["hit"] is None or candidate["hit"] < control["hit"]))


def summarize(r):
    rows = {arm: outcome(r, a) for arm, a in r["arms"].items()}
    covered = coverage(r)
    results = []
    for arm, a in rows.items():
        controls = COMPARATORS.get(arm, ())
        joint = int(all(wins(a, rows[k]) for k in controls)) if controls else None
        # The training log has aggregate test counts. Attribute every error to
        # unmatched pairs for a conservative lower bound, never a subgroup estimate.
        floor = None
        if a["delayed_test"] is not None:
            floor = unrelated_floor(r["ntest"], covered, r["arms"][arm]["curve"][-1]["test"])
        row = dict(op=r["op"], fraction=r["fraction"], seed=r["seed"], arm=arm,
                   related_test=covered, ntest=r["ntest"], unrelated_floor=floor,
                   **a, joint=joint)
        for k in ("SGD", "LS0", "LS400"):
            other = rows[k]
            row["win_"+k] = int(wins(a, other)) if k in controls else None
            row["saved_"+k] = (other["hit"]-a["hit"] if k in controls and
                                other["hit"] is not None and a["hit"] is not None else None)
        results.append(row)
    return results


def report(rows):
    for f in FRACTIONS:
        for op in OPS:
            group = [r for r in rows if r["fraction"] == f and r["op"] == op]
            related = [r["related_test"]/r["ntest"] for r in group if r["arm"] == "full"]
            print(op, f, "median related test %", round(median(related)*100, 2))
            for arm in ARMS:
                sub = [r for r in group if r["arm"] == arm]
                assert tuple(r["seed"] for r in sub) == SEEDS
                def med(key):
                    vals = [r[key] for r in sub if r[key] is not None]
                    return round(median(vals), 6) if vals else None
                print(arm, "hits", [r["hit"] for r in sub], "median", med("hit"),
                      "retained", sum(r["retained"] for r in sub), "test", med("delayed_test"),
                      "first pooled", med("first_unseen"),
                      "failures", sum(r["failure"] is not None for r in sub))
                if arm in COMPARATORS:
                    joint = sum(r["joint"] for r in sub)
                    floors = [r["unrelated_floor"] for r in sub if r["unrelated_floor"] is not None]
                    print("  joint", joint, "pass" if joint >= 3 else "fail",
                          "min unmatched floor", round(min(floors), 6) if floors else None)
                    for k in COMPARATORS[arm]:
                        vals = [r["saved_"+k] for r in sub if r["saved_"+k] is not None]
                        ratios = [r["saved_"+k]/(r["hit"]+r["saved_"+k]) for r in sub
                                  if r["saved_"+k] is not None]
                        print(" ", k, "wins", sum(r["win_"+k] for r in sub),
                              "common earlier/tied/later", sum(v > 0 for v in vals), vals.count(0),
                              sum(v < 0 for v in vals), "median saved", med("saved_"+k),
                              "median %", round(median(ratios)*100, 2) if ratios else None)


def plot(rows, path):
    import matplotlib.pyplot as plt

    names = {"mul": "Multiplication", "sub": "Subtraction", "x2y2": "Sum of squares"}
    styles = {"full": ("Full EDL", "#007C60"), "B1": ("One-block EDL", "#1967B3"),
              "LS0": ("Smoothed SGD", "#A44722"), "LS400": ("Switch at 400", "#8E627D"),
              "SGD": ("Plain SGD", "#59657A")}
    ink = "#182D47"
    fig, axes = plt.subplots(3, 2, figsize=(13, 9.2), sharex="col")
    fig.subplots_adjust(top=.795, bottom=.15, left=.145, right=.965, hspace=.33, wspace=.13)
    fig.text(.04, .936, "How soon does each method reach 99%?", color=ink, fontsize=21, weight="bold")
    fig.text(.04, .893, "Four paired seeds per setting   /   Each dot is one run. The columns use different update scales.",
             color=ink, fontsize=11)
    for j, frac in enumerate(FRACTIONS):
        column = [r for r in rows if r["fraction"] == frac]
        highest = max(r["hit"] or 0 for r in column)
        tick = next(t for t in (100, 200, 250, 500, 1000, 1500) if highest <= 5*t)
        edge = ((highest+tick-1)//tick)*tick
        miss = edge+.65*tick
        axes[0, j].text(0, 1.29, f"{frac:.0%} of input pairs for training",
                        transform=axes[0, j].transAxes, fontsize=14, weight="bold", color=ink)
        for i, op in enumerate(OPS):
            ax = axes[i, j]
            ax.set_title(names[op], loc="left", fontsize=11, color=ink, weight="bold", pad=6)
            ax.axvspan(miss-.28*tick, miss+.28*tick, color="#F9EDE2")
            ax.set_ylim(4.5, -.5)
            ax.set_xlim(-.05*tick, miss+.28*tick)
            ax.set_yticks(range(5), [label if not j else "" for label, _ in styles.values()])
            ticks = list(range(0, edge+1, tick))
            ax.set_xticks([*ticks, miss], [*(f"{v:,}" for v in ticks), "Miss"])
            for y, (arm, (_, color)) in enumerate(styles.items()):
                sub = [r for r in column if r["op"] == op and r["arm"] == arm]
                for r in sub:
                    ax.scatter(r["hit"] or miss, y + .145*(r["seed"]-2.5), s=35, zorder=3,
                               color=color, edgecolors="white", linewidth=.55)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#DDE4EC", linewidth=.8)
            ax.tick_params(length=0, pad=6, colors=ink, labelsize=10)
        axes[-1, j].set_xlabel("Optimizer updates", color=ink, labelpad=8)
    fig.text(.04, .037, "A hit requires three consecutive validation checks at 99% by update 6,000. "
             "Retention is checked separately 200 updates later.", color=ink, fontsize=10.5)
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--csv", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("choose an alphanumeric replay tag")
    rows = [row for r in load(args.tag) for row in summarize(r)]
    report(rows)
    if args.csv:
        with (FOLDER / (PREFIX+args.tag+".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.plot:
        plot(rows, FOLDER / (PREFIX+args.tag+".png"))


if __name__ == "__main__":
    main()
