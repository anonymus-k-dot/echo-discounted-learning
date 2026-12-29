"""Audit the paired transformer mask runs, loss traces and same-step transplants."""
import argparse
import csv
import json
import math
from statistics import median

from transformer_instability import ALL, BITS, EDGES, FOLDER, FRESH, PREFIX, SITES, STEPS, names, tf
from transformer_splice import SPLICE
from transformer_horizon import LATE, MASKS, PAIR, SEEDS, WINDOW

LONG_CSV = "v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_solo-0-5-10-19-25-74-81-127_full0025_s8201-4"


def high(correct, n):
    return correct is not None and correct*100 >= 99*n


def status(row):
    if row["discounted"] is None:
        return "discounted"
    if row["ordinary"] is None:
        return "ordinary"
    if not row["state"]:
        return "state"


def score(arm, size, steps=STEPS):
    curve = arm["curve"]
    assert 1 <= len(curve) <= steps
    for i, row in enumerate(curve, 1):
        assert row["step"] == tf.FREEZE+i
        if status(row):
            assert i == len(curve)
        if row["discounted"] is not None:
            assert 0 <= row["discounted"] < math.inf
            if row["ordinary"] is not None:
                assert 0 <= row["ordinary"] < math.inf and 0 <= row["correct"] <= size
    last = curve[-1]
    fail = status(last)
    assert fail or len(curve) == steps
    drop = next((p["step"] for p in curve if p.get("correct") is not None
                 and not high(p["correct"], size)), None)
    return dict(failure=last["step"] if fail else None, reason=fail, drop=drop,
                final_correct=last.get("correct"), intact=not fail and high(last.get("correct"), size))


def minimal(failed):
    return sorted(m for m in failed if not any(j != m and j & m == j for j in failed))


def switches(failed, bit):
    off = [i for i in range(ALL+1) if not i & bit]
    added = sum(m not in failed and (m | bit) in failed for m in off)
    prevented = sum(m in failed and (m | bit) not in failed for m in off)
    return added, prevented


def audit(tag):
    meta, *runs = map(json.loads, (FOLDER/(PREFIX+tag+".jsonl")).read_text().splitlines())
    source = json.loads((FOLDER/(SPLICE+tag+".json")).read_text())
    assert source["source"] == meta and meta["config"] == tf.CONFIG
    assert meta["sites"] == list(SITES) and meta["steps"] == STEPS and meta["small"] == tf.SMALL
    assert meta["seeds"] == list(tf.SEEDS) and meta["fresh"] == list(FRESH)
    assert tuple(r["seed"] for r in runs) == tf.SEEDS+FRESH
    _, *prior = map(json.loads, (tf.FOLDER/(tf.PREFIX+".jsonl")).read_text().splitlines())
    warm = {r["seed"]: r["arms"]["frozen"]["curve"][tf.FREEZE//tf.EVERY] for r in prior}
    panels, rows = [], []
    for r, follow in zip(runs, source["records"], strict=True):
        seed, n = r["seed"], r["size"]
        assert seed == follow["seed"] and n == 2822 and high(r["warm"]["train"], n)
        if seed in tf.SEEDS:
            assert r["warm"] == warm[seed]
        masks = range(ALL+1) if seed in tf.SEEDS else EDGES
        paths = {(a["mask"], a["alpha"], a["unit"]): a for a in r["arms"]}
        grid = {(m, tf.ALPHA, False) for m in masks} | {(ALL, tf.SMALL, False), (ALL, tf.ALPHA, True)}
        assert set(paths) == grid and len(paths) == len(r["arms"])
        scores = {}
        empty = paths[0, tf.ALPHA, False]["curve"][0]
        for (m, alpha, unit), a in paths.items():
            assert all(a["curve"][0][k] == v for k, v in empty.items())
            s = score(a, n)
            rows.append(dict(seed=seed, mask=m, sites="+".join(names(m)), alpha=alpha, unit=unit, **s))
            if m == ALL:
                assert all(x[2] == 0 for x in a["curve"][0]["local"].values())
                assert all(tuple(p["local"]) == SITES for p in a["curve"])
            if alpha == tf.ALPHA and not unit:
                scores[m] = s
            else:
                assert s["intact"]
        assert scores[0]["intact"] and scores[ALL]["failure"]
        failed = {m for m, s in scores.items() if s["failure"]}
        full = paths[ALL, tf.ALPHA, False]
        history = full["first"]
        for name in SITES:
            assert 0 < history[name]["gain"] <= history[name]["max_scale"]*1.0001
        steps, hybrids = follow["steps"], follow["hybrids"]
        for i, step in enumerate(steps):
            assert step["step"] == tf.FREEZE+i+1
            for name, mask in (("full", ALL), ("frozen", 0)):
                ref = paths[mask, tf.ALPHA, False]["curve"][i]
                assert all(ref[k] == v for k, v in step[name].items())
        assert steps[-1]["step"] == scores[ALL]["drop"]
        assert len(hybrids) == ALL+1 and hybrids[ALL] == steps[-1]["full"]
        assert hybrids[0] == steps[-1]["frozen"] and high(hybrids[0]["correct"], n)
        assert all(0 <= h["correct"] <= n and 0 <= h["ordinary"] < math.inf for h in hybrids)
        bad = {m for m, h in enumerate(hybrids) if not high(h["correct"], n)}
        panels.append(dict(seed=seed, failed=failed, scores=scores, bad=bad, history=history,
                           local=full["curve"][1]["local"], before=full["curve"][len(steps)-1]["local"],
                           weights=steps[-1]["layers"], hybrids=hybrids))
        print(seed, "drop", scores[ALL]["drop"], "failure", scores[ALL]["failure"],
              "failed", len(failed), "of", len(scores), "minimal", minimal(failed) if seed in tf.SEEDS else "-",
              "bad splices", len(bad), "minimal", minimal(bad))
    shared = set.intersection(*(p["failed"] for p in panels[:4]))
    intact = set.intersection(*({m for m, s in p["scores"].items() if s["intact"]} for p in panels[:4]))
    assert minimal(shared) == [5, 19, 25, 32, 81]
    assert [m for m in intact if m.bit_count() == max(i.bit_count() for i in intact)] == [74]
    print("minimal shared failures", minimal(shared), "intact", sorted(intact))
    return panels, rows


def horizon(tag):
    meta, *records = map(json.loads, (FOLDER/(LATE+tag+".jsonl")).read_text().splitlines())
    assert meta["config"] == tf.CONFIG and meta["steps"] == WINDOW and meta["small"] == tf.SMALL
    assert meta["sites"] == list(SITES) and tuple(meta["masks"]) == MASKS
    assert tuple(r["seed"] for r in records) == SEEDS == tuple(meta["seeds"])
    rows = []
    for r in records:
        assert r["size"] == 2822 and high(r["warm"]["train"], r["size"])
        arms = r["arms"]
        assert [(a["mask"], a["alpha"]) for a in arms] == [(i, tf.ALPHA) for i in MASKS]+[(ALL, tf.SMALL)]
        for a in arms:
            assert not a["unit"] and a["curve"][0] == arms[0]["curve"][0]
            s = score(a, r["size"], WINDOW)
            if a["mask"] == 0 or a["alpha"] == tf.SMALL:
                assert s["intact"]
            rows.append(dict(seed=r["seed"], mask=a["mask"], sites="+".join(names(a["mask"])),
                             alpha=a["alpha"], unit=False, **s))
    pair, *replays = map(json.loads, (FOLDER/(PAIR+tag+".jsonl")).read_text().splitlines())
    assert pair == dict(meta, masks=[10], small=None, started=pair["started"])
    for r, replay in zip(records, replays, strict=True):
        assert all(replay[k] == r[k] for k in ("seed", "size", "warm"))
        a, = replay["arms"]
        assert a["mask"] == 10 and a["alpha"] == tf.ALPHA and not a["unit"]
        assert a["curve"][0] == r["arms"][0]["curve"][0]
        rows.append(dict(seed=r["seed"], mask=10, sites="+".join(names(10)), alpha=tf.ALPHA,
                         unit=False, **score(a, r["size"], WINDOW)))
    for mask in MASKS+(10,):
        print("window", mask, [r["failure"] or r["final_correct"] for r in rows
                               if r["mask"] == mask and r["alpha"] == tf.ALPHA])
    return rows


def summarize(panels):
    result = []
    for name, bit in zip(SITES, BITS):
        added, prevented = zip(*(switches(p["failed"], bit) for p in panels[:4]))
        data = dict(site=name, added=sum(added), prevented=sum(prevented))
        for key, half in (("original", panels[:4]), ("fresh", panels[4:])):
            data[key+"_solo"] = sum(bit in p["failed"] for p in half)
            data[key+"_rescue"] = sum(p["scores"][ALL ^ bit]["intact"] for p in half)
            data[key+"_transplant"] = sum(bit in p["bad"] for p in half)
            data[key+"_reversion"] = sum(ALL ^ bit not in p["bad"] for p in half)
        data["solo_finite_drop"] = sum(bit not in p["failed"] and p["scores"][bit]["drop"] is not None
                                       for p in panels)
        data["solo_trigger"] = min(data["original_solo"], data["fresh_solo"]) >= 3
        data["gain"] = median(p["history"][name]["gain"] for p in panels)
        data["relative_weights"] = median(p["history"][name]["relative"] for p in panels)
        data["relative_output"] = median(p["local"][name][2] for p in panels)
        data["relative_before_drop"] = median(p["before"][name][2] for p in panels)
        for metric in ("raw", "scaled", "distance"):
            data[metric] = median(p["weights"][name][metric] for p in panels)
        result.append(data)
        print(name, {k: "%.4g" % v if isinstance(v, float) else v for k, v in data.items() if k != "site"})
    return result


def plot(panels, table, late, path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, (bar, short, long, swap) = plt.subplots(1, 4, figsize=(12, 5.2),
            gridspec_kw={"width_ratios": [3.7, 4, 2, 4]})
    fig.subplots_adjust(top=.71, bottom=.22, left=.165, right=.98, wspace=.22)
    labels = ["Token embedding", "Position embedding", "Attention QKV", "Attention output",
              "Feed-forward input", "Feed-forward output", "Readout"]
    colors = ["#dbe6e6", "#d76540", "#e6ac32", "#6c579a"]
    fig.text(.036, .91, "Where transformer training breaks down", fontsize=18, weight="bold")
    fig.text(.036, .84, "Each square is one seed. The 200-update runs use four new seeds.", fontsize=11)
    for ax, title in zip((bar, short, long, swap),
                         ("First correction", "Solo echo · 10 updates", "Solo · 200", "Weight swap · first drop")):
        ax.set_title(title, fontsize=11, pad=12, weight="bold")
        ax.set_ylim(6.55, -.55)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    bar.set_yticks(range(7), labels)
    bar.tick_params(axis="y", length=0, pad=8)
    bar.set_xlim(0, .076)
    for ax, count in ((short, 8), (long, 4), (swap, 8)):
        ax.set_xlim(-.5, count-.5)
        if count == 8:
            ax.axvline(3.5, color="#667483", lw=1)
    def tile(ax, x, y, index):
        ax.scatter(x, y, color=colors[index], s=340, marker="s", edgecolors="none")
    for i, (row, bit) in enumerate(zip(table, BITS)):
        value = row["relative_output"]*100
        bar.barh(i, value, height=.5, color="#16787d")
        bar.text(value+.001, i, f"{value:.4f}%", va="center", fontsize=9)
        for j, p in enumerate(panels):
            s = p["scores"][bit]
            tile(short, j, i, 1 if s["failure"] else 2 if s["drop"] else 0)
            tile(swap, j, i, 3 if bit in p["bad"] else 0)
        for j, s in enumerate(r for r in late if r["mask"] == bit):
            tile(long, j, i, 1 if s["failure"] else 2 if s["drop"] else 0)
    legend = ["Passed", "Nonfinite", "Finite, fell below 99%", "Swap took accuracy below 99%"]
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, legend)],
               loc="lower center", bbox_to_anchor=(.5, .075), frameon=False, ncol=4)
    fig.text(.036, .035, "Bars show median local output change at update 1,002. Seed order within each panel is ascending.",
             fontsize=10)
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
    panels, rows = audit(args.tag)
    table = summarize(panels)
    late = horizon(args.tag)
    if args.csv:
        for stem, records in ((PREFIX+"_runs", rows), (PREFIX+"_layers", table), (LONG_CSV, late)):
            with (FOLDER/(stem+args.tag+".csv")).open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
    if args.plot:
        plot(panels, table, late, FOLDER/(PREFIX+args.tag+".png"))


if __name__ == "__main__":
    main()
