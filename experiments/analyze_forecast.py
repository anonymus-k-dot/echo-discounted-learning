"""Audit the prospective forecast and recompute discrimination and within-setting evidence."""
import argparse
import csv
import itertools
import json
import math
from datetime import datetime

import numpy as np

from predict_benefit import (BENEFIT, EVAL, EVAL_SEEDS, FOLDER, K, MODELS, NEW_SEEDS, RECHECK,
                             RIDGE, benefit, fitted, forecast, grid, load, path_for, recheck_grid, spec)

NAMES = (*MODELS, "setting")


def outcome(row, name, evaluation):
    a, cfg = row["arms"][name], row["cfg"]
    counts = a["counts"]
    every, pc, nv = cfg["every"], cfg["threshold"], row["nval"]
    assert all(isinstance(v, int) and 0 <= v <= nv for v in counts)
    hit = next((i*every for i in range(3, len(counts)+1)
                if min(counts[i-3:i])*100 >= pc*nv and i*every <= cfg["deadline"]), None)
    assert a["hit"] == hit
    end = cfg["deadline"] if hit is None else hit+cfg["delay"]
    if a["failure"] is not None:
        assert a["failure"] == (len(counts)+1)*every <= end
        assert not a["retained"] and a["test"] is None
        return
    assert len(counts)*every == end
    assert a["retained"] == (hit is not None and counts[-1]*100 >= pc*nv)
    if evaluation and hit is not None:
        assert 0 <= a["test"] <= row["ntest"]
        assert a["test_pass"] == (100*a["test"] >= pc*row["ntest"])
    else:
        assert a["test"] is None and a["test_pass"] is None


def verify(row, evaluation):
    assert row["cfg"] == spec(row["case"])
    image = row["case"]["op"] == "mnist"
    size = row["case"]["size"]
    train = size if image else int(97*97*(size/100))
    rest = 97**2-train
    expected = (train, 10000, 10000) if image else (train, (rest+1)//2, rest//2)
    assert (row["ntrain"], row["nval"], row["ntest"]) == expected
    assert set(row["arms"]) == {"control", "B1"}
    for name in row["arms"]:
        outcome(row, name, evaluation)
    b, c = row["arms"]["B1"], row["arms"]["control"]
    prefix = row["cfg"]["start"]//row["cfg"]["every"]
    assert b["counts"][:prefix] == c["counts"][:prefix]
    assert row["benefit"] == benefit(row["arms"])
    assert all(math.isfinite(v) for v in row["features"].values())


def audit(tag, recheck=False):
    data = {}
    for mode in ("calibrate", "forecast", "evaluate"):
        meta, rows = load(path_for(mode, tag, recheck))
        assert meta["mode"] == mode and meta["sample"] == K and meta["ridge"] == RIDGE
        assert meta["benefit_percent"] == BENEFIT and meta["deterministic"]
        cases = recheck_grid() if recheck and mode != "calibrate" else grid(mode == "calibrate")
        assert [r["case"] for r in rows] == meta["cases"] == cases
        times = [datetime.fromisoformat(v) for v in [meta["started"]]+[r["saved"] for r in rows]]
        assert times == sorted(times)
        if data:
            # In one process the next stage can start on the previous save's clock tick.
            # Evaluation also loads and checks the entire forecast file before any branch.
            assert previous <= times[0] and previous < times[1]
        previous = times[-1]
        data[mode] = meta, rows
    _, cal = data["calibrate"]
    meta, forecasts = data["forecast"]
    _, results = data["evaluate"]
    for r in cal:
        verify(r, False)
    assert fitted(cal) == meta["models"]
    if recheck:
        assert meta["models"] == load(path_for("forecast", tag))[0]["models"]
        assert meta["started"] > load(path_for("evaluate", tag))[1][-1]["saved"]
    report = []
    for p, r in zip(forecasts, results, strict=True):
        verify(r, True)
        assert set(p) == {"case", "cfg", "ntrain", "nval", "ntest", "features", "scores", "saved"}
        assert all(p[k] == r[k] for k in p if k not in ("saved", "scores"))
        assert p["scores"] == forecast(meta["models"], cal, p)
        assert all(math.isfinite(v) for v in p["scores"].values())
        b, c = r["arms"]["B1"], r["arms"]["control"]
        saved = 1-b["hit"]/c["hit"] if b["hit"] and c["hit"] else None
        report.append(dict(**r["case"], ntrain=r["ntrain"], label=r["benefit"],
                           confirmed=benefit(r["arms"], test=True), B1=b["hit"], control=c["hit"],
                           B1_retained=b["retained"], control_retained=c["retained"],
                           B1_test=b["test"], control_test=c["test"], ntest=r["ntest"],
                           B1_failure=b["failure"], control_failure=c["failure"],
                           prefork=bool(c["hit"] and c["hit"] <= r["cfg"]["start"]),
                           saved=saved, **p["scores"], **{"feature_"+k: v for k,v in p["features"].items()}))
    return report


def metrics(values, labels):
    scores, pos = np.asarray(values), np.asarray(labels, dtype=bool)
    pred = scores > 0
    tp = int((pred & pos).sum())
    tn = int((~pred & ~pos).sum())
    p = int(pos.sum())
    n = len(pos)-p
    auc = ba = None
    if p and n:
        delta = scores[pos, None]-scores[None, ~pos]
        auc = float(((delta > 0)+.5*(delta == 0)).mean())
        ba = .5*(tp/p+tn/n)
    return dict(n=len(pos), positives=p, predicted=int(pred.sum()), tp=tp, fp=n-tn,
                tn=tn, fn=p-tp, balanced=ba, auc=auc)


def within(scores, labels):
    """Each row is a setting, each column is one shared seed. Count ties in half units."""
    x, y = np.asarray(scores), np.asarray(labels, dtype=bool)
    assert x.shape == y.shape and x.ndim == 2
    pairs = int(sum(row.sum()*(len(row)-row.sum()) for row in y))
    perms = np.array(list(itertools.permutations(range(x.shape[1]))))
    tally = np.zeros(len(perms), dtype=np.int64)
    if not pairs:
        return dict(pairs=0, auc=None, p=None)
    for s, positive in zip(x, y):
        winners, losers = np.flatnonzero(positive), np.flatnonzero(~positive)
        concordance = (s[:, None] > s[None, :])*2 + (s[:, None] == s[None, :])
        for i in winners:
            for j in losers:
                tally += concordance[perms[:, i], perms[:, j]]
    return dict(pairs=pairs, auc=float(tally[0]/(2*pairs)), p=float((tally >= tally[0]).mean()))


def metric(rows, name, label="label"):
    return metrics([r[name] for r in rows], [r[label] for r in rows])


def stats(rows):
    domains = {"pooled": rows, "operations": [r for r in rows if r["op"] != "mnist"],
               "sub": [r for r in rows if r["op"] == "sub"],
               "x2y2": [r for r in rows if r["op"] == "x2y2"],
               "mnist": [r for r in rows if r["op"] == "mnist"],
               "after_fork": [r for r in rows if not r["prefork"]]}
    result = {key: {m: metric(part, m) for m in NAMES} for key, part in domains.items()}
    result["test_confirmed"] = {m: metric(rows, m, "confirmed") for m in NAMES}
    groups = [[r for r in rows if r["seed"] == seed] for seed in EVAL_SEEDS]
    matrix = lambda field: np.array([[r[field] for r in group] for group in groups]).T
    result["within"] = {m: within(matrix(m), matrix("label")) for m in NAMES}
    result["leave_one_seed_out"] = {str(seed): metric([r for r in rows if r["seed"] != seed], "geometry")
                                    for seed in EVAL_SEEDS}
    pooled, ops = result["pooled"], result["operations"]
    keys = [part["geometry"] for part in (pooled, ops)]
    result["transfer_pass"] = (all(a["balanced"] is not None and a["balanced"] >= .70
                                   and a["auc"] >= .75 for a in keys) and
                               all(pooled["geometry"]["balanced"]-pooled[m]["balanced"] >= .05-1e-12
                                   for m in ("basic", "domain")))
    w = result["within"]["geometry"]
    result["individual_pass"] = w["auc"] is not None and w["auc"] >= .65 and w["p"] <= .05
    return result


def replicate(rows):
    shape = (len(NEW_SEEDS), 4)
    scores = -np.array([r["geometry"] for r in rows]).reshape(shape).T
    labels = np.array([r["label"] for r in rows]).reshape(shape).T
    result = within(scores, labels)
    varying = sum(0 < int(x.sum()) < len(x) for x in labels)
    result.update(varying=varying, benefits=labels.sum(1).tolist(),
                  replicated=varying >= 2 and result["auc"] >= .65 and result["p"] <= .05)
    return result


def plot(rows, result, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    teal, grey = "#087269", "#8c94a3"
    fig, (ax, counts) = plt.subplots(1, 2, figsize=(11.4, 7.3), gridspec_kw={"width_ratios": [3, 1]})
    fig.subplots_adjust(top=.77, bottom=.14, left=.205, right=.98, wspace=.04)
    fig.text(.04, .93, "Can training gradients predict a 20% EDL gain?", fontsize=18, weight="bold")
    fig.text(.04, .88, "Each point is a saved forecast. Scores above zero predict a benefit.", fontsize=11)
    labels = [f"{op} · {n}%" for op in ("Subtraction", "Sum of squares") for n in (20, 30, 40, 50)]
    labels += [f"MNIST {n} · {w}" for n in ("1k", "10k") for w in ("early", "direct")]
    for axis in (ax, counts):
        axis.set_ylim(11.6, -.6)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0)
        for i in range(0, 12, 2):
            axis.axhspan(i-.5, i+.5, color="#f2f5f8", zorder=-2)
        for i in (3.5, 7.5):
            axis.axhline(i, lw=1, color="#c1cbd3")
    ax.set_yticks(range(12), labels)
    ax.axvline(0, ls="--", color="#3c4750", lw=1.4)
    ax.set_xlabel("Geometry score", labelpad=9)
    counts.set_xlim(0, 2)
    counts.set_xticks([])
    counts.set_yticks([])
    counts.text(.5, -.85, "Predicted", weight="bold", ha="center")
    counts.text(1.5, -.85, "Observed", weight="bold", ha="center")
    for i in range(12):
        group = rows[i::12]
        for j, r in enumerate(group):
            ax.scatter(r["geometry"], i+(j-3.5)*.085, s=32, color=teal if r["label"] else grey,
                       marker="o" if r["label"] else "x", linewidths=1.35)
        counts.text(.5, i, f"{sum(r['geometry'] > 0 for r in group)}/8", va="center", ha="center")
        counts.text(1.5, i, f"{sum(r['label'] for r in group)}/8", va="center", ha="center",
                    color=teal, weight="bold")
    handles = [Line2D([], [], marker=m, ls="", color=c, label=l) for m, c, l in
               (("o", teal, "Benefit observed"), ("x", grey, "Criterion missed"))]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.03, .865), ncol=2, frameon=False)
    fig.text(.04, .032, "Eight seeds per setting. Each row uses the same seed order from top to bottom.",
             fontsize=10)
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--recheck", action="store_true", help="audit or export the separate reverse ranking test")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("choose an alphanumeric tag")
    rows = audit(args.tag, args.recheck)
    if args.recheck:
        result = replicate(rows)
        print("Reverse ranking on fresh seeds", result)
    else:
        result = stats(rows)
        for panel in ("pooled", "operations", "within"):
            for model, metrics_row in result[panel].items():
                print(panel, model, metrics_row)
        print("Transfer passed", result["transfer_pass"], "individual passed", result["individual_pass"])
    if args.export:
        stem = (RECHECK if args.recheck else EVAL)+args.tag
        with (FOLDER/(stem+".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        with (FOLDER/(stem+".json")).open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2)
        if not args.recheck:
            plot(rows, result, FOLDER/(stem+".png"))


if __name__ == "__main__":
    main()
