"""Validate Plan 27 records and score all paired comparisons without retraining."""
import argparse
import csv
import json
from math import sqrt
from statistics import median

import numpy as np

from final_compare import DEV, TEST, GRID, FOLDER, PREFIX, select, work

PRIMARY = ("SAM", "individual", "fresh", "previous", "shared")


def score(run):
    rows = run["rows"]
    hit = fit = None
    streak = 0
    peak = time = 0
    for k, row in enumerate(rows, 1):
        t = k*50
        assert row["step"] == t and row["TF"] == work(run["method"], t)
        assert 0 <= row["val"] <= 3764 and 0 <= row["train"] <= 1881
        assert row["peak"] >= peak and row["sec"] >= time
        peak, time = row["peak"], row["sec"]
        if fit is None and 100*row["train"] >= 99*1881:
            fit = t
        streak = streak+1 if 100*row["val"] >= 99*3764 else 0
        if streak == 3 and hit is None:
            hit = t
    assert run["hit"] == hit
    end = 4000 if hit is None else hit+200
    failure = run["failure"]
    assert (len(rows)*50 == end if failure is None else (len(rows)+1)*50 == failure <= end)
    assert run["elapsed"] >= time and run["peak"] >= peak
    confirm = run["phase"] == "test"
    if confirm and hit and failure is None:
        assert 0 <= run["test"] <= 3764
    else:
        assert run["test"] is None
    success = (hit is not None and failure is None and rows[-1]["val"]*100 >= 99*3764
               and (not confirm or run["test"]*100 >= 99*3764))
    assert success == run["good"]
    point = rows[hit//50-1] if hit else {}
    fixed = next((p for p in rows if p["step"] == 1000), {})
    return dict(seed=run["seed"], method=run["method"], value=run["value"], fit=fit, hit=hit,
                val1000=fixed.get("val"), time1000=fixed.get("sec"), TF1000=fixed.get("TF"),
                lag=hit-fit if hit and fit else None, good=success, failure=failure,
                test=run["test"], final_val=rows[-1]["val"] if not failure else None,
                time=point.get("sec"), TF=point.get("TF"), end_time=run["elapsed"],
                peak_MiB=run["peak"]/2**20, end_step=failure or end)


def load(path):
    with path.open(encoding="utf-8") as f:
        meta, *logs, last = map(json.loads, f)
    assert "finished" in last, "Incomplete study"
    meta = meta["meta"]
    assert meta["grid"] == {k: list(v) for k, v in GRID.items()}
    assert meta["test"] == list(TEST) and meta["dev"] == list(DEV)
    n = len(DEV)*sum(map(len, GRID.values()))
    dev, chosen, confirm = logs[:n], logs[n]["chosen"], logs[n+1:]
    assert select(dev) == chosen
    assert len(confirm) == len(TEST)*len(GRID)
    for rows, seeds, phase in ((dev, DEV, "dev"), (confirm, TEST, "test")):
        for r in rows:
            assert r["phase"] == phase and r["seed"] in seeds
            assert r["position"] == (list(GRID).index(r["method"])-5*seeds.index(r["seed"])) % len(GRID)
            if phase == "test":
                assert r["value"] == chosen[r["method"]]
    data = {name: {r["seed"]: score(r) for r in confirm if r["method"] == name} for name in GRID}
    assert all(set(group) == set(TEST) for group in data.values())
    return meta, [score(r) for r in dev], chosen, data


def interval(values):
    """Paired median savings in %, percentile bootstrap. No interval for a single pair."""
    if not values:
        return None
    v = np.array(values)
    result = dict(median=round(float(np.median(v)), 3))
    if len(v) > 1:
        draws = np.random.default_rng(2700).choice(v, size=(20000, len(v)))
        result["ci95"] = np.percentile(np.median(draws, axis=1), [2.5, 97.5]).round(3).tolist()
    return result


def compare(left, right):
    common, wins, efficient = [], [], []
    for seed in TEST:
        a, b = left[seed], right[seed]
        if a["good"] and (not b["good"] or 10*b["hit"] >= 11*a["hit"]):
            wins.append(seed)
        if a["good"] and b["good"]:
            common.append(seed)
            if a["time"] < b["time"] and a["TF"] < b["TF"]:
                efficient.append(seed)
    savings = {k: interval([100*(1-left[s][k]/right[s][k]) for s in common])
               for k in ("hit", "time", "TF", "peak_MiB")}
    return dict(common=common, material=wins, efficient=efficient, saved=savings)


def wilson(successes, n):
    z = 1.959963984540054
    center = successes + z*z/2
    half = z*sqrt(successes*(1-successes/n) + z*z/4)
    return [round(100*x/(n+z*z), 2) for x in (center-half, center+half)]


def summary(data):
    methods = {}
    for name, by_seed in data.items():
        rows = list(by_seed.values())
        good = [r for r in rows if r["good"]]
        def mid(items, field):
            xs = [r[field] for r in items if r[field] is not None]
            return round(median(xs), 4) if xs else None
        methods[name] = dict(success=len(good), hits=sum(r["hit"] is not None for r in rows),
                             success_pct_ci95=wilson(len(good), len(rows)),
                             at1000=dict(n=sum(r["val1000"] is not None for r in rows),
                                         **{k: mid(rows, k) for k in ("val1000", "time1000", "TF1000")}),
                             final_val=mid(rows, "final_val"),
                             failures=sum(r["failure"] is not None for r in rows),
                             fit=mid(rows, "fit"), fitted=sum(bool(r["fit"]) for r in rows),
                             peak_MiB=mid(rows, "peak_MiB"),
                             retained={k: mid(good, k) for k in ("hit", "lag", "time", "TF", "test")})
    pairs = {a+" vs "+b: compare(data[a], data[b]) for a in ("full", "B1") for b in GRID if a != b}
    return dict(methods=methods, pairs=pairs,
                history=all(len(pairs["full vs "+name]["material"]) >= 7 for name in PRIMARY),
                efficiency=len(pairs["B1 vs LS400"]["efficient"]) >= 7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("Use an alphanumeric replay tag")
    path = FOLDER / (PREFIX+args.tag+".jsonl")
    meta, dev, chosen, data = load(path)
    report = summary(data)
    print("History", report["history"], "B1 efficiency", report["efficiency"])
    for name, row in report["methods"].items():
        print(name, chosen[name], row)
    for name, row in report["pairs"].items():
        print(name, len(row["common"]), len(row["material"]), len(row["efficient"]), row["saved"])
    if args.export:
        with path.with_suffix(".json").open("x", encoding="utf-8") as f:
            json.dump(dict(chosen=chosen, **report), f, indent=2, allow_nan=False)
        with path.with_suffix(".csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["phase", *dev[0]])
            writer.writeheader()
            writer.writerows(dict(phase="dev", **r) for r in dev)
            writer.writerows(dict(phase="test", **r) for group in data.values() for r in group.values())


if __name__ == "__main__":
    main()
