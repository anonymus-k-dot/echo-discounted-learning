"""Plan 12. Repeated, interleaved B1 vs conventional full-batch training."""
import argparse
import json
from datetime import datetime, timezone

import torch

from factor_grok import AnalyticTrial, CONFIG, Factored, ROOT, VERSION, check, check_plain, run, warmup

GRID = ("B1", "LS0", "LS400", "SGD2", "LS200")
SEEDS = tuple(range(1001, 1009))
REPEATS = 5
FOLDER = ROOT / "results" / "repeat"
PREFIX = VERSION + "_analytic_B1_LS0-200-400_SGD2_s1001-1008_r5"


def order():
    for r in range(REPEATS):
        offset = (3*r) % len(SEEDS)
        for seed in SEEDS[offset:] + SEEDS[:offset]:
            # Reverse on alternate seeds to vary which methods run consecutively.
            methods = GRID if seed % 2 else GRID[::-1]
            i = (seed - SEEDS[0] + 2*r) % len(GRID)
            for pos, name in enumerate(methods[i:] + methods[:i], 1):
                yield r+1, seed, pos, name


def check_work(path):
    """Rebuild the dense part of each checkpoint from untimed operator counts."""
    from torch.utils.flop_counter import FlopCounterMode
    from analyze_repeats import read

    data = read(path)
    ops = {}

    def count(label, action):
        with FlopCounterMode(display=False) as counter:
            action()
        ops[label] = {str(k): v for k, v in counter.get_flop_counts()["Global"].items()}
        return sum(ops[label].get("aten." + key, 0) for key in ("mm", "addmm", "bmm"))

    trial = AnalyticTrial(SEEDS[0], "B1")
    for _ in range(4):
        trial.block()
    trial.echo = Factored(trial.model, trial.x, trial.y, trial.buf, "B1")
    trial.echo.step()
    active = count("b1", trial.echo.step)
    trial.echo = None
    plain = count("plain", lambda: trial.plain(False))
    smoothed = count("smoothed", lambda: trial.plain(True))
    evaluation = count("train_val", trial.record)
    assert plain == smoothed and active > plain > 0 and evaluation > 0
    total = 0
    for rounds in data.values():
        for grid in rounds.values():
            for run_data in grid.values():
                for point in run_data["rows"]:
                    n, k = point["update"], point["edl"]
                    expected = (n-k)*plain + k*active + (n//50)*evaluation
                    assert abs(expected - point["affine_G"]*1e9) < .01
                    total += 1
    result = dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), seed=SEEDS[0],
                  operator_flops=ops, dense_flops=dict(plain=plain, smoothed=smoothed,
                  b1=active, train_val=evaluation), verified_checkpoints=total)
    with path.with_name(path.stem + "_operators_s1001.json").open("x") as f:
        json.dump(result, f, indent=2)
    print(result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="")
    ap.add_argument("--check-work", action="store_true")
    args = ap.parse_args()
    if args.tag and not args.tag.isalnum():
        ap.error("use an alphanumeric replay tag")
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / (PREFIX + args.tag + ".jsonl")
    torch.set_num_threads(1)
    if args.check_work:
        check_work(path)
        return
    if path.exists():
        ap.error("choose a fresh --tag")
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                precision=torch.get_float32_matmul_precision(), config={**CONFIG, "chunk": "full"},
                errors=check(), plain_error=check_plain(), repeats=REPEATS, seeds=SEEDS,
                methods=GRID, trainer="AnalyticTrial", started=datetime.now(timezone.utc).isoformat())
    print(meta, flush=True)
    warmup(GRID, AnalyticTrial)
    torch.cuda.synchronize()
    with path.open("x") as f:
        print(json.dumps({"meta": meta}), file=f, flush=True)
        for r, seed, pos, name in order():
            row = run(seed, name, True, AnalyticTrial)
            row.update(repeat=r, position=pos)
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=f, flush=True)
            point = row["hit"] or row["last"]
            print(r, seed, name, "pass" if row["good"] else "fail", point["update"],
                  round(point["sec"], 3), round(point["modeled_G"]/1000, 3), flush=True)


if __name__ == "__main__":
    main()
