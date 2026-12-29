"""Post-hoc Experiment 14 replay of the earliest successful frozen seed in Experiment 12."""
import json

from echo_limits import FOLDER, STEM, args_for, metadata, selection, tf
from limit_transfer import run

SEED = 8004


def reference_name(cap):
    return STEM+f"_local-global-frozen_c{cap:g}_v100_t30000_d500_reference_s{SEED}"


def compare_prior(record):
    meta, *prior = map(json.loads, (tf.FOLDER/(tf.PREFIX+".jsonl")).read_text().splitlines())
    assert meta["config"] == tf.CONFIG
    expected = min((p for p in prior if p["arms"]["frozen"]["hit"] is not None),
                   key=lambda p: p["arms"]["frozen"]["hit"])
    assert expected["seed"] == record["seed"] == SEED
    for key in ("curve", "hit", "test", "failure"):
        assert record["arms"]["frozen"][key] == expected["arms"]["frozen"][key]


def main():
    tag = args_for(__doc__)
    cap, _ = selection(tag)
    path = FOLDER/(reference_name(cap)+tag+".json")
    if path.exists():
        raise FileExistsError(path)
    meta = dict(**metadata(), cap=cap, seed=SEED)
    record = run(SEED, cap, None)
    with path.open("x") as f:
        json.dump(dict(meta=meta, record=record), f, allow_nan=False, separators=(",", ":"))
    compare_prior(record)
    print("Frozen trajectory, hit and delayed test reproduced.")


if __name__ == "__main__":
    main()
