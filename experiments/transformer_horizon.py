"""Experiment 13. Check selected echo combinations over the full window on untouched seeds."""
import argparse
import json
import torch
from datetime import datetime, timezone

from transformer_instability import ALL, BITS, FOLDER, SITES, tf, trajectory

LATE = "v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_solo-0-5-19-25-74-81-127_full0025_s8201-4"
PAIR = "v1_add97f30_tf128h4ff512_lr001wd1_b90-98_u1001-1200_a25_pair10_s8201-4"
SEEDS = (8201, 8202, 8203, 8204)
MASKS = (0, ALL, *BITS, 5, 19, 25, 81, 74)
WINDOW = tf.STOP-tf.FREEZE


def run(seed, pair):
    source, data = tf.setup(seed)
    states, prefix, _ = tf.warm(source, data)
    arms = []
    cases = [(10, tf.ALPHA)] if pair else [(i, tf.ALPHA) for i in MASKS]+[(ALL, tf.SMALL)]
    for m, alpha in cases:
        a = trajectory(source, data, states, m, alpha, steps=WINDOW, trace_full=False)
        arms.append(a)
        p = a["curve"][-1]
        print(seed, m, alpha, p["step"], p.get("correct"), flush=True)
    return dict(seed=seed, warm=prefix[-1], size=len(data[0]), arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--pair", action="store_true", help="only the post-hoc position and attention output pair")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("choose an alphanumeric tag")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    FOLDER.mkdir(exist_ok=True)
    meta = dict(config=tf.CONFIG, sites=SITES, seeds=SEEDS, masks=MASKS, small=tf.SMALL, steps=WINDOW,
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                precision=torch.get_float32_matmul_precision(), deterministic=True,
                started=datetime.now(timezone.utc).isoformat())
    if args.pair:
        meta.update(masks=[10], small=None)
    with (FOLDER/((PAIR if args.pair else LATE)+args.tag+".jsonl")).open("x") as f:
        print(json.dumps(meta), file=f, flush=True)
        for seed in SEEDS:
            print(json.dumps(run(seed, args.pair), allow_nan=False, separators=(",", ":")), file=f, flush=True)


if __name__ == "__main__":
    main()
