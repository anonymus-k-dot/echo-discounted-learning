"""Plan 17. Replay perpendicular EDL magnitudes with two alternative directions."""
import argparse
import json
from datetime import datetime, timezone

import torch
from torch.nn.utils import parameters_to_vector as flat

from component_ablation import GRID, ablate, apply_velocity, image, project, run

ROOT = image.ROOT / "results" / "directions"
PREFIX = "v1_C-B1-Q-R-M_global_a25_m9_add97f20_u201-400_t4000_s6001-6016_mnist1k-10k_u41-160_201-400_e50_s6001-6008_valhalf"
ARMS = ("control", "B1", "perpendicular", "random", "matched")
SEEDS = {name: tuple(range(6001, 6017 if name == "add" else 6009)) for name in GRID}
FIELDS = ("g", "q", "total", "q_cos", "r", "r_cos", "m", "m_cos")
OFFSET = 1_000_000


def cosine(a, b):
    return a.dot(b)/(a.norm()*b.norm()).clamp_min(1e-30)


def rescale(v, norm):
    # If a positive target cannot be matched, reject the run in the norm audit.
    length = v.norm()
    return v * (norm / torch.where(length > 0, length, torch.ones_like(length)))


def random_perpendicular(g, radius, generator):
    draw = torch.randn(g.shape, device=g.device, dtype=g.dtype, generator=generator)
    return rescale(project(g, draw)[1], radius)


class Replay:
    """One matched seed and window. Retain only scalars from the Q trajectory."""

    def __init__(self, seed, device):
        self.generator = torch.Generator(device=device).manual_seed(OFFSET + seed)
        self.reference = []
        self.observed = {"random": [], "matched": []}

    def record(self, g, q):
        self.reference.append(torch.stack((g.norm(), q.norm(), (g+q).norm(), cosine(g, q))))

    def __call__(self, model, velocity, fork, scratch, plain_step, echo_step, arm, lr, rho):
        if arm == "perpendicular":
            return ablate(model, velocity, fork, scratch, plain_step, echo_step,
                          arm, lr, rho, self.record)

        observations = self.observed[arm]
        target = self.reference[len(observations)]
        saved = [p.clone() for p in model.parameters()]
        momentum = image.MOM * flat(velocity)
        plain_step(model, velocity)
        base = flat(velocity)
        g = base - momentum
        if arm == "random":
            vector = random_perpendicular(g, target[1], self.generator)
            chosen = base + vector
        else:
            vector = rescale(g, target[2])
            chosen = base + (vector - g)  # Preserve the exact plain velocity at unit scale.
        observations.append(torch.stack((vector.norm(), cosine(g, vector))))
        apply_velocity(model, saved, velocity, chosen, lr, rho)

    def pack(self):
        blocks = [torch.stack(rows) for rows in (self.reference, *self.observed.values())]
        return dict(zip(FIELDS, torch.cat(blocks, dim=1).T.tolist(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("use an alphanumeric tag")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ROOT.mkdir(exist_ok=True)
    path = ROOT / (PREFIX + args.tag + ".jsonl")
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                started=datetime.now(timezone.utc).isoformat(), grid=GRID, seeds=SEEDS,
                arms=ARMS, random_offset=OFFSET, precision=torch.get_float32_matmul_precision(),
                deterministic=True)
    print(meta, flush=True)
    raw = image.mnist("cpu")
    with path.open("x") as f:
        print(json.dumps(meta), file=f, flush=True)
        for name, seeds in SEEDS.items():
            for seed in seeds:
                replay = Replay(seed, "cuda")
                row = run(name, seed, raw, ARMS, replay)
                row["norms"] = replay.pack()
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f, flush=True)
                print(name, seed, [a["hit"] for a in row["arms"].values()],
                      datetime.now().isoformat(timespec="seconds"), flush=True)


if __name__ == "__main__":
    main()
