"""Plan 18. Cross layer allocation and time structure, then scramble local directions."""
import argparse
import copy
import json
from datetime import datetime, timezone

import torch
from torch.nn.utils import parameters_to_vector as flat

from component_ablation import GRID, ablate, apply_velocity, image, project, run
from direction_controls import cosine, random_perpendicular, rescale

ROOT = image.ROOT / "results" / "structure"
PREFIX = "v1_add97f20_a25_m9_u201-400_t4000_valhalf_C-Q_GF-GT-LF-LT_E-H-O-EHO_s7001-7016"
SEEDS = tuple(range(7001, 7017))
LAYERS = "EHO"
Q = "perpendicular"
# G/L: global or layerwise. F/T: fresh or time-consistent map.
MAPS = ("GF", "GT", "LF", "LT")
MASKS = ("E", "H", "O", "EHO")
ARMS = ("control", Q, *MAPS, *MASKS)
OFFSET = 2_000_000
LAGS = (1, 10, 50, 100)


def widths(model):
    emb, w1, b1, w2, b2 = model.parameters()
    return (emb.numel(), w1.numel()+b1.numel(), w2.numel()+b2.numel())


def remap(source, gradient, rng, mapping=None):
    """A signed permutation is an isometry until we restore perpendicularity."""
    if mapping is None:
        indices = torch.randperm(source.numel(), device=source.device, generator=rng)
        signs = torch.empty_like(source).bernoulli_(.5, generator=rng).mul_(2).sub_(1)
        mapping = indices, signs
    indices, signs = mapping
    shuffled = source.index_select(0, indices)*signs
    return rescale(project(gradient, shuffled)[1], source.norm()), mapping


def scramble(g, q, sizes, mask, rng):
    pieces = []
    for name, grad, part, generator in zip(LAYERS, g.split(sizes), q.split(sizes), rng, strict=True):
        if name in mask:
            along, residual, _ = project(grad, part)
            part = along + random_perpendicular(grad, residual.norm(), generator)
        pieces.append(part)
    return torch.cat(pieces)


def geometry(x):
    unit = torch.nn.functional.normalize(x, dim=1)
    return unit @ unit.T


def temporal(gram, reference):
    # All ordered off-diagonal pairs. The zero first visit is excluded upstream.
    n = len(gram)
    def off(x):
        return (x.sum()-x.diagonal().sum())/(n*(n-1))
    return torch.stack([off(gram.abs()), off((gram-reference).abs()),
                        *(gram.diagonal(lag).mean() for lag in LAGS)])


def checks(g, source, applied, sizes, arm):
    errors = [cosine(g, applied).abs()]
    for grad, q, v in zip(g.split(sizes), source.split(sizes), applied.split(sizes), strict=True):
        if arm in MASKS:
            errors.append((cosine(grad, q)-cosine(grad, v)).abs())
        elif arm in ("LF", "LT"):
            errors.append(cosine(grad, v).abs())
    return torch.stack(errors).max()


class Structure:
    def __init__(self, seed):
        self.seed = seed
        self.reference = []
        self.stats = {}
        self.grams = {}
        self.current = None

    def begin(self, arm, model):
        self.current = arm
        self.sizes = widths(model)
        self.groups = self.sizes if arm.startswith("L") else (sum(self.sizes),)
        self.maps = [None]*len(self.groups)
        # Pair the first draw in each fresh/fixed contrast. Use independent streams
        # per layer so a single-layer ablation shares its draws with EHO.
        self.rng = [torch.Generator(device=next(model.parameters()).device)
                    .manual_seed(OFFSET*(i+1)+self.seed) for i in range(3)]
        self.vectors, self.targets, self.errors = [], [], []

    def observe(self, g, source, applied):
        arm = self.current
        if arm == Q:
            self.reference.append(source)
        self.vectors.append(applied)
        self.targets.append(torch.stack([v.norm() for v in source.split(self.sizes)]))
        self.errors.append(checks(g, source, applied, self.sizes, arm))
        if len(self.vectors) == GRID["add"][2]-GRID["add"][1]:
            self.finish()
        return applied

    def finish(self):
        arm = self.current
        stream = torch.stack(self.vectors)
        goal = torch.stack(self.targets)
        layers = stream.split(self.sizes, dim=1)
        lengths = torch.stack([x.norm(dim=1) for x in layers], dim=1)
        assert lengths[0].max().item() == goal[0].max().item() == 0
        assert goal[1:].min().item() > 0
        relative = (lengths[1:].norm(dim=1)/goal[1:].norm(dim=1)-1).abs()
        if arm not in ("GF", "GT"):
            relative = torch.cat((relative, (lengths[1:]/goal[1:]-1).abs().flatten()))
        stats = dict(norm_max=relative.max().item(), angle_max=torch.stack(self.errors).max().item(),
                     energy=(lengths.square().sum(0)/lengths.square().sum()).tolist())
        for label, x in zip(("all", *LAYERS), (stream, *layers), strict=True):
            gram = geometry(x[1:])
            if arm == Q:
                self.grams[label] = gram
            stats[label] = temporal(gram, self.grams[label]).tolist()
        self.stats[arm] = stats
        self.vectors.clear()

    def adjust(self, i, grad, v):
        return v

    def __call__(self, model, velocity, fork, scratch, plain_step, echo_step, arm, lr, rho):
        if self.current != arm:
            self.begin(arm, model)
        if arm == Q or arm in MASKS:
            def change(g, q):
                v = q if arm == Q else scramble(g, q, self.sizes, arm, self.rng)
                return self.observe(g, q, v)
            return ablate(model, velocity, fork, scratch, plain_step, echo_step, Q,
                          lr, rho, transform=change)

        source = self.reference[len(self.vectors)]
        saved = [p.clone() for p in model.parameters()]
        incoming = flat(velocity)
        plain_step(model, velocity)
        base = flat(velocity)
        g = base-image.MOM*incoming
        pieces = []
        for i, (q, grad) in enumerate(zip(source.split(self.groups), g.split(self.groups), strict=True)):
            v, mapping = remap(q, grad, self.rng[i], self.maps[i])
            if arm.endswith("T") and len(self.vectors) > 0:
                self.maps[i] = mapping
            pieces.append(self.adjust(i, grad, v))
        chosen = base + self.observe(g, source, torch.cat(pieces))
        apply_velocity(model, saved, velocity, chosen, lr, rho)


class AdditionTail:
    """Replay the identical smoothed full batch. Check first interval of every arm."""
    def __init__(self):
        self.graph = None
        self.checked = 0

    def __call__(self, model, velocity, step, steps):
        if self.graph is None:
            self.model = copy.deepcopy(model)
            self.v = [v.clone() for v in velocity]
            self.state = list(self.model.parameters()) + self.v
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for t in steps[:3]:
                    step(self.model, self.v, t)
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                for t in steps[:5]:
                    step(self.model, self.v, t)
        assert len(steps) == 50 and steps.start > 400
        actual = list(model.parameters()) + velocity
        torch._foreach_copy_(self.state, actual)
        for _ in range(10):
            self.graph.replay()
        if steps.start == 401:
            for t in steps:
                step(model, velocity, t)
            assert torch.equal(flat(actual), flat(self.state)), "tail differs from eager steps"
            self.checked += 1
        torch._foreach_copy_(actual, self.state)


def trial(seed):
    experiment = Structure(seed)
    tail = AdditionTail()
    row = run("add", seed, None, ARMS, experiment, extra_echo=MASKS, tail=tail)
    row.update(structure=experiment.stats, tail_checks=tail.checked)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("use an alphanumeric tag")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ROOT.mkdir(exist_ok=True)
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                started=datetime.now(timezone.utc).isoformat(), grid=GRID["add"], seeds=SEEDS,
                arms=ARMS, offset=OFFSET, lags=LAGS, deterministic=True,
                precision=torch.get_float32_matmul_precision())
    print(meta, flush=True)
    with (ROOT / (PREFIX+args.tag+".jsonl")).open("x") as f:
        print(json.dumps(meta), file=f, flush=True)
        for seed in SEEDS:
            row = trial(seed)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f, flush=True)
            print(seed, [a["hit"] for a in row["arms"].values()],
                  datetime.now().isoformat(timespec="seconds"), flush=True)


if __name__ == "__main__":
    main()
