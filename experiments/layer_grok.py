"""Plan 10. Layer ablations in the delayed EDL window on modular addition."""
import argparse
import copy
import json

import torch
import torch.nn.functional as F

from window_grok import CONFIG, NAMES, ROOT, STEP, Trial, schedule
from loo_toy import LOOTrainer
from models import ModMLP

MASKS = ("E", "H", "O", "EH", "EO", "HO", "EHO")
CONTROLS = {"LS0": 0, "LS200": 200, "LS400": 400, "SGD2": 0}
GRID = ("LS0", "E", "HO", "LS200", "H", "EO", "SGD2", "O", "EH", "LS400", "EHO")
VERSION = "v1_add97_f20_a25_lr1wd02_m9_u201-400_ls30lr2wd01_grid"


class MaskedEcho:
    """Full batch SGD with immediate attribution only in the specified groups."""

    def __init__(self, model, x, y, buf, mask):
        self.model, self.x, self.buf = model, x, buf
        self.p = dict(zip(NAMES, model.parameters(), strict=True))
        self.target = F.one_hot(y, model.fc2.out_features).to(self.p["w1"])
        self.u = {}
        for group, (key, p) in zip("EHHOO", self.p.items(), strict=True):
            if group in mask:
                shape = (2, p.size(1)) if key == "emb" else p.shape
                self.u[key] = p.new_zeros(len(x), *shape)
        if "emb" in self.u:
            self.same = (x[:, :1] == x[:, 1:]).unsqueeze(2).to(self.p["emb"])

    def forward_layer(self, layer, i, inputs):
        out = layer(inputs)
        if "w" + i in self.u:
            correction = torch.bmm(self.u["w" + i], inputs.unsqueeze(2)).squeeze(2)
            out.add_(correction + self.u["b" + i], alpha=-.25)
        return out

    def backward_layer(self, i, delta):
        grad = delta @ self.p["w" + i]
        if "w" + i in self.u:
            correction = torch.bmm(delta.unsqueeze(1), self.u["w" + i]).squeeze(1)
            grad.add_(correction, alpha=-.25)
        return grad

    @torch.no_grad()
    def step(self):
        x, m, u = self.x, self.model, self.u
        e = m.emb(x)
        if "emb" in u:
            # A repeated operand reads the sum of its two stored contributions.
            e.add_(u["emb"] + self.same * u["emb"].flip(1), alpha=-.25)
        e = e.flatten(1)
        h = self.forward_layer(m.fc1, "1", e)
        a = h.relu()
        z = self.forward_layer(m.fc2, "2", a)
        dz = z.softmax(1) - self.target
        dh = self.backward_layer("2", dz) * (h > 0)
        de = self.backward_layer("1", dh).view(len(x), 2, -1)
        demb = torch.zeros_like(self.p["emb"])
        demb.index_add_(0, x.flatten(), de.flatten(0, 1))
        grads = dict(emb=demb, w1=dh.T @ e, b1=dh.sum(0), w2=dz.T @ a, b2=dz.sum(0))
        for key, p in self.p.items():
            velocity = self.buf[key].mul_(.9).add_(grads[key] / len(x))
            p.mul_(.98).sub_(velocity)

        gain = -1. / ((1. - .9) * len(x))
        if "emb" in u:
            u["emb"].mul_(.98).add_(de, alpha=gain)
        for i, delta, inputs in (("1", dh, e), ("2", dz, a)):
            if "w" + i in u:
                scaled = gain * delta
                u["w" + i].mul_(.98).addcmul_(scaled.unsqueeze(2), inputs.unsqueeze(1))
                u["b" + i].mul_(.98).add_(scaled)


class LayerTrial(Trial):
    def __init__(self, seed, name):
        self.mask = name if name in MASKS else ""
        self.tuned = name == "SGD2"
        super().__init__(seed)

    def plain(self, ls):
        if not self.tuned:
            return super().plain(ls)
        self.model.zero_grad(set_to_none=True)
        F.cross_entropy(self.model(self.x), self.y).backward()
        with torch.no_grad():
            for p, v in zip(self.model.parameters(), self.buf.values(), strict=True):
                v.mul_(.9).add_(p.grad)
                p.mul_(.98).add_(v, alpha=-2.)

    def record(self):
        super().record()
        # Include the embedding and small correction terms separately.
        dense = extra = 0
        if "E" in self.mask:
            extra += 7 * 256
        for group, din, dout in (("H", 256, 512), ("O", 512, 97)):
            if group in self.mask:
                dense += din * dout
                extra += 6 * dout + 2 * din
        base = (256 * 512 + 512 * 97) * (6 * self.step * len(self.x) +
                2 * (self.step // STEP) * (len(self.x) + len(self.val)))
        active = self.active * len(self.x)
        self.rows[-1].update(affine_G=(base + 7 * active * dense) / 1e9,
                             modeled_G=(base + active * (7 * dense + extra)) / 1e9)


def run(seed, name):
    torch.cuda.reset_peak_memory_stats()
    t = LayerTrial(seed, name)
    start = CONTROLS.get(name, 200)
    for _ in range(start // STEP):
        t.block()
    echo_bytes = 0
    if t.mask:
        t.echo = MaskedEcho(t.model, t.x, t.y, t.buf, t.mask)
        echo_bytes = sum(v.nbytes for v in t.echo.u.values())
        for _ in range(200 // STEP):
            t.block()
        t.echo = None
    spec = schedule(start, 200 if t.mask else 0, "sgd" if t.tuned else "ls")
    result = t.finish(spec, 4000, True)
    result.update(name=name, mask=t.mask, echo_bytes=echo_bytes,
                  peak_bytes=torch.cuda.max_memory_allocated(),
                  window_ms=(t.rows[7]["sec"] - t.rows[3]["sec"]) * 5)
    return result


def check(steps=3, extended=False):
    """Compare each group with dense per-example autograd, including tied rows."""
    torch.manual_seed(42)
    x = torch.tensor([[0, 0], [1, 2], [2, 1], [2, 2], [5, 6]], device="cuda")
    y = x.sum(1) % 7
    dtype = torch.get_default_dtype()
    # Start both precisions from the identical FP32 draw.
    torch.set_default_dtype(torch.float32)
    try:
        base = ModMLP(7, 8, 12).to(device=x.device, dtype=dtype)
    finally:
        torch.set_default_dtype(dtype)
    errors = {}
    for mask in ("", *MASKS):
        model = copy.deepcopy(base)
        buf = {k: (torch.randn_like(p, dtype=torch.float32) * .01).to(p)
               for k, p in zip(NAMES, model.parameters())}
        trainer = MaskedEcho(model, x, y, buf, mask)
        params = [p.detach().clone() for p in model.parameters()]
        speeds = [v.clone() for v in buf.values()]
        refs = [p.new_zeros(len(x), *p.shape) for p in params]
        if mask == "EHO":
            old = LOOTrainer(copy.deepcopy(base), x, y, lr=1., wd=.02, opt="sgd",
                             mode="loo", alpha=.25, chunk=3)
            old.mom = {k: v.clone() for k, v in buf.items()}
        diffs, scaled = [], []

        def compare(actual, expected):
            error = (actual.detach() - expected.detach()).abs()
            diffs.append(error.max())
            if extended:
                scaled.append((error / (1 + expected.detach().abs())).max())

        for _ in range(steps):
            gradients = []
            for j, pair in enumerate(x):
                point = [(p - .25 * u[j]).requires_grad_() for p, u in zip(params, refs)]
                logits = torch.func.functional_call(base, dict(zip(dict(base.named_parameters()), point)),
                                                    (pair[None],))
                gradients.append(torch.autograd.grad(F.cross_entropy(logits, y[j:j+1]), point))
            trainer.step()
            if mask == "EHO":
                old.step()
            for i, (key, group) in enumerate(zip(NAMES, "EHHOO")):
                g = torch.stack([row[i] for row in gradients])
                speeds[i] = .9 * speeds[i] + g.mean(0)
                params[i] = .98 * params[i] - speeds[i]
                compare(trainer.p[key], params[i])
                compare(buf[key], speeds[i])
                assert (key in trainer.u) == (group in mask)
                if group in mask:
                    refs[i] = .98 * refs[i] - 10 * g / len(x)
                    actual = trainer.u[key]
                    if key == "emb":
                        actual = torch.stack([torch.zeros_like(params[i]).index_add_(0, pair, v)
                                              for pair, v in zip(x, actual)])
                    compare(actual, refs[i])
                if mask == "EHO":
                    compare(trainer.p[key], old.P[key])
                    compare(buf[key], old.mom[key])
                    compare(trainer.u[key], old.U[key])
        error = torch.stack(diffs).max().item()
        if extended:
            normalized = torch.stack(scaled).max().item()
            assert normalized < (2e-5 if base.fc1.weight.dtype == torch.float32 else 1e-10), (mask, normalized)
            errors[mask or "empty"] = dict(absolute=error, normalized=normalized)
        else:
            assert error < 2e-5, (mask, error)
            errors[mask or "empty"] = error
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "run", "verify"))
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("use an alphanumeric replay tag")
    torch.set_num_threads(1)
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                precision=torch.get_float32_matmul_precision(),
                config={**CONFIG, "chunk": "full", "masks": MASKS, "controls": CONTROLS},
                max_errors=check())
    print(meta, flush=True)
    if args.mode == "check":
        return
    folder = ROOT / "results" / "layers"
    folder.mkdir(exist_ok=True)
    if args.mode == "verify":
        meta["five_step_fp32"] = check(5, extended=True)
        torch.set_default_dtype(torch.float64)
        try:
            meta["five_step_fp64"] = check(5, extended=True)
        finally:
            torch.set_default_dtype(torch.float32)
        with (folder / f"{VERSION}{args.tag}_check_p7_d8_h12_s42.json").open("x") as f:
            json.dump(meta, f, indent=2)
        print(meta, flush=True)
        return
    paths = [folder / f"{VERSION}{args.tag}_s{s}-{s+3}.jsonl" for s in (13, 17)]
    if any(p.exists() for p in paths):
        parser.error("use a new --tag for replay")
    for name in GRID:
        t = LayerTrial(0, name)
        if t.mask:
            t.echo = MaskedEcho(t.model, t.x, t.y, t.buf, t.mask)
        for _ in range(8):
            if t.echo is None:
                t.plain(name == "LS0")
            else:
                t.echo.step()
        del t
    for first, path in zip((13, 17), paths):
        with path.open("x") as f:
            print(json.dumps({"meta": meta}), file=f, flush=True)
            for seed in range(first, first + 4):
                k = ((seed - 13) * 3) % len(GRID)
                for name in GRID[k:] + GRID[:k]:
                    row = run(seed, name)
                    print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
                    r = row["hit"] or row["last"]
                    print(seed, name, row["good"], r["update"], round(r["sec"], 3),
                          round(row["window_ms"], 3), flush=True)


if __name__ == "__main__":
    main()
