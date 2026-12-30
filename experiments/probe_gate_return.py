"""Plan 26a. Backward-mask intervention on a fixed B1 trajectory, never applied."""
import argparse
import json
from pathlib import Path

import torch
from factor_grok import Factored, NAMES, ModMLP, analytic_step, target
from data import modular

OUTPUT = Path(__file__).resolve().parents[1] / (
    "results/gate_probe/v1_add97_f20_d128_h512_lr1_wd02_m9_B1a25_u201-400_t225-300-399_first32_allpeers_s0_cpu2_fp32.json"
)
SOURCES = 32
TRACKED = 8
CHECKS = (225, 300, 399)


def inputs(t):
    e = t.model.emb(t.x)
    u = t.u["emb"]
    e.add_(u + t.same * u.flip(1), alpha=-.25)
    return e.flatten(1)


def readout(t, x):
    """Read both factored histories without pushing, unlike backward_layer."""
    h1, h2 = t.hist["1"], t.hist["2"]
    h = h1.correct(t.model.fc1(x), x)
    a = h.relu()
    dz = h2.correct(t.model.fc2(a), a).softmax(1) - t.target
    incoming = h2.correct(dz @ t.p["w2"], dz, backward=True)
    return h, incoming


def before_update(t, sources):
    x = inputs(t)
    h, incoming = readout(t, x)
    h1 = t.hist["1"]
    # History.correct applied to zeros gives -alpha U_i applied to every x_j.
    # Keep the peer's own embedding and other B1 terms fixed throughout.
    masks = []
    for i in range(sources):
        d = h1.deltas[i, 0] * (.98 ** (h1.t - 1))
        change = -.25 * ((x @ h1.inputs[i, 0])[:, None] * d + h1.bias[i])
        flips = (h > 0).to(torch.int8) - (h + change > 0).to(torch.int8)
        flips[i] = 0
        masks.append(flips)
    return x, incoming, masks


def summarize(t, snapshot, sources):
    x, incoming, masks = snapshot
    new_x = inputs(t)[:sources]
    h1 = t.hist["1"]
    h = h1.correct(t.model.fc1(inputs(t)), inputs(t))[:sources]
    direct = h - t.model.fc1(new_x)
    # Include the bias by appending a constant input.
    products = x @ new_x.T + 1.
    n = len(x)
    rows = []
    signal2 = noise2 = 0.
    for i, mask in enumerate(masks):
        difference = mask * incoming
        terms = difference * products[:, i:i+1]
        # Patch the most recent step only. Unit learning rate, 1/n batch mass.
        correction = terms.sum(0) / n
        if i == 0:
            explicit = (difference.T @ x) @ new_x[i] + difference.sum(0)
            torch.testing.assert_close(correction, explicit / n, rtol=1e-4, atol=1e-7)
        # Conditional variance trace of the uniformly sampled peer estimator.
        signal2 += correction.double().square().sum().item()
        noise2 += ((n - 1) * terms.double().square().sum().item() / n**2
                   - correction.double().square().sum().item())
        rows.append(dict(source=i, flipped_gates=mask.count_nonzero().item(),
                         affected_peers=mask.any(1).count_nonzero().item(),
                         return_l2=correction.norm().item(), direct_l2=direct[i].norm().item(),
                         next_gate_flips=((h[i] > 0) != (h[i] + correction > 0)).sum().item()))
    direct2 = direct.double().square().sum().item()
    if not (torch.isfinite(direct).all() and torch.isfinite(incoming).all()):
        raise ValueError("Nonfinite state")
    return dict(flips=sum(r["flipped_gates"] for r in rows),
                comparisons=sources * (n - 1) * h.size(1),
                sources_with_return=sum(r["return_l2"] > 0 for r in rows),
                sources_with_next_flip=sum(r["next_gate_flips"] > 0 for r in rows),
                rms_ratio_to_direct=(signal2 / direct2)**.5 if direct2 else None,
                one_peer_relative_rmse=(max(0., noise2) / signal2)**.5 if signal2 else None,
                rows=rows)


def accumulate(snapshot, velocity, shift, verify):
    """Frozen-path difference between a patched and a factual SGD step."""
    x, incoming, masks = snapshot
    aug = torch.nn.functional.pad(x, (0, 1), value=1.)
    velocity.mul_(.9)
    for i, mask in enumerate(masks):
        j, h = mask.nonzero(as_tuple=True)
        diff = mask[j, h] * incoming[j, h]
        step = torch.zeros_like(velocity[i])
        step.index_add_(0, h, diff[:, None] * aug[j])
        if verify and i == 0:
            torch.testing.assert_close(step, (mask * incoming).T @ aug, atol=2e-6, rtol=1e-4)
        velocity[i].add_(step / len(x))
    shift.mul_(.98).add_(velocity)


def cumulative_summary(t, shift):
    x = inputs(t)
    aug = torch.nn.functional.pad(x[:TRACKED], (0, 1), value=1.)
    direct = t.hist["1"].correct(torch.zeros(len(x), shift.size(1)), x)[:TRACKED]
    h = t.model.fc1(x[:TRACKED]) + direct
    if not torch.isfinite(shift).all():
        raise ValueError("Nonfinite accumulated response")
    values = {}
    for offset in range(TRACKED):
        name = "own" if offset == 0 else f"cyclic{offset}"
        matrices = shift.roll(offset, 0)
        response = torch.bmm(matrices, aug.unsqueeze(-1)).squeeze(-1)
        flips = (h > 0) != (h + response > 0)
        dot = (response * direct).sum(1, keepdim=True)
        perp = response - direct * dot / direct.square().sum(1, keepdim=True).clamp_min(1e-30)
        values[name] = dict(rms_ratio_to_direct=(response.norm()/direct.norm()).item(),
                            pooled_cosine=(dot.sum()/(response.norm()*direct.norm())).item(),
                            perpendicular_l2_fraction=(perp.norm()/response.norm()).item(),
                            next_gate_flips=flips.sum().item(),
                            sources_with_next_flip=flips.any(1).sum().item())
    return values


@torch.no_grad()
def run(track):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    x, y, _, _ = modular(97, "add", .2, 0, device="cpu")
    model = ModMLP(97)
    velocity = {k: torch.zeros_like(p) for k, p in zip(NAMES, model.parameters(), strict=True)}
    labels = target(y, 97, False)
    for _ in range(200):
        analytic_step(model, x, labels, velocity, 1.)
    t = Factored(model, x, y, velocity, "B1")
    report = dict(torch=str(torch.__version__), n=len(x), checkpoints={})
    sources = TRACKED if track else SOURCES
    if track:
        patch_velocity = torch.zeros(sources, 512, 257)
        shift = torch.zeros_like(patch_velocity)
    for update in range(201, 401):
        if track or update in CHECKS:
            snapshot = before_update(t, sources)
        if track:
            accumulate(snapshot, patch_velocity, shift, update in CHECKS)
        t.step()
        if update in CHECKS:
            entry = summarize(t, snapshot, sources)
            if track:
                entry["cumulative"] = cumulative_summary(t, shift)
            report["checkpoints"][str(update)] = entry
        if track or update in CHECKS:
            del snapshot
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--track", action="store_true", help="Run the eight-source momentum follow-up")
    args = parser.parse_args()
    result = run(args.track)
    if args.save:
        output = OUTPUT.with_name(OUTPUT.name.replace("first32", "momentum_first8")) if args.track else OUTPUT
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for step, record in result["checkpoints"].items():
        print(step, {k: v for k, v in record.items() if k != "rows"})
