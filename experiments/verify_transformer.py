"""Experiment 12 diagnostic. Replay the start of the window with the full-token trainer."""
import argparse
import json
import math

import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector as flat, vector_to_parameters

from transformer_transfer import (ALPHA, BETA, CONFIG, EVERY, FOLDER, FREEZE, LR, MOM, PREFIX,
                                  SEEDS, SMALL, WD, History, ReadoutTransformer, Replay,
                                  optimizer, restore, setup, update, warm)
from echo_layers import EchoTrainer, EchoTransformer


def original(data, states, alpha):
    x, y = data[:2]
    model = EchoTransformer(97).cuda()
    vector_to_parameters(states[0].clone(), model.parameters())
    trainer = EchoTrainer(model, x, y, lr=LR, wd=WD, mom=MOM, mode="edl", alpha=alpha,
                          chunk=512, opt="fadam", freeze_at=FREEZE, beta2=BETA)
    trainer.t = FREEZE
    for tensors, values in zip((trainer.buf, trainer.var), states[1:], strict=True):
        pieces = values.split([t.numel() for t in tensors])
        torch._foreach_copy_(tensors, [p.view_as(t) for p, t in zip(pieces, tensors)])
    history = [t for mod in model.echo_modules() for t in (mod.U, getattr(mod, "Ub", None))
               if t is not None]
    checks = []
    for _ in range(10):
        trainer.step()
        with torch.no_grad():
            loss = F.cross_entropy(model(x).double(), y).item()
            groups = dict(weights=list(model.parameters()), momentum=trainer.buf, history=history)
            finite = {k: torch.isfinite(torch.stack([t.norm(p=float("inf")) for t in tensors])).all().item()
                      for k, tensors in groups.items()}
            checks.append(dict(step=trainer.t, loss=loss if math.isfinite(loss) else None, **finite))
            if not math.isfinite(loss) or not all(finite.values()):
                return dict(alpha=alpha, checks=checks, failure=trainer.t), None
    return dict(alpha=alpha, checks=checks, failure=None), flat(model.parameters()).detach()


def optimized(source, data, states, graph):
    model = ReadoutTransformer(source)
    x, y = data[:2]
    opt = optimizer(model, True) if states is None else restore(model, states)
    history = None if states is None else History(model, len(x), opt, SMALL)
    def action():
        update(model, x, y, opt, history)
    if graph:
        Replay(action).advance(10)
    else:
        for _ in range(10):
            action()
    return flat(model.parameters()).detach()


def verify(record):
    seed = record["seed"]
    source, data = setup(seed)
    states, curve, _ = warm(source, data)
    assert curve == record["arms"]["frozen"]["curve"][:FREEZE//EVERY+1]
    primary, _ = original(data, states, ALPHA)
    small, reference = original(data, states, SMALL)
    result = dict(seed=seed, prefix_matches=True, primary=primary, small=small)
    for name, state in (("small", states), ("AdamW", None)):
        eager = optimized(source, data, state, False)
        graph = optimized(source, data, state, True)
        assert torch.isfinite(graph).all() and torch.equal(eager, graph), (seed, name)
        result[name+"_graph_equal"] = True
        if state is not None:
            assert reference is not None
            result["small_relative_error"] = ((reference-graph).norm()/reference.norm()).item()
    print(seed, primary["failure"], small["failure"], result["small_relative_error"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("choose an alphanumeric tag")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path = FOLDER/(PREFIX+"_verify10"+args.tag+".json")
    if path.exists():
        parser.error("choose a new tag")
    meta, *runs = map(json.loads, (FOLDER/(PREFIX+args.tag+".jsonl")).read_text().splitlines())
    assert meta["config"] == CONFIG and meta["secondary"] == SMALL
    assert meta["gpu"] == torch.cuda.get_device_name() and meta["torch"] == str(torch.__version__)
    assert tuple(r["seed"] for r in runs) == SEEDS
    with_results = dict(source=meta, chunk=512, records=[verify(r) for r in runs])
    with path.open("x") as f:
        json.dump(with_results, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
