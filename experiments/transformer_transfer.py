"""Experiment 12. Test a full-history EDL window after freezing Adam's second moment."""
import argparse
import json
import math
import time
from datetime import datetime, timezone

import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector as flat, vector_to_parameters

from window_grok import ROOT, modular
from models import ModTransformer
from echo_layers import EchoCtx, EchoTable, EchoTransformer

FOLDER = ROOT / "results" / "transformer"
PREFIX = "v1_add97f30_tf128h4ff512_AdamW-Frozen-EDL_a25-0025_u1001-1200_lr001wd1_b90-98_v100_t30000_d500_s8001-8004"
SEEDS = (8001, 8002, 8003, 8004)
ARMS = ("frozen", "EDL", "small", "AdamW")
SMALL = .0025
FREEZE, STOP, EVERY, LIMIT, DELAY = 1000, 1200, 100, 30000, 500
LR, WD, MOM, BETA, EPS, ALPHA = .001, 1., .9, .98, 1e-8, .25
CONFIG = dict(p=97, fraction=.3, width=128, heads=4, hidden=512, lr=LR, wd=WD, mom=MOM,
              beta=BETA, eps=EPS, alpha=ALPHA, freeze=FREEZE, stop=STOP, every=EVERY,
              limit=LIMIT, delay=DELAY)


class ReadoutTransformer(EchoTransformer):
    """Only the '=' query can affect the logits of this single-layer network."""
    def __init__(self, source):
        layer, = source.layers
        super().__init__(source.p, source.d, source.h, layer.fc1.out_features)
        self.to(source.tok)
        self.ctx = EchoCtx()
        for mod in self.echo_modules():
            mod.ctx = self.ctx
        with torch.no_grad():
            for p, original in zip(self.parameters(), source.parameters(), strict=True):
                p.copy_(original)

    def forward(self, x):
        b, d, h = len(x), self.d, self.h
        t = torch.cat((x, x.new_full((b, 1), self.p)), dim=1)
        r = self.tok(t) + self.pos(torch.arange(3, device=x.device).expand(b, 3))
        q, k, v = self.qkv(r).view(b, 3, 3, h, d//h).unbind(2)
        scores = (q[:, -1:] * k).sum(-1) / math.sqrt(d//h)
        att = scores.transpose(1, 2).reshape(-1, 3).softmax(-1).view(b, h, 3)
        pooled = (att.transpose(1, 2).unsqueeze(-1) * v).sum(1).reshape(b, d)
        last = r[:, -1] + self.o(pooled)
        return self.unembed(last + self.fc2(F.relu(self.fc1(last))))


class Frozen:
    """Historical heavy-ball update with Adam variance bias correction only."""
    def __init__(self, model, freeze=FREEZE):
        self.params = list(model.parameters())
        self.weights = flat(self.params).detach()
        vector_to_parameters(self.weights, self.params)
        self.m = torch.zeros_like(self.weights)
        self.v = torch.zeros_like(self.weights)
        self.clock = torch.zeros(1, dtype=torch.long, device=self.weights.device)
        self.bc = self.weights.new_tensor([1-BETA**i for i in range(1, freeze+1)])
        self.pre = None

    def scale(self, correction):
        return 1 / ((self.v / correction).sqrt()+EPS)

    def freeze(self):
        self.pre = self.scale(self.bc[-1])
        self.scales = {id(p): z.view_as(p) for p, z in zip(self.params,
                       self.pre.split([p.numel() for p in self.params]), strict=True)}

    @torch.no_grad()
    def step(self):
        g = flat([p.grad for p in self.params])
        pre = self.pre
        if pre is None:
            self.v.mul_(BETA).addcmul_(g, g, value=1-BETA)
            pre = self.scale(self.bc.index_select(0, self.clock))
            self.clock.add_(1)
        self.m.mul_(MOM).add_(g)
        self.weights.mul_(1-LR*WD).add_(-LR*(1-MOM)*pre*self.m)


class History:
    """Use the native echo hooks and all-example views, avoiding indexed copies."""
    def __init__(self, model, size, optimizer, alpha=ALPHA):
        self.mods = model.echo_modules()
        self.pc = optimizer.scales
        self.ctx = model.ctx
        self.ctx.src = slice(None)
        self.ctx.alpha = alpha
        for mod in self.mods:
            mod.setup(self.ctx, size)

    @property
    def nbytes(self):
        return sum(t.nbytes for mod in self.mods for t in (mod.U, getattr(mod, "Ub", None))
                   if t is not None)

    @torch.no_grad()
    def update(self):
        # Hooks already contain the 1/N factor from the mean loss.
        for mod in self.mods:
            inputs, delta = mod.fac
            if isinstance(mod, EchoTable):
                mod.U.mul_(1-LR*WD).addcmul_(self.pc[id(mod.P)][inputs], delta, value=-LR)
            else:
                grad = torch.bmm(delta.transpose(1, 2), inputs)
                mod.U.mul_(1-LR*WD).addcmul_(self.pc[id(mod.weight)], grad, value=-LR)
                del grad
                if mod.Ub is not None:
                    mod.Ub.mul_(1-LR*WD).addcmul_(self.pc[id(mod.bias)], delta.sum(1), value=-LR)
            mod.fac = None

    def release(self):
        for mod in self.mods:
            mod.U = mod.Ub = None


def update(model, x, y, opt, history=None):
    model.zero_grad(set_to_none=True)
    model.ctx.active = model.ctx.capture = history is not None
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    model.ctx.active = model.ctx.capture = False
    opt.step()
    if history is not None:
        history.update()


class Replay:
    """Record one update with tensor-valued optimizer state after a real warm-up."""
    def __init__(self, action):
        self.action = action
        self.graph = None

    def advance(self, count):
        if self.graph is None:
            assert count >= 3
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.action()
            torch.cuda.current_stream().wait_stream(side)
            count -= 3
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                self.action()
        for _ in range(count):
            self.graph.replay()


def optimizer(model, adam):
    if adam:
        return torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD,
                                 betas=(MOM, BETA), eps=EPS, fused=True, capturable=True)
    return Frozen(model)


@torch.no_grad()
def read(model, data, step):
    x, y, val, vy, _, _ = data
    train = model(x)
    logits = model(val)
    losses = (F.cross_entropy(train.double(), y).item(), F.cross_entropy(logits.double(), vy).item())
    if not all(map(math.isfinite, losses)):
        return None
    return dict(step=step, train=(train.argmax(1) == y).sum().item(),
                validation=(logits.argmax(1) == vy).sum().item(),
                train_loss=losses[0], val_loss=losses[1])


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def warm(source, data):
    model = ReadoutTransformer(source)
    opt = Frozen(model)
    x, y = data[:2]
    curve = [read(model, data, 0)]
    start = stamp()
    replay = Replay(lambda: update(model, x, y, opt))
    for t in range(EVERY, FREEZE+1, EVERY):
        replay.advance(EVERY)
        row = read(model, data, t)
        assert row is not None, "nonfinite shared warmup"
        curve.append(row)
    duration = stamp()-start
    assert opt.clock.item() == FREEZE
    return (opt.weights, opt.m, opt.v), curve, duration


def restore(model, states):
    opt = Frozen(model)
    torch._foreach_copy_([opt.weights, opt.m, opt.v], list(states))
    opt.freeze()
    return opt


def train(source, data, arm, prefix):
    x, y, _, vy, xt, yt = data
    adam = arm == "AdamW"
    model = ReadoutTransformer(source)
    if adam:
        opt = optimizer(model, True)
        curve, elapsed, begin = [read(model, data, 0)], 0., 0
    else:
        states, rows, elapsed = prefix
        opt = restore(model, states)
        curve, begin = rows.copy(), FREEZE
        assert read(model, data, FREEZE) == rows[-1]
    assert all(p["validation"]*100 < 99*len(vy) for p in curve)
    streak = 0
    hit = delayed = failure = None
    echo_bytes = 0
    peak_start = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = stamp()
    alpha = {"EDL": ALPHA, "small": SMALL}.get(arm)
    history = History(model, len(x), opt, alpha) if alpha is not None else None
    if history is not None:
        echo_bytes = history.nbytes
    replay = Replay(lambda: update(model, x, y, opt, history))
    after = None
    for t in range(begin+EVERY, LIMIT+DELAY+1, EVERY):
        if history is None:
            replay.advance(EVERY)
        else:
            for u in range(t-EVERY+10, t+1, 10):
                replay.advance(10)
                if not torch.isfinite(opt.weights).all().item():
                    failure = u
                    break
            if failure is not None:
                break
        row = read(model, data, t)
        if row is None:
            failure = t
            break
        curve.append(row)
        if t == STOP and not adam:
            after = opt.weights.clone()
            if history is not None:
                del replay
                history.release()
                history = None
                replay = Replay(lambda: update(model, x, y, opt))
        streak = streak+1 if row["validation"]*100 >= 99*len(vy) else 0
        if hit is None and streak == 3:
            hit = t
        if t % 10000 == 0:
            print(arm, t, row["train"], row["validation"], flush=True)
        if hit is not None and t == hit+DELAY:
            with torch.no_grad():
                test = model(xt)
                assert torch.isfinite(test).all().item()
                delayed = (test.argmax(1) == yt).sum().item()
            break
        if hit is None and t == LIMIT:
            break
    seconds = elapsed+stamp()-start
    return dict(curve=curve, hit=hit, test=delayed, failure=failure, seconds=seconds,
                echo_bytes=echo_bytes, extra_peak_bytes=torch.cuda.max_memory_allocated()-peak_start), after


def setup(seed):
    torch.manual_seed(seed)
    x, y, rest, labels = modular(97, "add", .3, seed)
    val, xt = rest.chunk(2)
    vy, yt = labels.chunk(2)
    return ModTransformer(97).cuda(), (x, y, val, vy, xt, yt)


def run(seed):
    source, data = setup(seed)
    prefix = warm(source, data)
    print(seed, "warm", prefix[1][-1], flush=True)
    arms, weights = {}, {}
    order = ARMS if seed % 2 else ARMS[::-1]
    for arm in order:
        arms[arm], weights[arm] = train(source, data, arm, prefix)
        a = arms[arm]
        print(seed, arm, a["hit"], a["test"], a["failure"], round(a["seconds"], 2), flush=True)
    ref = weights["frozen"]
    relative = {arm: ((weights[arm]-ref).norm()/ref.norm()).item()
                for arm in ("EDL", "small") if ref is not None and weights[arm] is not None}
    return dict(seed=seed, ntrain=len(data[1]), nval=len(data[3]), ntest=len(data[5]),
                prefix_seconds=prefix[2], relative_change=relative, arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("choose an alphanumeric tag")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    FOLDER.mkdir(exist_ok=True)
    from transformer_screen import load
    if load(args.tag) != SMALL:
        parser.error("screen did not select the registered secondary discount")
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                started=datetime.now(timezone.utc).isoformat(), config=CONFIG, seeds=SEEDS,
                arms=ARMS, secondary=SMALL, precision=torch.get_float32_matmul_precision(), deterministic=True)
    print(meta, flush=True)
    with (FOLDER/(PREFIX+args.tag+".jsonl")).open("x") as f:
        print(json.dumps(meta), file=f, flush=True)
        for seed in SEEDS:
            print(json.dumps(run(seed), allow_nan=False, separators=(",", ":")), file=f, flush=True)


if __name__ == "__main__":
    main()
