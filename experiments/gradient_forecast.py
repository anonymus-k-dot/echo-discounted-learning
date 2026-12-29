"""Experiment 15. Training-only per-example gradient geometry and prospective classification."""
import math

import numpy as np
import torch
from torch.nn import functional as F

K = 512
RIDGE = .1
GEOMETRY = ("log_coherence", "mean_cos", "conflict", "negative", "rank", "participation")
BASIC = ("image", "size", "start", "accuracy", "log_loss", "log_rms")
MODELS = {"geometry": GEOMETRY, "domain": ("image",), "basic": BASIC, "combined": BASIC+GEOMETRY}


@torch.no_grad()
def gram(model, x, y):
    """Exact factor contraction for these two ReLU MLPs. Each row is one example."""
    modular = hasattr(model, "emb")
    a = model.emb(x).flatten(1) if modular else x
    layers = (model.fc1, model.fc2) if modular else model.lins
    inputs = []
    for i, layer in enumerate(layers):
        inputs.append(a)
        a = layer(a)
        if i+1 < len(layers):
            a = a.relu()
    delta = a.softmax(1)-F.one_hot(y, a.shape[1])
    result = torch.zeros((len(x), len(x)), device=x.device, dtype=torch.float64)
    for i in reversed(range(len(layers))):
        left, right = inputs[i].double(), delta.double()
        result.add_((left @ left.T + 1)*(right @ right.T))
        if i or modular:
            delta = delta @ layers[i].weight
            if i:
                delta *= inputs[i] > 0
    if modular:
        # Two operands can read a shared row in either position, including twice.
        e = delta.view(len(x), 2, -1).double()
        for j in range(2):
            for k in range(2):
                same = x[:, j, None] == x[None, :, k]
                result.add_((e[:, j] @ e[:, k].T)*same)
    return result


def geometry(g):
    n = len(g)
    d = g.diagonal()
    assert n > 1 and torch.isfinite(g).all() and d.min() > 0
    c = g/(d.sqrt()[:, None]*d.sqrt()[None, :])
    off = c[~torch.eye(n, device=g.device, dtype=torch.bool)]
    vals = ((g.sum()/d.sum()).clamp_min(1e-30).log(), off.mean(), (off < 0).double().mean(),
            (-off).clamp_min(0).mean(), n/c.square().sum(), d.sum().square()/(n*d.square().sum()))
    return dict(zip(GEOMETRY, torch.stack(vals).tolist(), strict=True))


@torch.no_grad()
def features(model, x, y, seed, start):
    gen = torch.Generator().manual_seed(seed+150000)
    indices = torch.randperm(len(y), generator=gen)[:K].to(x.device)
    assert len(indices) == K
    g = gram(model, x[indices], y[indices])
    logits = model(x)
    loss = F.cross_entropy(logits.double(), y).item()
    return dict(**geometry(g), image=int(not hasattr(model, "emb")), size=len(x), start=start,
                accuracy=(logits.argmax(1) == y).double().mean().item(),
                log_loss=math.log(max(loss, 1e-30)), log_rms=.5*math.log(g.diagonal().mean().item()))


def fit(rows, labels, fields):
    """Fit with class-balanced mean squared loss on the calibration rows only."""
    x = np.array([[r[k] for k in fields] for r in rows], dtype=float)
    y = np.where(np.asarray(labels), 1., -1.)
    assert len(y) == len(x) and set(y) == {-1., 1.}
    mean, std = x.mean(0), x.std(0)
    std[std < 1e-14] = 1.
    z = np.column_stack((np.ones(len(x)), (x-mean)/std))
    w = np.where(y > 0, .5/(y > 0).sum(), .5/(y < 0).sum())
    penalty = np.eye(z.shape[1])*RIDGE
    penalty[0, 0] = 0
    coeff = np.linalg.solve((z.T*w) @ z + penalty, (z.T*w) @ y)
    return dict(fields=list(fields), mean=mean.tolist(), std=std.tolist(),
                intercept=float(coeff[0]), weights=coeff[1:].tolist())


def predict(model, row):
    return model["intercept"] + sum(w*(row[k]-m)/s for k, w, m, s in zip(
        model["fields"], model["weights"], model["mean"], model["std"], strict=True))
