"""Deterministic Plan 25 checks on tiny linear systems. No network training."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


RESULT = Path(__file__).resolve().parents[1] / (
    "results/redundancy/v1_linear_lr0.5_a0.5_m0_wd0_t2-64_copies1-2-4_split1-3_noise0.25.json"
)
RATE, ALPHA = 0.5, 0.5


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)


def relations(sources):
    """Equal source masses and one peer stratum. Return row-space maps."""
    _, ids = np.unique(sources, return_inverse=True)
    z = np.eye(ids.max() + 1)[ids]
    m = z.shape[1]
    s = z @ z.T
    return {"sgd": np.zeros_like(s), "row": np.eye(len(ids)),
            "source": s, "centered": z @ (np.eye(m) - 1 / m) @ z.T}


def trajectory(x, y, weights, relation, steps):
    """Squared error, zero initialization, full batch, no decay or momentum."""
    x, y, weights = map(lambda a: np.asarray(a, dtype=float), (x, y, weights))
    check(weights.sum(), 1.)
    theta, u = np.zeros(x.shape[1]), np.zeros_like(x)
    path = []
    # Independent dual recurrence for the discounted residual.
    kernel = (x @ x.T) * (1 - ALPHA * relation)
    predicted = -y.copy()
    for _ in range(steps):
        shifted = theta - ALPHA * (relation @ u)
        residual = (x * shifted).sum(axis=1) - y
        check(residual, predicted)
        predicted -= RATE * (kernel @ (weights * predicted))
        delta = -RATE * (weights * residual)[:, None] * x
        theta += delta.sum(axis=0)
        u += delta
        check(theta, u.sum(axis=0))
        path.append(theta.copy())
    return np.array(path), u


def report():
    # Unknown fair binary target. Each source reports a bit with error 1/4.
    p = .25
    p_agree = p**2 + (1 - p)**2
    def entropy(prob):
        return -prob * math.log2(prob) - (1 - prob) * math.log2(1 - prob)

    result = {"binary": {"posterior_after_one_or_copy": 1 - p,
                         "posterior_after_two_independent_ones": (1 - p)**2 / p_agree,
                         "gain_bits_copy": 0.,
                         "gain_bits_independent": entropy(p_agree) - entropy(p),
                         "posterior_copy_if_agree_equal_priors": 1 / (1 + p_agree)}}
    checks = {}
    for copies in (1, 2, 4):
        matrices = relations([0] * copies)
        matrices["independent_source"] = relations(range(copies))["source"]
        checks[str(copies)] = {}
        for name, relation in matrices.items():
            path, _ = trajectory(np.ones((copies, 1)), np.ones(copies),
                                 np.ones(copies) / copies, relation, 2)
            extra = {"sgd": 0., "centered": 0., "source": .125}.get(name, .125 / copies)
            check(path[-1, 0], .75 + extra)
            checks[str(copies)][name] = float(path[-1, 0])
    result["identical_rows_step2"] = checks

    # Selectively split A into weights 1:3. Compare every update, not just the end.
    x = np.array([[1., 1.], [1., -1.]])
    ix = [0, 0, 1]
    runs = {}
    for name, relation in relations([0, 1]).items():
        base, _ = trajectory(x, [1., 1.], [.5, .5], relation, 64)
        split, _ = trajectory(x[ix], np.ones(3), [.125, .375, .5],
                              relations(ix)[name], 64)
        difference = float(np.max(np.abs(base - split)))
        if name == "row":
            if difference < .01:
                raise AssertionError("Negative control did not detect row sensitivity")
        else:
            check(base, split)
        target = {"sgd": 1., "row": 2., "source": 2., "centered": 4 / 3}[name]
        check(base[:, 0], target * (1 - (1 - RATE / target)**np.arange(1, 65)))
        check(base[:, 1], 0.)
        runs[name] = {"split_max_abs_change": difference, "step2": base[1].tolist(),
                      "step64": base[-1].tolist(),
                      "fresh_half_squared_loss_step64": float(.5 * (base[-1, 0] - 1)**2)}
    result["two_sources"] = runs
    _, u = trajectory(x, [1., 1.], [.5, .5], relations([0, 1])["centered"], 1)
    centered = relations([0, 1])["centered"] @ u
    check(centered, [[0., .25], [0., -.25]])
    result["centered_echo_after_one"] = centered.tolist()

    # Same input and opposite labels. Ordinary theta cancels by symmetry.
    path, u = trajectory([[1.], [1.]], [1., -1.], [.5, .5],
                         relations([0, 1])["centered"], 64)
    check(path, 0.)
    check(u[0, 0], ((1 + RATE * ALPHA / 2)**64 - 1) / ALPHA)
    result["conflict_step64"] = {"theta": float(path[-1, 0]), "echo_A": float(u[0, 0])}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="Write the versioned JSON report")
    args = parser.parse_args()
    data = report()
    if args.save:
        RESULT.parent.mkdir(parents=True, exist_ok=True)
        RESULT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    else:
        stored = json.loads(RESULT.read_text(encoding="utf8"))
        def compare(current, expected):
            if isinstance(current, dict):
                if current.keys() != expected.keys():
                    raise AssertionError("Report keys differ")
                for k in current:
                    compare(current[k], expected[k])
            else:
                check(current, expected)
        compare(data, stored)
    print(json.dumps(data, indent=2))
