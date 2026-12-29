"""Experiment 11. CPU checks of the original training rules and paired endpoints."""
import copy
import unittest

import torch
import torch.nn.functional as F

from analyze_operations import audit, orbit, outcome, unrelated_floor, wins
from operation_replication import (ARMS, OPS, ModMLP, MaskedEcho, NAMES, analytic_step,
                                   modular, passed, remaining, target)
from loo_toy import LOOTrainer


class OperationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)

    def test_targets_and_pairing(self):
        for f in (.2, .3):
            first = None
            for op in OPS:
                x, y, rest, labels = modular(97, op, f, 1, device="cpu")
                pairs = torch.cat((x, rest))
                self.assertEqual(len(x), int(97**2*f))
                a, b = pairs.T
                self.assertEqual(len(torch.unique(a*97+b)), 97**2)
                expected = {"sub": a-b, "mul": a*b, "x2y2": a*a+b*b}[op]
                self.assertTrue(torch.equal(torch.cat((y, labels)), expected.remainder(97)))
                if first is not None:
                    self.assertTrue(torch.equal(pairs, first))
                first = pairs
        self.assertEqual(orbit("x2y2", 2, 5), orbit("x2y2", 92, 2))
        self.assertNotEqual(orbit("mul", 2, 5), orbit("mul", 92, 2))
        self.assertEqual(orbit("sub", 2, 5), orbit("sub", 5, 2))

    def test_bound_with_unknown_subgroup_counts(self):
        self.assertEqual(unrelated_floor(100, 90, 99), .9)
        self.assertEqual(unrelated_floor(100, 90, 80), 0.)
        self.assertEqual(unrelated_floor(100, 90, 100), 1.)
        self.assertIsNone(unrelated_floor(100, 100, 99))

    def test_full_matches_original_chunked_edl(self):
        # Repeated operands, hard labels and nonzero histories on each operation.
        for op in OPS:
            x, y, _, _ = modular(97, op, .2, 3, device="cpu")
            self.assertTrue((x[:, 0] == x[:, 1]).any())
            m = ModMLP(97, 4, 8)
            buf = {k: torch.zeros_like(p) for k, p in zip(NAMES, m.parameters(), strict=True)}
            full = MaskedEcho(m, x, y, buf, "EHO")
            old = LOOTrainer(copy.deepcopy(m), x, y, lr=1., wd=.02, mode="loo",
                             alpha=.25, opt="sgd", mom=.9)
            for _ in range(5):
                full.step()
                old.step()
                for k in NAMES:
                    for a, b in ((full.p, old.P), (full.buf, old.mom), (full.u, old.U)):
                        torch.testing.assert_close(a[k], b[k], rtol=1e-5, atol=2e-6)

    def test_conventional_matches_decoupled_sgd(self):
        x, y, _, _ = modular(97, "mul", .3, 2, device="cpu")
        for smooth, lr in ((False, 2.), (True, 2.), (False, 1.)):
            model = ModMLP(97, 4, 8)
            ref = copy.deepcopy(model)
            opt = torch.optim.SGD(ref.parameters(), lr=lr, momentum=.9)
            buf = {k: torch.zeros_like(p) for k, p in zip(NAMES, model.parameters(), strict=True)}
            for _ in range(4):
                analytic_step(model, x, target(y, 97, smooth), buf, lr)
                opt.zero_grad()
                F.cross_entropy(ref(x), y, label_smoothing=.3 if smooth else 0.).backward()
                with torch.no_grad():
                    for p in ref.parameters():
                        p.mul_(.98)
                opt.step()
                for a, b in zip(model.parameters(), ref.parameters(), strict=True):
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)

    def test_hit_and_retention(self):
        self.assertTrue(passed(99, 100))
        self.assertFalse(passed(98, 100))
        self.assertEqual(remaining(2, 98, 100), 0)
        r = dict(fraction=.2, ntrain=1881, nval=3764, ntest=3764)
        curve = [dict(step=t*50, validation=3764 if t != 3 else 0, test=3764, train=100, loss=.2)
                 for t in range(11)]
        a = dict(curve=curve, hit=300, failure=None)
        r["arms"] = {k: copy.deepcopy(a) for k in ARMS}
        audit(r)
        self.assertTrue(outcome(r, a)["retained"])
        curve[-1]["test"] = 0
        self.assertFalse(outcome(r, a)["retained"])
        r["arms"]["full"]["hit"] = 100
        with self.assertRaises(AssertionError):
            audit(r)
        r["arms"]["full"]["hit"] = 300
        r["arms"]["B1"]["curve"][3]["loss"] = 1.
        with self.assertRaises(AssertionError):
            audit(r)

    def test_ties_misses_and_failures(self):
        a = dict(hit=700, retained=1, failure=None)
        self.assertTrue(wins(a, dict(a, hit=750)))
        self.assertTrue(wins(a, dict(a, hit=None)))
        self.assertFalse(wins(a, a))
        self.assertFalse(wins(dict(a, retained=0), dict(a, hit=750)))
        self.assertFalse(wins(a, dict(a, hit=None, failure=50)))


if __name__ == "__main__":
    unittest.main()
