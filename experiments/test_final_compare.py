"""CPU checks for Plan 27 partitions, endpoint handling and decision rules."""
import copy
import unittest

import torch

from final_compare import DEV, TEST, GRID, ModMLP, NAMES, Update, select, split, work
from factor_grok import Factored, MaskedEcho
from analyze_final import compare, score


class Study(unittest.TestCase):
    def test_legacy_agreement(self):
        torch.manual_seed(123)
        x = torch.tensor([[0, 0], [2, 1], [0, 2], [3, 3], [4, 3], [1, 0]])
        y = x.sum(1) % 5
        lab = torch.nn.functional.one_hot(y, 5).double()
        base = ModMLP(5, 6, 9).double()
        initial = {k: .01*torch.randn_like(p) for k, p in zip(NAMES, base.parameters())}
        model = copy.deepcopy(base)
        full = Update(model, x, lab, copy.deepcopy(initial), "full", .25)
        old = MaskedEcho(copy.deepcopy(base), x, y, copy.deepcopy(initial), "EHO")
        b1 = Factored(copy.deepcopy(base), x, y, copy.deepcopy(initial), "B1")
        for t in range(5):
            old.step()
            full.step()
            b1.step()
            for p, q, z in zip(model.parameters(), old.p.values(), b1.p.values()):
                torch.testing.assert_close(p, q, atol=1e-10, rtol=1e-10)
                # A single prior observation has zero cross-covariance.
                if t <= 1:
                    torch.testing.assert_close(p, z, atol=1e-10, rtol=1e-10)

    def test_partition(self):
        for seed in DEV + TEST:
            owner = torch.full((97, 97), -1)
            for i, ((x, y), n) in enumerate(zip(split(seed), (1881, 3764, 3764), strict=True)):
                self.assertEqual(len(x), n)
                self.assertTrue(torch.equal(x.sum(1) % 97, y))
                owner[x[:, 0], x[:, 1]] = i
            self.assertTrue(torch.equal(owner, owner.T))
            self.assertTrue((owner >= 0).all())

    def test_development_ties(self):
        dev = [dict(seed=s, method=m, value=v, hit=None, good=False, failure=None, rows=[dict(val=100)])
               for s in DEV for m in GRID for v in GRID[m]]
        self.assertEqual(select(dev), {k: vs[0] for k, vs in GRID.items()})
        full = [r for r in dev if r["method"] == "full" and r["seed"] == DEV[0]]
        full[1]["rows"][0]["val"] += 1
        self.assertEqual(select(dev)["full"], .25)
        full[2].update(hit=4000, good=True)
        self.assertEqual(select(dev)["full"], .375)

    def test_retention(self):
        rows = [dict(step=t, train=1881, val=3727, TF=work("SGD", t), sec=t, peak=4)
                for t in range(50, 351, 50)]
        run = dict(phase="test", seed=1, method="SGD", value=0., hit=150, failure=None, good=True,
                   test=3727, peak=4, elapsed=350, rows=rows)
        self.assertEqual(score(run)["lag"], 100)
        run.update(test=3726, good=False)
        self.assertFalse(score(run)["good"])
        run.update(test=None, phase="dev")
        rows[-1]["val"] = 3726
        self.assertFalse(score(run)["good"])
        run.update(rows=rows[:3], failure=200)
        self.assertFalse(score(run)["good"])
        run.update(hit=100)
        with self.assertRaises(AssertionError):
            score(run)

    def test_miss_and_margin(self):
        def group(t):
            return {s: dict(hit=t, good=t is not None, TF=t, time=t, peak_MiB=10) for s in TEST}
        a, b = group(1000), group(1100)
        self.assertEqual(len(compare(a, b)["material"]), 8)
        self.assertFalse(compare(a, group(1050))["material"])
        self.assertFalse(compare(a, group(None))["efficient"])
        self.assertEqual(len(compare(a, group(None))["material"]), 8)
        self.assertFalse(compare(group(None), group(None))["material"])
        b[TEST[0]]["good"] = False
        self.assertEqual(len(compare(a, b)["common"]), 7)

    def test_work(self):
        self.assertAlmostEqual(work("SGD", 50)*1e12, 50*2039786496+2040509440, delta=.01)
        self.assertEqual(work("B1", 200), work("SGD", 200))
        self.assertAlmostEqual((work("B1", 400)-work("SGD", 400))*1e12, 200*10360548, delta=.01)
        self.assertGreater(work("full", 400), work("SAM", 400))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
