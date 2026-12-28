"""CPU tests of the intervention and Plan 16 scoring logic."""
import copy
import unittest

import torch
from torch.nn.utils import parameters_to_vector as flat

from component_ablation import Factored, NAMES, ablate, analytic_step, image, project, target
from analyze_components import milestone, recovered, verdict
from models import ModMLP


class ComponentTests(unittest.TestCase):
    def test_projection_and_zero(self):
        g = torch.tensor([3., 4.], dtype=torch.double)
        d = torch.tensor([-10., -5.], dtype=torch.double)
        p, q, beta = project(g, d)
        self.assertEqual(beta, -2)
        self.assertEqual(q.dot(g), 0.)
        torch.testing.assert_close(p+q, d)
        p, q, beta = project(g*0, d)
        self.assertEqual(beta, 0)
        torch.testing.assert_close(q, d)

    def compare(self, modular):
        # Independently obtain the plain gradient by autograd. Compare the
        # applied parameters, velocity and shadow history against native B1
        # proposals across several steps on the actual projected trajectory.
        for arm in ("parallel", "perpendicular"):
            torch.manual_seed(34)
            if modular:
                m = ModMLP(7, 4, 8).double()
                x = torch.tensor([[0, 0], [1, 0], [2, 1], [4, 4], [6, 1]])
                y = x.sum(1) % 7
                lab = target(y, 7, False).double()
                lr, rho = 1., .98
            else:
                m = image.LoopMLP(6, (7, 5), 3).double()
                x = torch.randn(5, 6, dtype=torch.double)
                y = torch.arange(5) % 3
                lab = torch.nn.functional.one_hot(y, 3).double()
                lr, rho = .03, 1-.03*image.WD
            idx = torch.arange(len(x))
            fork = copy.deepcopy(m)
            v = [torch.randn_like(p)*.02 for p in m.parameters()]
            scratch = [torch.empty_like(w) for w in v]
            echo = (Factored(m, x, y, dict(zip(NAMES, v)), "B1") if modular
                    else image.Block(m, x, lr))

            def plain(model, buf):
                if modular:
                    analytic_step(model, x, lab, dict(zip(NAMES, buf)), lr)
                else:
                    image.update(model, x, lab, idx, buf, lr)

            def proposal(block):
                if modular:
                    block.step()
                else:
                    image.update(m, x, lab, idx, v, lr, block)

            for t in range(5):
                w, old = flat(m.parameters()).detach(), flat(v)
                loss = torch.nn.functional.cross_entropy(m(x), y)
                g = flat(torch.autograd.grad(loss, tuple(m.parameters())))
                other = copy.deepcopy(echo)
                if modular:
                    proposal(other)
                    expected_v = flat(other.buf.values())
                else:
                    candidate, candidate_v = copy.deepcopy(m), copy.deepcopy(v)
                    image.update(candidate, x, lab, idx, candidate_v, lr, other)
                    expected_v = flat(candidate_v)
                d = expected_v-.9*old-g
                unit = g/g.norm()
                p = (unit@d)*unit
                expected = .9*old+g+(p if arm == "parallel" else d-p)
                diagnostic = ablate(m, v, fork, scratch, plain, lambda: proposal(echo), arm, lr, rho)
                torch.testing.assert_close(flat(v), expected, rtol=1e-10, atol=1e-12)
                torch.testing.assert_close(flat(m.parameters()), w*rho-lr*expected, rtol=1e-10, atol=1e-12)
                if t == 0:
                    self.assertEqual(diagnostic[2], 0)
                else:
                    self.assertGreater(diagnostic[2], 0)
                if modular:
                    torch.testing.assert_close(echo.u["emb"], other.u["emb"])
                    for key in echo.hist:
                        for attr in ("inputs", "bias", "deltas"):
                            torch.testing.assert_close(getattr(echo.hist[key], attr), getattr(other.hist[key], attr))
                else:
                    torch.testing.assert_close(echo.state, other.state)

    def test_addition_tied_embeddings(self):
        self.compare(True)

    def test_image_history(self):
        self.compare(False)

    def test_recovery_and_missing_results(self):
        self.assertTrue(recovered(80, 100, True, -.5, -.5))
        self.assertFalse(recovered(79, 100, True, 0, 0))
        self.assertFalse(recovered(80, 100, True, -.51, 0))
        self.assertFalse(recovered(80, 100, True, 0, -.51))
        self.assertFalse(recovered(None, 100, False, None, None))

    def test_decision(self):
        rows = [dict(eligible=1, parallel_recovered=0, perpendicular_recovered=int(i<6))
                for i in range(8)]
        self.assertEqual(verdict(rows), "perpendicular")
        rows[0]["perpendicular_recovered"] = 0
        self.assertEqual(verdict(rows), "Neither alone")
        self.assertEqual(verdict(rows[:5]), "No consistent B1 gain")

    def test_milestone(self):
        r = dict(name="add", nscore=100, delay=200)
        a = dict(curve=[dict(step=t*50, score=score) for t,score in
                        enumerate([100, 96, 96, 89, 96, 96, 96, 91, 92, 98, 95])], failure=None)
        self.assertEqual(milestone(r, a, .95), (300, True))
        a["curve"].pop()
        self.assertEqual(milestone(r, a, .95), (300, False))
        self.assertEqual(milestone(r, a, .99), (None, False))


if __name__ == "__main__":
    unittest.main()
