"""CPU tests for Experiment 9. Run alongside test_components.py."""
import unittest

import torch
from torch.nn.utils import parameters_to_vector as flat

from analyze_directions import audit_norms, summarize, win
from direction_controls import Replay, random_perpendicular


class DirectionTests(unittest.TestCase):
    def test_noise_is_private_and_repeatable(self):
        g = torch.arange(10, dtype=torch.double)
        state = torch.get_rng_state()
        rng = torch.Generator().manual_seed(3)
        r = random_perpendicular(g, 5., rng)
        self.assertFalse(torch.equal(r, random_perpendicular(g, 5., rng)))
        rng.manual_seed(3)
        self.assertTrue(torch.equal(r, random_perpendicular(g, 5., rng)))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertAlmostEqual(r.norm().item(), 5.)
        self.assertAlmostEqual(g.dot(r).item(), 0.)
        self.assertEqual(random_perpendicular(g, 0., rng).norm(), 0.)
        self.assertAlmostEqual(random_perpendicular(g*0, 1., rng).norm().item(), 1.)

    @torch.no_grad()
    def test_distinct_gradients_and_nonzero_incoming_velocity(self):
        replay = Replay(2, "cpu")
        # Q sees (3,0,0) and correction (0,4,0), while each control sees
        # a different ordinary gradient. Match 4 for R and 5 for M.
        ref = torch.tensor([3., 0., 0.], dtype=torch.double)
        q = torch.tensor([0., 4., 0.], dtype=torch.double)
        replay.record(ref, q)
        for arm, local in (("random", [1., 2., 3.]), ("matched", [-8., 6., 0.])):
            model = torch.nn.Linear(2, 1).double()
            v = [torch.ones_like(w)*2 for w in model.parameters()]
            g = torch.tensor(local, dtype=torch.double)
            old = flat(model.parameters())
            mom = .9*flat(v)

            def plain(m, buffers):
                for w, b, grad in zip(m.parameters(), buffers, g.split([2, 1]), strict=True):
                    b.mul_(.9).add_(grad.view_as(b))
                    w.mul_(.98).add_(b, alpha=-.03)

            replay(model, v, None, None, plain, self.fail, arm, .03, .98)
            actual = flat(v)-mom
            if arm == "random":
                self.assertAlmostEqual((actual-g).norm().item(), 4.)
                self.assertAlmostEqual((actual-g).dot(g).item(), 0.)
            else:
                torch.testing.assert_close(actual, .5*g)
            torch.testing.assert_close(flat(model.parameters()), .98*old-.03*(mom+actual))
        trace = replay.pack()
        for key, value in (("q", 4.), ("total", 5.), ("r", 4.), ("m", 5.), ("m_cos", 1.)):
            self.assertAlmostEqual(trace[key][0], value)

    def test_norm_audit_rejects_bad_replays(self):
        trace = dict(g=[3.]*200, q=[0.]+[4.]*199, total=[3.]+[5.]*199, q_cos=[0.]*200,
                     r=[0.]+[4.]*199, r_cos=[0.]*200, m=[3.]+[5.]*199, m_cos=[1.]*200)
        audit_norms("add", trace)
        for key in trace:
            with self.subTest(key=key), self.assertRaises(AssertionError):
                audit_norms("add", {**trace, key: trace[key][:-1]+[.1]})

    def test_directional_win(self):
        q = dict(hit=5, retained=True, final=990)
        other = dict(hit=6, failure=None, final=995)
        self.assertTrue(win(q, other, 1000))
        self.assertTrue(win(q, dict(other, hit=None), 1000))
        self.assertFalse(win(q, dict(other, hit=5), 1000))
        self.assertFalse(win(q, dict(other, hit=4), 1000))
        self.assertFalse(win(q, dict(other, final=996), 1000))
        self.assertFalse(win(q, dict(other, hit=None, failure=3, final=None), 1000))
        self.assertFalse(win(dict(q, retained=False), other, 1000))
        self.assertFalse(win(dict(q, hit=None, retained=False), other, 1000))

    def test_joint_win_excludes_b1_but_requires_all_controls(self):
        def result(hit):
            return dict(hit=hit, delayed=1000 if hit else None, final=1000, failure=None,
                        curve=[dict(score=1000)]*21)

        arms = dict(control=result(600), B1=result(300), perpendicular=result(400),
                    random=result(None), matched=result(500))
        row = dict(name="add", seed=1, delay=200, ntest=1000, nscore=1000, arms=arms,
                   norms=dict(q=[0., 2.], g=[1., 1.]))
        summary = summarize(row)
        self.assertEqual(summary["joint_win"], 1)
        self.assertEqual(summary["B1_q_saved"], -100)
        self.assertIsNone(summary["random_q_saved"])
        for key in ("control", "random", "matched"):
            changed = dict(row, arms={**arms, key: result(400)})
            self.assertEqual(summarize(changed)["joint_win"], 0)
        arms["perpendicular"]["delayed"] = 989
        self.assertEqual(summarize(row)["joint_win"], 0)


if __name__ == "__main__":
    unittest.main()
