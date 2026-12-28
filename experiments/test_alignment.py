"""CPU-only checks for the Plan 15 measurements and decision logic."""
import unittest

import torch
import torch.nn.functional as F

import analyze_alignment as analysis
import gradient_alignment as probe


class AlignmentTests(unittest.TestCase):
    def test_sign_and_momentum(self):
        g, d, h = (torch.tensor(x, dtype=torch.double)
                   for x in ((1., 0.), (-1., 1.), (-1., 2.)))
        for v in (torch.zeros_like(g), torch.tensor([1., 2.], dtype=g.dtype)):
            p = torch.ones_like(g)
            lr = .03
            base, b1 = .9*v+g, .9*v+g+d
            before = p@h
            plain = (.98*p-lr*base)@h
            edl = (.98*p-lr*b1)@h
            values = probe.statistics(base-.9*v, b1-base, h, lr, before, plain, edl)
            r = dict(zip(probe.PROBE, values.tolist()))
            self.assertAlmostEqual(r["predicted"], .09)
            self.assertAlmostEqual(r["realized"], .09)
            self.assertAlmostEqual(analysis.parallel(r), 1/10**.5)
            self.assertAlmostEqual(r["cos"]-analysis.parallel(r), 2/10**.5)

    def test_projection_guard(self):
        self.assertIsNone(analysis.parallel(dict(rel_norm=1., edl_cos=0.)))

    def test_gradient_is_read_only(self):
        torch.manual_seed(4)
        m = torch.nn.Linear(3, 2).double()
        x, y = torch.randn(5, 3, dtype=torch.double), torch.arange(5) % 2
        before = probe.flat(m.parameters()).detach().clone()
        with torch.no_grad():
            h, logits = probe.gradient(m, x, y)
        delta = (logits.softmax(1)-F.one_hot(y, 2))/len(y)
        expected = torch.cat(((delta.T @ x).flatten(), delta.sum(0)))
        torch.testing.assert_close(h, expected)
        self.assertTrue(all(p.grad is None for p in m.parameters()))
        self.assertTrue(torch.equal(probe.flat(m.parameters()), before))

    def test_actual_buffer_difference(self):
        torch.manual_seed(11)
        m = probe.image.LoopMLP(4, (5, 3), 2).double()
        x, y = torch.randn(8, 4, dtype=torch.double), torch.arange(8) % 2
        v = [torch.randn_like(p) for p in m.parameters()]
        incoming = probe.flat(v)
        g, _ = probe.gradient(m, x, y)
        probe.image.update(m, x, F.one_hot(y, 2).double(), torch.arange(8), v, .03)
        torch.testing.assert_close(probe.flat(v)-.9*incoming, g)

    def test_streak_and_censoring(self):
        curve = [dict(step=i, score_acc=v) for i, v in enumerate([1., 1., 1., .8, .9, 1., 1.])]
        self.assertEqual(analysis.hit(curve, .9), 6)
        self.assertIsNone(analysis.hit(curve, .95))
        rows = [dict(b1_hit=a, control_hit=b) for a, b in
                [(2, 3), (3, 3), (None, 3), (3, None), (None, None)]]
        self.assertEqual(analysis.wins(rows), [2, 1, 1, 1])

    def test_quarters(self):
        raw = [dict(cos=None)] + [dict(cos=1, step=i) for i in range(199)]
        pieces = list(analysis.parts(dict(probes=raw)))
        self.assertEqual([len(p) for p in pieces], [49, 50, 50, 50])
        self.assertEqual(sum(pieces, []), raw[1:])


if __name__ == "__main__":
    unittest.main()
