"""CPU reference checks for adaptive and matched transformer discounts."""
import math
import unittest

import torch
from torch.nn import functional as F

from echo_limits import Limit, SITES, TOL, fit, tf
from analyze_limits import check_layers, check_pair, mismatch


class LimitTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)
        self.original = tf.ModTransformer(7, d=8, heads=2, d_mlp=16)
        self.model = tf.ReadoutTransformer(self.original)
        self.x = torch.tensor([[0, 4], [3, 3], [6, 0], [1, 1], [1, 2]])
        self.y = self.x.sum(1) % 7
        self.opt = tf.Frozen(self.model, 4)
        self.opt.v.fill_(.0001)
        self.opt.freeze()
        self.history = tf.History(self.model, len(self.x), self.opt)
        self.model.ctx.active = True

    def test_detached_limit(self):
        b = torch.tensor([3., 4.], requires_grad=True)
        u = torch.tensor([6., 8.], requires_grad=True)
        z = Limit(.1)(b, u)
        torch.testing.assert_close(z, .9*b)
        z.sum().backward()
        torch.testing.assert_close(b.grad, torch.ones_like(b))
        torch.testing.assert_close(u.grad, torch.full_like(u, -.05))
        torch.testing.assert_close(Limit(.1)(b.detach()*0, u), b*0)
        torch.testing.assert_close(Limit(.1)(b, u*0), b)

    def test_zero_targets_and_impossible_match(self):
        out, info = fit(self.model, self.x, .01, 0., .25)
        self.assertEqual(info["norm"], 0.)
        torch.testing.assert_close(out, self.original(self.x))
        out, info = fit(self.model, self.x, .01, 1., .25)
        self.assertIsNone(out)
        self.assertEqual(info["error"], "match")

    def test_unclipped_training_agrees_with_fixed_path(self):
        ref = tf.ReadoutTransformer(self.original)
        opt = tf.Frozen(ref, 4)
        opt.v.copy_(self.opt.v)
        opt.freeze()
        history = tf.History(ref, len(self.x), opt)
        for _ in range(6):
            self.model.ctx.alpha = Limit(100.)
            tf.update(self.model, self.x, self.y, self.opt, self.history)
            tf.update(ref, self.x, self.y, opt, history)
            self.assertTrue(torch.equal(opt.weights, self.opt.weights))
            for m, n in zip(history.mods, self.history.mods):
                self.assertTrue(torch.equal(m.U, n.U))

    def check_dense(self, logits, info):
        # Freeze the chosen scale factors and materialize each discounted network.
        alphas = {name: row[2] for name, row in zip(SITES, info["layers"], strict=True)}
        ids = torch.cat((self.x, self.x.new_full((len(self.x), 1), 7)), 1)
        expected = []
        for i in range(len(ids)):
            point = []
            for name, p in self.model.named_parameters():
                site, key = name.split(".")
                mod = getattr(self.model, site)
                if site in ("tok", "pos"):
                    idx = ids[i] if site == "tok" else torch.arange(3)
                    echo = torch.zeros_like(p).index_add_(0, idx, mod.U[i])
                else:
                    echo = mod.Ub[i] if key == "bias" else mod.U[i]
                point.append(p-alphas[site]*echo)
            params = dict(zip(dict(self.original.named_parameters()), point, strict=True))
            expected.append(torch.func.functional_call(self.original, params, (self.x[i:i+1],)))
        expected = torch.cat(expected)
        torch.testing.assert_close(logits, expected, rtol=2e-5, atol=2e-6)
        grads = [torch.autograd.grad(F.cross_entropy(z, self.y), list(self.model.parameters()))
                 for z in (logits, expected)]
        for a, b in zip(*grads):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)

    def test_capped_and_refitted_dense_model(self):
        for m in self.history.mods:
            m.U.normal_(std=.05)
            if getattr(m, "Ub", None) is not None:
                m.Ub.normal_(std=.02)
        local, info = fit(self.model, self.x, .01, None, .1)
        for b, u, alpha, applied, _ in info["layers"]:
            self.assertAlmostEqual(alpha, min(.25, .01*b/u), places=6)
            self.assertAlmostEqual(applied, min(.25*u, .01*b), places=6)
        self.check_dense(local, info)
        # Perturb the global trajectory so reusing the first path's norms is incorrect.
        self.model.fc2.U.mul_(1.7)
        matched, check = fit(self.model, self.x, .01, info["norm"], .2)
        self.assertGreater(check["trials"], 1)
        self.assertEqual(len({row[2] for row in check["layers"]}), 1)
        self.assertLessEqual(abs(check["norm"]/info["norm"]-1), TOL)
        self.check_dense(matched, check)

    def test_matching_audit_rejects_wrong_scalar(self):
        values = [[1., 2., .01, .02, .02] for _ in SITES]
        row = dict(layers=values, norm=math.sqrt(7)*.02, realized=math.sqrt(7)*.02)
        check_layers(row, .02, False)
        check_layers(row, .02, True)
        values[3][:4] = [1., 4., .005, .02]
        check_layers(row, .02, True)
        with self.assertRaises(AssertionError):
            check_layers(row, .02, False)
        self.assertEqual(mismatch(0., 0.), 0.)
        self.assertEqual(mismatch(0., 1.), math.inf)

    def test_prefix_cannot_earn_stability(self):
        def arm(status, last):
            def step(t, correct, raw):
                vals = [[1., raw, .25, raw*.25, raw*.25] for _ in SITES]
                n = math.sqrt(7)*raw*.25
                return dict(step=t, train=correct, layers=vals, norm=n, realized=n,
                            trials=1, ordinary=.1, discounted=.1)
            return dict(status=status, trace=[step(1001, 2822, 0.), step(1002, last, .01)],
                        seconds=2., window_seconds=1., extra_peak_bytes=10, echo_bytes=5)
        pair = {"adaptive": arm("drop", 2600), "global": arm("prefix", 2822)}
        self.assertFalse(check_pair(pair, .1)["stability_win"])
        pair["global"]["status"] = "stable"
        with self.assertRaises(AssertionError):
            check_pair(pair, .1)


if __name__ == "__main__":
    unittest.main()
