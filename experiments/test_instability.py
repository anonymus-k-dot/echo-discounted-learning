"""CPU checks for the masked transformer experiment."""
import unittest

import torch
import torch.nn.functional as F

from transformer_instability import ALL, MaskedHistory, first_history, local_stats, names, tf
from transformer_splice import transplant
from analyze_instability import minimal, score, switches


class MaskTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.source = tf.ModTransformer(7, d=8, heads=2, d_mlp=16)
        self.x = torch.tensor([[1, 1], [5, 6], [0, 3], [3, 0], [6, 6]])
        self.y = self.x.sum(1) % 7
        self.m = tf.ReadoutTransformer(self.source)
        self.opt = tf.Frozen(self.m, 4)
        self.opt.v.uniform_(1e-5, 1e-4)
        self.opt.m.normal_(std=.01)
        self.opt.freeze()

    def test_endpoints(self):
        for mask in (0, ALL):
            with self.subTest(mask=mask):
                other = tf.ReadoutTransformer(self.source)
                opt = tf.Frozen(other, 4)
                opt.v.copy_(self.opt.v)
                opt.m.copy_(self.opt.m)
                opt.weights.copy_(self.opt.weights)
                opt.freeze()
                history = tf.History(other, len(self.x), opt) if mask else None
                masked = MaskedHistory(self.m, len(self.x), self.opt, mask, tf.ALPHA)
                for _ in range(5):
                    tf.update(other, self.x, self.y, opt, history)
                    tf.update(self.m, self.x, self.y, self.opt, masked)
                    self.assertTrue(torch.equal(self.opt.weights, opt.weights))
                    self.assertTrue(torch.equal(self.opt.m, opt.m))

    def test_masked_dense_reference(self):
        # Store each example's full gradient even for tables with repeated row ids.
        mask = 1 | 4 | 32
        history = MaskedHistory(self.m, len(self.x), self.opt, mask, tf.ALPHA)
        enabled = {"tok", "qkv", "fc2"}
        self.assertEqual(set(names(mask)), enabled)
        pairs = list(self.m.named_parameters())
        params = [p.detach().clone() for _, p in pairs]
        scales = [self.opt.scales[id(p)] for _, p in pairs]
        momentum = [v.view_as(p).clone() for p, v in zip(params,
                    self.opt.m.split([p.numel() for p in params]))]
        echoes = [p.new_zeros(len(self.x), *p.shape) for p in params]
        for _ in range(5):
            grads = []
            for i in range(len(self.x)):
                point = [(p-tf.ALPHA*u[i]).requires_grad_() for p, u in zip(params, echoes)]
                logits = torch.func.functional_call(self.source, dict(zip(
                    dict(self.source.named_parameters()), point)), (self.x[i:i+1],))
                grads.append(torch.autograd.grad(F.cross_entropy(logits, self.y[i:i+1]), point))
            for (key, _), p, v, h, scale, group in zip(pairs, params, momentum, echoes, scales,
                                                       zip(*grads), strict=True):
                g = torch.stack(group)
                v.mul_(tf.MOM).add_(g.mean(0))
                p.mul_(1-tf.LR*tf.WD).add_(-tf.LR*(1-tf.MOM)*scale*v)
                if key.split(".")[0] in enabled:
                    h.mul_(1-tf.LR*tf.WD).add_(g*scale, alpha=-tf.LR/len(self.x))
            tf.update(self.m, self.x, self.y, self.opt, history)
            torch.testing.assert_close(self.opt.weights, tf.flat(params), atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(self.opt.m, tf.flat(momentum), atol=2e-6, rtol=1e-5)

    def test_unit_scaling_and_local_metrics(self):
        original = self.opt.pre.clone()
        hist = MaskedHistory(self.m, len(self.x), self.opt, ALL, tf.ALPHA, unit=True)
        self.assertTrue(all((p == 1).all() for p in hist.pc.values()))
        tf.update(self.m, self.x, self.y, self.opt, hist)
        self.assertTrue(torch.equal(self.opt.pre, original))
        layer = self.m.fc1
        x = torch.randn(5, 8)
        ordinary = layer(x)
        stats = local_stats(layer, (x,), ordinary*3)
        self.assertAlmostEqual(stats[2].item(), 2., places=6)
        self.assertAlmostEqual(stats[3].item(), 2., places=6)

    def test_repeated_embedding_rows_and_scaling(self):
        hist = MaskedHistory(self.m, len(self.x), self.opt, ALL, tf.ALPHA)
        tf.update(self.m, self.x, self.y, self.opt, hist)
        info = first_history(self.m, self.opt, self.x)["tok"]
        ids = torch.cat([self.x, self.x.new_full((len(self.x), 1), 7)], 1)
        dense = torch.zeros(len(self.x), 8, 8)
        for i, row in enumerate(ids):
            dense[i].index_add_(0, row, self.m.tok.U[i])
        scale = self.opt.scales[id(self.m.tok.P)]
        self.assertAlmostEqual(info["gain"]/(dense.norm()/(dense/scale).norm()).item(), 1., places=5)
        ref = tf.ALPHA*dense.norm()/(len(ids)**.5*self.m.tok.P.norm())
        self.assertAlmostEqual(info["relative"]/ref.item(), 1., places=5)

    def test_splice_includes_bias_and_leaves_sources_unchanged(self):
        other = tf.ReadoutTransformer(self.source)
        hybrid = tf.ReadoutTransformer(self.source)
        with torch.no_grad():
            for p in other.parameters():
                p.fill_(2.)
            for p in self.m.parameters():
                p.fill_(3.)
        transplant(hybrid, self.m, other, 1 | 32)
        for key, param in hybrid.named_parameters():
            self.assertTrue((param == (3 if key.startswith(("tok.", "fc2.")) else 2)).all())
        self.assertTrue(all((p == 2).all() for p in other.parameters()))
        self.assertTrue(all((p == 3).all() for p in self.m.parameters()))

    def test_minimal_and_switches(self):
        self.assertEqual(minimal({3, 5, 7, 8, 15}), [3, 5, 8])
        self.assertEqual(switches({2, 3, 4, 5, 7}, 1), (1, 0))
        self.assertEqual(switches({2, 4, 5, 7}, 1), (1, 1))

    def test_failure_and_drop(self):
        row = dict(step=1001, discounted=.1, ordinary=.1, correct=99, state=True)
        end = dict(row, step=1002, correct=98)
        a = dict(curve=[row, end])
        check = score(a, 100, 2)
        self.assertFalse(check["intact"])
        self.assertIsNone(check["failure"])
        self.assertEqual(check["drop"], 1002)
        end.update(ordinary=None, correct=None)
        self.assertEqual(score(a, 100)["reason"], "ordinary")
        self.assertIsNone(score(a, 100)["drop"])
        end.clear()
        end.update(step=1002, discounted=None)
        self.assertEqual(score(a, 100)["reason"], "discounted")


if __name__ == "__main__":
    unittest.main()
