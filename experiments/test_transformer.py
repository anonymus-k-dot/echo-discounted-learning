"""CPU reference tests for the transformer transfer experiment."""
import unittest

import torch
from torch.nn import functional as F

from transformer_transfer import (ALPHA, BETA, EPS, LR, MOM, WD, Frozen, History, ModTransformer,
                                  ReadoutTransformer, flat, update)
from echo_layers import EchoTrainer, EchoTransformer
from transformer_screen import qualifies
from analyze_transformer import milestone, score, wins


class TransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.source = ModTransformer(7, d=8, heads=2, d_mlp=16)
        self.x = torch.tensor([[0, 1], [1, 0], [2, 2], [3, 3], [5, 3], [6, 5]])
        self.y = self.x.sum(1) % 7

    def test_readout_logits_and_gradients(self):
        ref = self.source.double()
        model = ReadoutTransformer(ref)
        a, b = ref(self.x), model(self.x)
        torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-12)
        for m, logits in ((ref, a), (model, b)):
            F.cross_entropy(logits, self.y).backward()
        for p, q in zip(ref.parameters(), model.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-11, atol=1e-12)

    def test_historical_optimizer(self):
        # Explicit per-parameter recurrence, including the last variance update.
        m = ReadoutTransformer(self.source.double())
        opt = Frozen(m, 4)
        weights = [p.detach().clone() for p in m.parameters()]
        moments = [torch.zeros_like(p) for p in weights]
        variances = [torch.zeros_like(p) for p in weights]
        for t in range(1, 10):
            if t == 5:
                opt.freeze()
            for p, w, b, v in zip(m.parameters(), weights, moments, variances, strict=True):
                p.grad = torch.randn_like(p)
                if t <= 4:
                    v.mul_(.98).addcmul_(p.grad, p.grad, value=.02)
                scale = 1. / ((v/(1-.98**min(t, 4))).sqrt()+1e-8)
                b.mul_(.9).add_(p.grad)
                w.mul_(.999).add_(-.001*.1*scale*b)
            opt.step()
            torch.testing.assert_close(opt.weights, flat(weights), atol=1e-12, rtol=1e-11)
            torch.testing.assert_close(opt.v, flat(variances))
            torch.testing.assert_close(opt.m, flat(moments))

    def test_original_transformer_trainer(self):
        m = ReadoutTransformer(self.source)
        opt = Frozen(m, 4)
        old = EchoTransformer(7, d=8, heads=2, d_mlp=16)
        old.load_state_dict(m.state_dict())
        ref = EchoTrainer(old, self.x, self.y, lr=LR, wd=WD, mom=MOM, mode="edl",
                          alpha=ALPHA, chunk=4, opt="fadam", freeze_at=4)
        ref.t = 4
        opt.v.fill_(.003)
        for v in ref.var:
            v.fill_(.003)
        opt.freeze()
        history = History(m, len(self.x), opt)
        for _ in range(6):
            ref.step()
            update(m, self.x, self.y, opt, history)
            for a, b in zip(m.parameters(), old.parameters(), strict=True):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(opt.m, flat(ref.buf), atol=2e-6, rtol=1e-5)
            for a, b in zip(m.echo_modules(), old.echo_modules(), strict=True):
                torch.testing.assert_close(a.U, b.U, atol=1e-8, rtol=1e-5)
                if getattr(a, "Ub", None) is not None:
                    torch.testing.assert_close(a.Ub, b.Ub, atol=1e-8, rtol=1e-5)

    def test_explicit_discounted_per_example_gradients(self):
        # Form an entire counter for each parameter and example, including
        # repeated operands. Compare the actual update to dense autograd.
        m = ReadoutTransformer(self.source)
        opt = Frozen(m, 4)
        opt.v.uniform_(.00003, .00012)
        opt.freeze()
        history = History(m, len(self.x), opt)
        names = list(dict(self.source.named_parameters()))
        params = [p.detach().clone() for p in self.source.parameters()]
        counters = [p.new_zeros(len(self.x), *p.shape) for p in params]
        momentum = [torch.zeros_like(p) for p in params]
        pre = 1/((opt.v/(1-BETA**4)).sqrt()+EPS)
        scales = [v.view_as(p) for v, p in zip(pre.split([p.numel() for p in params]), params)]
        for _ in range(6):
            grads = []
            for i in range(len(self.x)):
                point = [(p-ALPHA*u[i]).requires_grad_() for p, u in zip(params, counters)]
                logits = torch.func.functional_call(self.source, dict(zip(names, point)), (self.x[i:i+1],))
                grads.append(torch.autograd.grad(F.cross_entropy(logits, self.y[i:i+1]), point))
            for p, v, u, pc, group in zip(params, momentum, counters, scales, zip(*grads), strict=True):
                g = torch.stack(group)
                v.mul_(MOM).add_(g.mean(0))
                p.mul_(1-LR*WD).add_(-LR*(1-MOM)*pc*v)
                u.mul_(1-LR*WD).add_(g*pc, alpha=-LR/len(self.x))
            update(m, self.x, self.y, opt, history)
            torch.testing.assert_close(opt.weights, flat(params), atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(opt.m, flat(momentum), atol=2e-6, rtol=1e-5)

    def test_screen(self):
        row = dict(curve=[dict(step=1200, train=99), dict(step=1700, train=100)])
        self.assertTrue(qualifies(row, 100))
        row["curve"][0]["train"] = 98
        self.assertFalse(qualifies(row, 100))
        row["curve"][0]["train"] = None
        self.assertFalse(qualifies(row, 100))

    def test_three_checks_and_deadline(self):
        curve = [dict(step=100*i, validation=v) for i, v in enumerate([99, 99, 99, 98, 99, 100, 99])]
        self.assertEqual(milestone(curve, 100, 99), 600)
        self.assertEqual(milestone(curve, 100, 95), 300)
        final = [dict(step=t, validation=99) for t in (29700, 29800, 29900, 30000, 30100)]
        self.assertEqual(milestone(final[1:], 100, 99), 30000)
        self.assertIsNone(milestone(final[2:], 100, 99))

    def test_delayed_both_splits(self):
        curve = [dict(step=i*100, train=100, validation=99, train_loss=.01, val_loss=.1)
                 for i in range(9)]
        arm = dict(hit=300, curve=curve, test=99, failure=None, seconds=1, extra_peak_bytes=8,
                   echo_bytes=0)
        run = dict(seed=1, ntrain=100, nval=100, ntest=100, arms=dict(frozen=arm), relative_change={})
        self.assertTrue(score(run, "frozen")["retained"])
        arm["test"] = 98
        self.assertFalse(score(run, "frozen")["retained"])
        arm["test"] = 99
        curve[-1]["validation"] = 98
        self.assertFalse(score(run, "frozen")["retained"])

    def test_strict_wins(self):
        a = dict(retained=True, status="retained", hit=1000)
        self.assertTrue(wins(a, dict(a, hit=1100)))
        self.assertFalse(wins(a, a))
        self.assertTrue(wins(a, dict(retained=False, status="miss")))
        for status in ("nonfinite", "lost"):
            b = dict(retained=False, status=status)
            self.assertFalse(wins(a, b))
            self.assertFalse(wins(b, a))


if __name__ == "__main__":
    unittest.main()
