"""Plan 18 CPU checks for the interventions, temporal diagnostics and decisions."""
import unittest

import torch

from analyze_structure import FIX, decision, fidelity, merge, recovery
from structure_controls import LAGS, MASKS, Q, geometry, project, remap, scramble, temporal
from temporal_repair import correct


def generators():
    return [torch.Generator().manual_seed(500+i) for i in range(3)]


class StructureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(78)

    def test_fixed_isometry_and_gradient_projection(self):
        x = torch.randn(12, 50, dtype=torch.double)
        rng = generators()[0]
        mapping = None
        fixed, fresh = [], []
        for row in x:
            zero = torch.zeros_like(row)
            v, mapping = remap(row, zero, rng, mapping)
            fixed.append(v)
            fresh.append(remap(row, zero, rng)[0])
            g = torch.randn_like(row)
            applied, _ = remap(row, g, rng, mapping)
            self.assertAlmostEqual(g.dot(applied).item(), 0.)
            self.assertAlmostEqual(row.norm().item(), applied.norm().item())
        torch.testing.assert_close(geometry(torch.stack(fixed)), geometry(x))
        self.assertFalse(torch.allclose(geometry(torch.stack(fresh)), geometry(x)))
        self.assertEqual(remap(zero, g, rng)[0].norm(), 0.)

    def test_layer_ablation_preserves_signed_projection_and_norm(self):
        sizes = (14, 27, 12)
        g = torch.randn(sum(sizes), dtype=torch.double)
        q = project(g, torch.randn_like(g))[1]
        all_changed = scramble(g, q, sizes, "EHO", generators()).split(sizes)
        for mask in MASKS:
            v = scramble(g, q, sizes, mask, generators())
            self.assertAlmostEqual(g.dot(v).item(), 0.)
            for name, grad, src, dest, both in zip("EHO", g.split(sizes), q.split(sizes),
                                                    v.split(sizes), all_changed, strict=True):
                torch.testing.assert_close(src.norm(), dest.norm())
                torch.testing.assert_close(grad.dot(src), grad.dot(dest))
                if name in mask:
                    self.assertFalse(torch.equal(src, dest))
                    torch.testing.assert_close(dest, both)
                else:
                    self.assertTrue(torch.equal(src, dest))
            self.assertEqual(scramble(g, q*0, sizes, mask, generators()).norm(), 0.)

    def test_temporal_pairs_exclude_diagonal(self):
        n = max(LAGS)+2
        identity = torch.eye(n)
        ones = torch.ones_like(identity)
        self.assertEqual(temporal(identity, ones).tolist(), [0., 1.]+[0.]*len(LAGS))
        self.assertEqual(temporal(ones, identity).tolist(), [1., 1.]+[1.]*len(LAGS))
        x = torch.randn(n, 8)
        gram = geometry(x)
        torch.testing.assert_close(temporal(gram, gram)[2], torch.cosine_similarity(x[1:], x[:-1]).mean())

    def test_output_repair_reduces_cosine_error(self):
        eye = torch.eye(6, dtype=torch.double)
        past, g, initial = eye[:3], eye[5], eye[4]*2
        target = torch.tensor([.5, -.2, .3], dtype=torch.double)
        result = correct(initial, g, past, target)
        self.assertLess((past @ (result/result.norm())-target).norm(), .01)
        self.assertAlmostEqual(result.norm().item(), 2.)
        self.assertAlmostEqual(g.dot(result).item(), 0.)

    def test_fidelity_includes_each_matched_layer(self):
        s = dict(angle_max=0, norm_max=0, all=[.001, .001], E=[.001, .001],
                 H=[.001, .001], O=[.021, .011])
        self.assertTrue(fidelity("GT", s))
        self.assertTrue(fidelity("GF", s))
        for arm in ("LT", FIX, "LF"):
            self.assertFalse(fidelity(arm, s))
        self.assertFalse(fidelity("H", dict(s, angle_max=.001)))

    def test_recovery_and_decision_boundaries(self):
        base = dict(hit=200, failure=None)
        q = dict(hit=100, retained=True, final=1000)
        self.assertEqual(recovery(base, q, dict(q, hit=120, final=995), 1000), 1)
        self.assertEqual(recovery(base, q, dict(q, hit=121), 1000), 0)
        self.assertEqual(recovery(base, q, dict(q, hit=None, retained=False), 1000), 0)
        self.assertIsNone(recovery(dict(base, hit=None), q, q, 1000))
        group = [dict(q_win=i < 12, recovered=int(i < 9) if i < 12 else None, valid=True)
                 for i in range(16)]
        self.assertEqual(decision(group), "Q earlier + recovered")
        group[11].update(recovered=None, q_win=0)
        self.assertEqual(decision(group), "inconclusive")
        group[3]["valid"] = False
        self.assertEqual(decision(group), "match failed")

    def test_followup_rejects_mismatched_anchor(self):
        r = dict(seed=1, arms={"control": {}, Q: {"hit": 50}}, structure={Q: {}})
        other = dict(r, arms={"control": {}, Q: {"hit": 100}, "LT": {}})
        with self.assertRaises(AssertionError):
            merge(r, other)


if __name__ == "__main__":
    unittest.main()
