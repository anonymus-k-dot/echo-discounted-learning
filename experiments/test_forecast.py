"""Independent CPU checks of training-only geometry, predictor fitting and benefit labels."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from gradient_forecast import fit, geometry, gram, predict
from predict_benefit import Pair, benefit, forecast, grid, image, mod, spec
from analyze_forecast import metrics, within


class ForecastTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(15)

    def compare_gram(self, model, x, y):
        out = model(x)
        rows = []
        for loss in F.cross_entropy(out, y, reduction="none"):
            gradients = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True)
            rows.append(torch.cat([g.flatten() for g in gradients]))
        dense = torch.stack(rows)
        torch.testing.assert_close(gram(model, x, y), dense @ dense.T, atol=1e-11, rtol=1e-10)

    def test_shared_embedding_and_swaps(self):
        x = torch.tensor([[1, 1], [1, 3], [3, 1], [2, 3], [0, 0], [4, 3]])
        self.compare_gram(mod.ModMLP(5, 6, 12).double(), x, x.sum(1) % 5)

    def test_image_bias_and_hidden_layers(self):
        model = image.LoopMLP(17, (11, 9), 4).double()
        self.compare_gram(model, torch.randn(8, 17).double(), torch.arange(8) % 4)

    def test_geometry_invariance(self):
        z = torch.randn(10, 6, dtype=torch.double)
        a = geometry(z @ z.T)
        b = geometry((z @ z.T).flip((0, 1))*42)
        for k in a:
            self.assertAlmostEqual(a[k], b[k])
        axes = geometry(torch.eye(4, dtype=torch.double))
        self.assertEqual(axes, dict(log_coherence=0, mean_cos=0, conflict=0, negative=0,
                                    rank=1, participation=1))
        pair = geometry(torch.tensor([[1., -2.], [-2., 4.]], dtype=torch.double))
        self.assertEqual(pair["conflict"], 1.)
        self.assertEqual(pair["rank"], .5)
        self.assertEqual(pair["participation"], 25/34)

    def test_balanced_ridge_and_unused_field(self):
        cases = [dict(x=0, nuisance=-99), dict(x=1), dict(x=1)]
        m = fit(cases, [False, True, True], ("x",))
        self.assertLess(predict(m, dict(x=0)), 0)
        self.assertGreater(predict(m, dict(x=1)), 0)
        self.assertAlmostEqual(predict(m, dict(x=.5)), 0)
        self.assertEqual(predict(m, cases[0]), predict(m, dict(x=0, nuisance=9)))

    def test_disjoint_calibration_and_evaluation(self):
        a, b = grid(True), grid(False)
        self.assertEqual((len(a), len(b)), (48, 96))
        self.assertFalse({p["seed"] for p in a} & {p["seed"] for p in b})
        self.assertEqual({p["op"] for p in a} & {p["op"] for p in b}, {"mnist"})
        self.assertEqual({spec(p)["threshold"] for p in b}, {89, 96, 99})

    def test_no_held_out_forward_for_forecast(self):
        case = grid(False)[0]
        x = torch.randint(97, (512, 2))
        y = (x[:, 0]-x[:, 1]) % 97
        source = mod.ModMLP(97, 6, 12)
        with patch.object(mod, "setup", return_value=(source, x, y, x[:4], y[:4])):
            p = Pair(case, None)
        # No validation measurements or echo training may occur while forecasting.
        with patch.object(p, "observe", side_effect=AssertionError), patch.object(
                mod, "Factored", side_effect=AssertionError), patch.object(p, "steps") as advance:
            row = p.run("forecast")
        self.assertEqual(advance.call_count, 4)
        self.assertNotIn("arms", row)
        self.assertNotIn("benefit", row)
        self.assertTrue(np.isfinite(list(row["features"].values())).all())

    def test_threshold_and_retention(self):
        arms = dict(B1=dict(hit=800, retained=True, test_pass=False),
                    control=dict(hit=1000, failure=None))
        self.assertTrue(benefit(arms))
        self.assertFalse(benefit(arms, test=True))
        arms["B1"]["hit"] = 801
        self.assertFalse(benefit(arms))
        arms["control"]["hit"] = None
        self.assertTrue(benefit(arms))
        arms["control"]["failure"] = 600
        self.assertFalse(benefit(arms))
        arms["control"]["failure"] = None
        arms["B1"]["retained"] = False
        self.assertFalse(benefit(arms))

    def test_ties_and_undefined_metrics(self):
        result = metrics([1., 0., 0., -1.], [1, 1, 0, 0])
        self.assertEqual(result["auc"], .875)
        self.assertEqual(result["balanced"], .75)
        self.assertIsNone(metrics([0., 1.], [0, 0])["auc"])
        self.assertIsNone(within([[1, 2]], [[0, 0]])["p"])

    def test_permute_whole_seeds_together(self):
        result = within([[3, 2, 1], [3, 1, 2]], [[1, 0, 0], [1, 0, 0]])
        self.assertEqual(result, dict(pairs=4, auc=1., p=1/3))
        self.assertEqual(within([[1, 1, 1]], [[0, 1, 1]]), dict(pairs=2, auc=.5, p=1.))

    def test_setting_uses_only_calibration_rates(self):
        cal = [dict(case=case, benefit=case["op"] == "add") for case in grid(True)]
        example = dict(case=grid(False)[0], features={})
        self.assertEqual(forecast({}, cal, example)["setting"], 0.)


if __name__ == "__main__":
    unittest.main()
