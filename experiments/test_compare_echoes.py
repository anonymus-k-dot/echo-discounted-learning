"""Small CPU tests for the Plan 14 outcome rules and signal diagnostics."""
import unittest

from analyze_echoes import FIELDS, METHODS, compare, retained_validation, signal


def trial(name, hit=15):
    return dict(n=1000, seed=3001, name=name, hit=hit, good=True, test=9100, final=9200,
                rows=[dict(epoch=e, correct=9000, loss=.35) for e in range(1, 51)],
                probes=[[[4, 1, 1, 2] for _ in FIELDS]])


def fixture():
    runs = {m: trial(m) for m in METHODS}
    runs["Fullearly"]["hit"] = 12
    return runs


class CompareTests(unittest.TestCase):
    def test_both_comparators_required(self):
        d = fixture()
        self.assertTrue(compare(d, "early")["rescue"])
        d["LS20"]["hit"] = 12
        self.assertFalse(compare(d, "early")["rescue"])
        d["LS20"]["good"] = False
        self.assertTrue(compare(d, "early")["rescue"])
        d["B1early"]["hit"] = 12
        self.assertFalse(compare(d, "early")["rescue"])

    def test_pre_difference_and_missing_pairs(self):
        d = fixture()
        d["Fulldirect"]["hit"] = 12
        self.assertFalse(compare(d, "direct")["rescue"])
        d["Fulldirect"]["hit"] = 13
        self.assertTrue(compare(d, "direct")["rescue"])
        d["B1direct"]["good"] = False
        self.assertIsNone(compare(d, "direct")["epochs_saved"])
        for name in ("SGD", "LS0", "LS8", "LS20"):
            d[name]["good"] = False
        self.assertFalse(compare(d, "early")["rescue"])

    def test_margin_and_ties(self):
        d = fixture()
        d["Fullearly"]["final"] = 9150
        self.assertTrue(compare(d, "early")["rescue"])
        d["SGD"]["final"] = 9201
        self.assertFalse(compare(d, "early")["all_ties"])
        d["Fullearly"]["test"] = 9049
        self.assertFalse(compare(d, "early")["rescue"])

    def test_pool_squares_before_division(self):
        r = trial("Fullearly")
        r["probes"].append([[1, 1, 0, 1] for _ in FIELDS])
        values = signal(r)
        self.assertAlmostEqual(values["gradient_rel"], 1/(5**.5))
        self.assertAlmostEqual(values["echo_signal_cos"], 3/(10**.5))

    def test_validation_requires_retention(self):
        r = trial("Fullearly")
        self.assertEqual(retained_validation(r, 9000), 3)
        r["rows"][7]["correct"] = 8999
        self.assertIsNone(retained_validation(r, 9000))


if __name__ == "__main__":
    unittest.main()
