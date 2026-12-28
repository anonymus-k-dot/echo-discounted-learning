"""Plan 12 decision-rule tests. Run from the repository root with Python."""
import unittest

from analyze_repeats import ROUNDS, compare, seed_record


def trial(seconds, work, good=True):
    return dict(good=good, hit=dict(sec=seconds, modeled_G=work, update=1000),
                last=dict(sec=seconds+.2, modeled_G=work+400, update=1200))


def fixture():
    return {i: {"B1": trial(2, 3000), "LS0": trial(3, 5000), "LS200": trial(4, 4500),
                "LS400": trial(4.5, 5500), "SGD2": trial(1, 2000, False)} for i in ROUNDS}


class TestRepeatRule(unittest.TestCase):
    def test_strict_and_separate_minima(self):
        d = fixture()
        self.assertTrue(compare(d)["both_minima"])
        for grid in d.values():
            grid["LS200"] = trial(4, 3000)
        self.assertTrue(compare(d)["win"])
        self.assertFalse(compare(d)["both_minima"])
        self.assertFalse(compare(d, controls=("LS200",))["win"])
        for grid in d.values():
            grid["LS0"] = trial(2, 4000)
        self.assertFalse(compare(d)["win"])

    def test_missing_qualifications(self):
        d = fixture()
        d[1]["B1"]["good"] = False
        self.assertTrue(compare(d)["win"])
        d[2]["B1"]["good"] = False
        self.assertEqual(compare(d)["count"], 3)
        self.assertFalse(compare(d)["win"])
        self.assertIsNone(compare(d)["ratios"]["sec"])
        self.assertIsNone(compare(d, controls=("SGD2",))["best"])
        self.assertFalse(compare(d, controls=("SGD2",))["win"])

    def test_fastest_changes_by_round(self):
        d = fixture()
        d[1]["LS0"] = d[2]["LS0"] = trial(1, 4500)
        d[3]["LS200"] = trial(1, 4000)
        c = compare(d)
        self.assertTrue(c["median_win"])
        self.assertEqual(c["count"], 2)
        self.assertFalse(c["win"])
        d[3]["LS200"] = trial(4, 4000)
        self.assertTrue(compare(d)["win"])

    def test_unreliable_control_counts_in_round(self):
        d = fixture()
        for i in (1, 2, 3):
            d[i]["SGD2"]["good"] = True
        c = compare(d)
        self.assertEqual(c["best"], "LS0")
        self.assertEqual(c["count"], 2)
        self.assertFalse(c["win"])

    def test_reselect_at_retention(self):
        d = fixture()
        for grid in d.values():
            grid["B1"]["last"]["sec"] = 4.5
            grid["LS0"]["last"]["sec"] = 5.
        self.assertTrue(seed_record(1001, d, "hit")["seed_win"])
        record = seed_record(1001, d, "last")
        self.assertEqual(record["fastest"], "LS200")
        self.assertFalse(record["seed_win"])


if __name__ == "__main__":
    unittest.main()
