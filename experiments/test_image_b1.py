"""Decision and measurement tests for Plan 13. No data or GPU required."""
import unittest

from analyze_image_b1 import GRID, audit, compare, crossing, pair, point


def trial(ep=15, sec=1., score=9200):
    return dict(hit=ep, good=True, rows=[dict(epoch=i, sec=i*sec/ep, ops=i*20000000000)
                                        for i in range(1, 51)], test=score, final=score)


def fixture():
    return [{m: trial() if m.startswith("B1") else trial(20, 1.5) for m in GRID} for _ in range(3)]


class TestDecision(unittest.TestCase):
    def test_delayed_test_required(self):
        rows = [dict(epoch=i, active=0, correct=8900, sec=i, ops=i*16582656000) for i in range(1, 51)]
        r = dict(n=1000, name="SGD", hit=3, test=8899, final=9400, good=False, rows=rows,
                 echo_bytes=0, peak_bytes=100000)
        audit(r, 1000)
        r["good"] = True
        with self.assertRaises(AssertionError):
            audit(r, 1000)

    def test_deadline_and_streak(self):
        rows = [dict(correct=8800)]*42 + [dict(correct=8900)]*8
        self.assertEqual(crossing(rows, 8900), 45)
        rows[42] = dict(correct=8899)
        self.assertIsNone(crossing(rows, 8900))

    def test_accuracy_margin_and_ties(self):
        p = dict(B1early=point(trial()), LS0=point(trial(20, 1.1, 9250)))
        self.assertTrue(pair(p, "B1early", ("LS0",))["win"])
        for key, v in (("test", 9251), ("final", 9251), ("sec", 1.), ("ops", p["B1early"]["ops"])):
            q = dict(p, LS0={**p["LS0"], key: v})
            self.assertFalse(pair(q, "B1early", ("LS0",))["win"])

    def test_first_visit_does_not_count(self):
        d = fixture()
        for g in d:
            g["B1direct"] = trial(11)
        self.assertFalse(compare(d, "B1direct")["seed_win"])
        d[1]["B1direct"] = d[2]["B1direct"] = trial(12)
        self.assertTrue(compare(d, "B1direct")["seed_win"])

    def test_failures_and_rotating_winners(self):
        d = fixture()
        d[0]["B1early"]["good"] = False
        self.assertTrue(compare(d, "B1early")["seed_win"])
        d[1]["B1early"]["good"] = False
        self.assertFalse(compare(d, "B1early")["seed_win"])
        d = fixture()
        d[0]["LS8"] = trial(18, .8)
        d[1]["LS0"] = trial(18, .8)
        self.assertTrue(compare(d, "B1early")["win"])
        self.assertFalse(compare(d, "B1early")["seed_win"])
        for grid in d:
            grid["SGD"]["good"] = False
        self.assertFalse(compare(d, "B1early", ("SGD",))["seed_win"])


if __name__ == "__main__":
    unittest.main()
