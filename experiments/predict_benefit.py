"""Experiment 15. Calibrate, save all forecasts, then measure the held-out interventions."""
import argparse
import copy
import json
from datetime import datetime, timezone

import torch
from torch.nn import functional as F

import image_b1 as image
import operation_replication as mod
from gradient_forecast import K, MODELS, RIDGE, features, fit, predict

FOLDER = image.ROOT/"results"/"forecast"
STEM = "v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20"
CAL = STEM+"_add-mul_s8401-4"
EVAL = STEM+"_sub-x2y2_s8501-8"
CAL_SEEDS = tuple(range(8401, 8405))
EVAL_SEEDS = tuple(range(8501, 8509))
RECHECK = "v1_B1-C_a25_m9_p97f20-30-40-50_u201-400_v50t6000d200_M1-10k_u41-160_201-400_v20t900d100_g512_r1_b20_recheck_sub40-50_x2y230_M1kearly_s8601-8"
NEW_SEEDS = tuple(range(8601, 8609))
FRACTIONS = (20, 30, 40, 50)
BENEFIT = 20


def grid(dev):
    ops = ("add", "mul") if dev else ("sub", "x2y2")
    settings = [(op, f, "direct") for op in ops for f in FRACTIONS]
    settings += [("mnist", n, w) for n in image.SIZES for w in ("early", "direct")]
    return [dict(op=op, size=n, window=w, seed=s) for s in (CAL_SEEDS if dev else EVAL_SEEDS)
            for op, n, w in settings]


def recheck_grid():
    settings = [("sub", 40, "direct"), ("sub", 50, "direct"), ("x2y2", 30, "direct"),
                ("mnist", 1000, "early")]
    return [dict(op=op, size=n, window=w, seed=s) for s in NEW_SEEDS for op, n, w in settings]


def spec(case):
    if case["op"] == "mnist":
        start, stop = image.GRID["B1"+case["window"]]
        return dict(start=start*20, stop=stop*20, every=20, deadline=900, delay=100,
                    threshold=image.SIZES[case["size"]][1]//100)
    return dict(start=200, stop=400, every=50, deadline=6000, delay=200, threshold=99)


def passes(correct, n, pc):
    return correct is not None and correct*100 >= pc*n


def benefit(arms, test=False):
    edl, control = arms["B1"], arms["control"]
    return bool(edl["retained"] and (not test or edl["test_pass"]) and not control["failure"]
                and (control["hit"] is None or 100*edl["hit"] <= (100-BENEFIT)*control["hit"]))


class Pair:
    def __init__(self, case, raw):
        self.case, self.cfg = case, spec(case)
        self.image = case["op"] == "mnist"
        seed, n = case["seed"], case["size"]
        if self.image:
            model, x, y, self.val, self.vy, self.test, self.ty, order = image.prepare(raw, n, seed)
            self.order = order.flatten(0, 1)
            self.lr = image.SIZES[n][0]
            self.plain = F.one_hot(y, 10).float()
            self.smooth = self.plain*.9+.01
        else:
            model, x, y, rest, labels = mod.setup(case["op"], n/100, seed)
            self.val, self.test = rest.chunk(2)
            self.vy, self.ty = labels.chunk(2)
            self.plain = mod.target(y, 97, False)
            self.smooth = mod.target(y, 97, True)
        self.model, self.x, self.y = model, x, y
        self.buf = [torch.zeros_like(p) for p in model.parameters()]

    def steps(self, model, buf, end, echo):
        early = end <= self.cfg["stop"]
        target = self.plain if early else self.smooth
        if self.image:
            for idx in self.order[end-20:end].unbind():
                image.update(model, self.x, target, idx, buf, self.lr, echo)
        elif echo is not None:
            for _ in range(50):
                echo.step()
        else:
            for _ in range(50):
                mod.analytic_step(model, self.x, target, dict(enumerate(buf)), 1. if early else 2.)

    def observe(self, model, end, arm, test):
        logits = model(self.val)
        if not torch.isfinite(logits).all().item():
            arm["failure"] = end
            return True
        correct = (logits.argmax(1) == self.vy).sum().item()
        arm["counts"].append(correct)
        pc = self.cfg["threshold"]
        if arm["hit"] is None:
            if len(arm["counts"]) >= 3 and passes(min(arm["counts"][-3:]), len(self.vy), pc):
                arm["hit"] = end
            elif end == self.cfg["deadline"]:
                return True
        if arm["hit"] is not None and end == arm["hit"]+self.cfg["delay"]:
            arm["retained"] = passes(correct, len(self.vy), pc)
            if test:
                z = model(self.test)
                assert torch.isfinite(z).all()
                arm["test"] = (z.argmax(1) == self.ty).sum().item()
                arm["test_pass"] = passes(arm["test"], len(self.ty), pc)
            return True
        return False

    @torch.no_grad()
    def run(self, mode, expected=None):
        c = self.cfg
        arm = dict(counts=[], hit=None, retained=False, failure=None, test=None, test_pass=None)
        done, test = False, mode == "evaluate"
        for t in range(c["every"], c["start"]+1, c["every"]):
            self.steps(self.model, self.buf, t, None)
            if mode != "forecast" and not done:
                done = self.observe(self.model, t, arm, test)
        assert not arm["failure"]
        row = dict(case=self.case, cfg=c, ntrain=len(self.x), nval=len(self.vy), ntest=len(self.ty),
                   features=features(self.model, self.x, self.y, self.case["seed"], c["start"]))
        if mode == "forecast":
            return row
        if test:
            assert all(row[k] == expected[k] for k in row), "forecast state changed"
        arms = {}
        for name in ("B1", "control"):
            result = copy.deepcopy(arm)
            arms[name] = result
            if done:
                continue
            model = copy.deepcopy(self.model)
            buf = [v.clone() for v in self.buf]
            echo = None
            if name == "B1":
                echo = (image.Block(model, self.x, self.lr) if self.image else
                        mod.Factored(model, self.x, self.y, dict(zip(mod.NAMES, buf, strict=True)), "B1"))
            tail = None
            for end in range(c["start"]+c["every"], c["deadline"]+c["delay"]+1, c["every"]):
                if end > c["stop"]:
                    echo = None
                if not self.image and end > c["stop"]:
                    if tail is None:
                        v = dict(enumerate(buf))
                        tail = mod.Block(lambda: mod.analytic_step(model, self.x, self.smooth, v, 2.))
                    tail.advance()
                else:
                    self.steps(model, buf, end, echo)
                if self.observe(model, end, result, test):
                    break
        row.update(arms=arms, benefit=benefit(arms))
        return row


def load(path):
    meta, *rows = map(json.loads, path.read_text().splitlines())
    return meta, rows


def fitted(calibration):
    assert [r["case"] for r in calibration] == grid(True)
    return {name: fit([r["features"] for r in calibration], [r["benefit"] for r in calibration], fields)
            for name, fields in MODELS.items()}


def setting_key(case):
    return case["op"] == "mnist", case["size"], case["window"]


def forecast(models, calibration, row):
    scores = {k: predict(m, row["features"]) for k, m in models.items()}
    group = [r["benefit"] for r in calibration if setting_key(r["case"]) == setting_key(row["case"])]
    scores["setting"] = sum(group)/len(group)-.5
    return scores


def stamp():
    return datetime.now(timezone.utc).isoformat()


def path_for(mode, tag="", recheck=False):
    study = RECHECK if recheck else EVAL
    return FOLDER/({"calibrate": CAL, "forecast": study+"_predictions", "evaluate": study+"_outcomes"}[mode]
                  +tag+".jsonl")


def stage(mode, tag, raw, recheck=False):
    cases = recheck_grid() if recheck else grid(mode == "calibrate")
    meta = dict(mode=mode, started=stamp(), gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                precision=torch.get_float32_matmul_precision(), deterministic=True, sample=K,
                ridge=RIDGE, benefit_percent=BENEFIT, cases=cases)
    forecasts = [None]*len(cases)
    if mode != "calibrate":
        calibration = load(path_for("calibrate", tag))[1]
    if mode == "forecast":
        meta["models"] = fitted(calibration)
    if mode == "evaluate":
        saved, forecasts = load(path_for("forecast", tag, recheck))
        assert [r["case"] for r in forecasts] == cases
        assert saved["models"] == fitted(calibration)
        assert all(r["scores"] == forecast(saved["models"], calibration, r) for r in forecasts)
    with path_for(mode, tag, recheck).open("x") as f:
        print(json.dumps(meta, allow_nan=False), file=f, flush=True)
        for i, (case, prior) in enumerate(zip(cases, forecasts, strict=True), 1):
            row = Pair(case, raw).run(mode, prior)
            if mode == "forecast":
                row["scores"] = forecast(meta["models"], calibration, row)
            row["saved"] = stamp()
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f, flush=True)
            if i % (4 if recheck else 12) == 0:
                print(mode, i, "of", len(cases), row["saved"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = ("calibrate", "forecast", "evaluate")
    parser.add_argument("--stage", choices=modes)
    parser.add_argument("--recheck", action="store_true", help="repeat mixed settings with the frozen predictor")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.tag and not args.tag.isalnum():
        parser.error("choose an alphanumeric tag")
    if args.recheck and args.stage == "calibrate":
        parser.error("the recheck reuses the calibration data")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    FOLDER.mkdir(exist_ok=True)
    raw = image.mnist("cpu")
    stages = modes[1:] if args.recheck else modes
    for mode in ([args.stage] if args.stage else stages):
        stage(mode, args.tag, raw, args.recheck)


if __name__ == "__main__":
    main()
