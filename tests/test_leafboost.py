import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from leafboost import Booster, Table
from leafboost.cli import auc, main

EXAMPLES = Path(__file__).parent.parent / "examples"
RNG = np.random.default_rng(0)


def curve(n=2000):
    x = RNG.uniform(-3, 3, (n, 4))
    return x, np.sin(x[:, 0]) * 3 + x[:, 1] ** 2 + RNG.normal(0, 0.1, n)


class Learning(unittest.TestCase):
    def test_first_split_matches_a_brute_force_search(self):
        for seed in range(20):
            rng = np.random.default_rng(seed)
            x, y = rng.integers(0, 9, (40, 3)).astype(float), rng.normal(size=40)
            x[rng.random(x.shape) < 0.1] = np.nan
            model = Booster(trees=1, depth=1, min_weight=3, rows=1, columns=1).fit(x, y)
            g, best = y.mean() - y, 0.0
            for j in range(3):
                known = np.unique(x[~np.isnan(x[:, j]), j])
                for cut in (known[:-1] + known[1:]) / 2:
                    for missing_left in (True, False):
                        left = np.where(np.isnan(x[:, j]), missing_left, x[:, j] <= cut)
                        if 3 <= left.sum() <= 37:
                            best = max(best, sum(g[s].sum() ** 2 / (s.sum() + 1) for s in (left, ~left))
                                       - g.sum() ** 2 / 41)
            self.assertAlmostEqual(model.forest[0].gain[0], best, places=9)

    def test_learns_curves(self):
        (x, y), (tx, ty) = curve(), curve()
        error = np.sqrt(np.mean((Booster().fit(x, y).predict(tx) - ty) ** 2))
        self.assertLess(error, 0.35)
        self.assertGreater(ty.std(), 2.5)

    def test_missing_values_carry_information(self):
        x = RNG.normal(size=(1000, 1))
        x[:400] = np.nan
        y = np.isnan(x[:, 0]).astype(float)
        p = Booster("chance", trees=50).fit(x, y).predict([[np.nan], [0.0]])
        self.assertGreater(p[0], 0.95)
        self.assertLess(p[1], 0.05)

    def test_probabilities_are_calibrated(self):
        x = RNG.uniform(size=(20_000, 1))
        y = (RNG.random(20_000) < x[:, 0]).astype(float)
        p = Booster("chance", trees=60, depth=3).fit(x, y).predict([[0.2], [0.5], [0.8]])
        np.testing.assert_allclose(p, [0.2, 0.5, 0.8], atol=0.06)

    def test_stops_early_on_noise_and_keeps_the_best_trees(self):
        x, y = RNG.normal(size=(500, 5)), RNG.normal(size=500)
        model = Booster(patience=10).fit(x[:300], y[:300], (x[300:], y[300:]))
        self.assertLess(len(model.history), 60)
        self.assertEqual(len(model.forest), int(np.argmin(model.history)) + 1 if min(model.history) < np.sqrt(
            np.mean((y[300:] - model.base) ** 2)) else len(model.forest))

    def test_explanations_add_up(self):
        x, y = curve(500)
        x[RNG.random(x.shape) < 0.1] = np.nan
        for goal, target in (("value", y), ("chance", (y > 2).astype(float))):
            model = Booster(goal, trees=40).fit(x, target)
            start, moved = model.explain(x)
            score, p = start + moved.sum(1), model.predict(x)
            np.testing.assert_allclose(score, p if goal == "value" else np.log(p / (1 - p)), atol=1e-6)
        self.assertGreater(model.importance()[:2].sum(), 0.85)

    def test_same_seed_same_model_and_json_round_trip(self):
        x, y = curve(300)
        one, two = (Booster(trees=20, seed=3).fit(x, y) for _ in range(2))
        with tempfile.TemporaryDirectory() as folder:
            one.save(Path(folder, "m.json"))
            again = Booster.load(Path(folder, "m.json"))
        np.testing.assert_array_equal(one.predict(x), two.predict(x))
        np.testing.assert_array_equal(one.predict(x), again.predict(x))

    def test_edge_cases(self):
        same = Booster(trees=5, rows=1).fit(np.ones((20, 2)), np.arange(20.0))
        self.assertAlmostEqual(same.predict(np.ones((1, 2)))[0], 9.5)
        for x, y, goal in (([[1.0]], [1.0, 2.0], "value"), ([[np.inf]], [1.0], "value"), ([[1.0]], [np.nan], "value"),
                           ([[1.0]], [2.0], "chance"), ([[1.0]], [1.0], "other")):
            with self.assertRaises(ValueError):
                Booster(goal).fit(x, y)
        with self.assertRaisesRegex(ValueError, "2 columns"):
            same.predict([[1.0]])


class Tables(unittest.TestCase):
    def test_new_data_is_treated_like_the_old(self):
        table = Table.learn({"a": ["1", "", "3"], "b": ["x", "y", "x"], "id": ["1", "2", "3"]}, {"id"})
        self.assertEqual(table.names, ["a", "b=x", "b=y"])
        np.testing.assert_array_equal(table.numbers({"b": ["never seen"], "a": ["NA"]}), [[np.nan, 0, 0]])
        with self.assertRaisesRegex(ValueError, "missing columns: b"):
            table.numbers({"a": ["1"]})
        with self.assertRaisesRegex(ValueError, "--skip name"):
            Table.learn({"name": [f"n{i}" for i in range(50)]}, set())

    def test_auc(self):
        y, p = np.array([0, 0, 1, 1.0]), np.array([0.1, 0.4, 0.4, 0.8])
        self.assertAlmostEqual(auc(y, p), 0.875)


class CommandLine(unittest.TestCase):
    def test_example(self):
        def cli(*args):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                code = main([str(a) for a in args])
            return code, out.getvalue()

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "m.json")
            code, text = cli("train", EXAMPLES / "customers.csv", "--target", "left", "--skip", "customer", "--model", path)
            self.assertEqual(code, 0, text)
            self.assertGreater(float(text.split("ranking  ")[1][:5]), 0.7)
            text = cli("predict", path, EXAMPLES / "new.csv", "--explain", 2)[1]
            chances = [float(line.split()[-1]) for line in text.splitlines() if line.startswith("row")]
            self.assertGreater(chances[0], 0.7)
            self.assertLess(chances[1], 0.2)
            self.assertEqual(json.loads(path.read_text())["kinds"], ["no", "yes"])
        self.assertEqual(cli("train", EXAMPLES / "customers.csv", "--target", "nope")[0], 2)


if __name__ == "__main__":
    unittest.main()
