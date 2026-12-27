"""Second-order gradient boosting on histograms, the method behind XGBoost and LightGBM."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

BINS = 255  # the last code, 255, is kept for missing values


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


@dataclass
class Tree:
    feature: np.ndarray  # -1 marks a leaf
    threshold: np.ndarray  # go left if the value is at most this
    missing_left: np.ndarray
    left: np.ndarray  # the right child is always the next one
    value: np.ndarray
    gain: np.ndarray

    def walk(self, x: np.ndarray):
        """Yield (rows, feature, nodes before, nodes after) level by level."""
        node, rows = np.zeros(len(x), int), np.arange(len(x))
        while len(rows := rows[self.feature[node[rows]] >= 0]):
            here = node[rows]
            feature = self.feature[here]
            v = x[rows, feature]
            go_left = np.where(np.isnan(v), self.missing_left[here], v <= self.threshold[here])
            node[rows] = np.where(go_left, self.left[here], self.left[here] + 1)
            yield rows, feature, here, node[rows]

    def predict(self, x: np.ndarray) -> np.ndarray:
        out = np.full(len(x), self.value[0])
        for rows, _, _, after in self.walk(x):
            out[rows] = self.value[after]
        return out


@dataclass
class Booster:
    """goal is "value" for numbers and "chance" for yes/no targets given as 1 and 0."""

    goal: str = "value"
    trees: int = 300
    rate: float = 0.1
    depth: int = 5
    min_weight: float = 5.0  # smallest sum of second derivatives in a leaf. For "value" this is a number of rows
    shrink: float = 1.0  # pulls leaf values towards zero
    min_gain: float = 0.0
    rows: float = 0.8  # share of the rows each tree sees
    columns: float = 0.8  # share of the features each tree sees
    patience: int = 30  # stop after this many trees without progress on the validation data
    seed: int = 0
    base: float = field(default=0.0, init=False)
    forest: list[Tree] = field(default_factory=list, init=False, repr=False)
    width: int = field(default=0, init=False)
    history: list[float] = field(default_factory=list, init=False, repr=False)

    def fit(self, x, y, valid: tuple | None = None) -> Booster:
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.goal not in ("value", "chance"):
            raise ValueError('goal must be "value" or "chance"')
        if x.ndim != 2 or len(x) != len(y) or not len(y):
            raise ValueError("x must be a table with one row for every y")
        if np.isinf(x).any() or not np.isfinite(y).all():
            raise ValueError("x may not contain infinity, and y may not contain missing values")
        if self.goal == "chance" and not np.isin(y, (0, 1)).all():
            raise ValueError("y must only contain 0 and 1")
        rng, self.width = np.random.default_rng(self.seed), x.shape[1]
        mean = y.mean()
        self.base = float(mean if self.goal == "value" else np.log((mean + 1e-6) / (1 - mean + 1e-6)))
        self.forest, self.history = [], []
        edges = [self._edges(x[:, j]) for j in range(self.width)]
        codes = np.stack([np.where(np.isnan(x[:, j]), BINS, np.searchsorted(edges[j], x[:, j]))
                          for j in range(self.width)], axis=1)
        score = np.full(len(y), self.base)
        if valid:
            vx, vy = np.asarray(valid[0], float), np.asarray(valid[1], float)
            vscore, best, best_at = np.full(len(vy), self.base), np.inf, 0
        for number in range(1, self.trees + 1):
            if self.goal == "value":
                g, h = score - y, np.ones(len(y))
            else:
                p = sigmoid(score)
                g, h = p - y, np.maximum(p * (1 - p), 1e-12)
            picked = np.flatnonzero(rng.random(len(y)) < self.rows) if self.rows < 1 else np.arange(len(y))
            count = max(round(self.columns * self.width), 1)
            features = np.sort(rng.choice(self.width, count, replace=False))
            tree = self._grow(codes[picked], g[picked], h[picked], edges, features)
            self.forest.append(tree)
            score += tree.predict(x)
            if valid:
                vscore += tree.predict(vx)
                self.history.append(self._loss(vy, vscore))
                if self.history[-1] < best - 1e-9:
                    best, best_at = self.history[-1], number
                elif number - best_at >= self.patience:
                    break
        if valid:
            self.forest = self.forest[:best_at]
        return self

    @staticmethod
    def _edges(column: np.ndarray) -> np.ndarray:
        """Cut points between bins, halfway between two values that really occur."""
        values = np.unique(column[~np.isnan(column)])
        if len(values) > BINS:
            values = np.unique(np.quantile(column[~np.isnan(column)], np.linspace(0, 1, BINS), method="nearest"))
        return (values[:-1] + values[1:]) / 2

    def _grow(self, codes, g, h, edges, features) -> Tree:
        """Grow one level at a time. All nodes of a level share one histogram per feature."""
        size = BINS + 1
        parts = {k: [] for k in ("feature", "threshold", "missing_left", "left", "value", "gain")}
        place, rows, level = np.zeros(len(g), int), np.arange(len(g)), 1
        total_g, total_h, made = np.array([g.sum()]), np.array([h.sum()]), 1
        for depth in range(self.depth + 1):
            best = np.full(level, self.min_gain + 1e-12)
            feature, threshold = np.full(level, -1), np.zeros(level)
            missing_left, cut = np.zeros(level, bool), np.zeros(level, int)
            parent = total_g ** 2 / (total_h + self.shrink)
            for j in features if depth < self.depth else ():
                if not len(edges[j]):
                    continue
                where = place * size + codes[rows, j]
                hist_g = np.bincount(where, g[rows], level * size).reshape(level, size)
                hist_h = np.bincount(where, h[rows], level * size).reshape(level, size)
                last = len(edges[j])
                left_g, left_h = hist_g[:, :last].cumsum(1), hist_h[:, :last].cumsum(1)
                for to_left in (False, True) if hist_h[:, BINS].any() else (False,):
                    lg = left_g + hist_g[:, BINS:] if to_left else left_g
                    lh = left_h + hist_h[:, BINS:] if to_left else left_h
                    rg, rh = total_g[:, None] - lg, total_h[:, None] - lh
                    gain = lg ** 2 / (lh + self.shrink) + rg ** 2 / (rh + self.shrink) - parent[:, None]
                    gain[(lh < self.min_weight) | (rh < self.min_weight)] = -np.inf
                    at = gain.argmax(1)
                    top = gain[np.arange(level), at]
                    better = top > best
                    best[better], feature[better], cut[better] = top[better], j, at[better]
                    threshold[better], missing_left[better] = edges[j][at[better]], to_left
            split = feature >= 0
            left = np.where(split, made + 2 * (np.cumsum(split) - 1), -1)
            for key, column in (("feature", feature), ("threshold", threshold), ("missing_left", missing_left),
                                ("left", left), ("value", -self.rate * total_g / (total_h + self.shrink)),
                                ("gain", np.where(split, best, 0.0))):
                parts[key].append(column)
            if not split.any():
                break
            keep = split[place]
            rows, place = rows[keep], place[keep]
            code = codes[rows, feature[place]]
            go_left = np.where(code == BINS, missing_left[place], code <= cut[place])
            place = left[place] - made + np.where(go_left, 0, 1)
            made, level = made + 2 * split.sum(), 2 * split.sum()
            total_g, total_h = np.bincount(place, g[rows], level), np.bincount(place, h[rows], level)
        return Tree(**{k: np.concatenate(v) for k, v in parts.items()})

    def _loss(self, y, score) -> float:
        if self.goal == "value":
            return float(np.sqrt(np.mean((y - score) ** 2)))
        return float(np.mean(np.logaddexp(0, score) - y * score))

    def _table(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != self.width:
            raise ValueError(f"this model needs {self.width} columns")
        return x

    def predict(self, x) -> np.ndarray:
        """Numbers for "value", probabilities for "chance"."""
        x = self._table(x)
        score = self.base + sum((t.predict(x) for t in self.forest), np.zeros(len(x)))
        return score if self.goal == "value" else sigmoid(score)

    def explain(self, x) -> tuple[float, np.ndarray]:
        """How much each feature moved each prediction. The start value plus a row adds up to its score.

        For "chance" the unit is log-odds, before the score becomes a probability.
        """
        x = self._table(x)
        start, moved = self.base, np.zeros_like(x)
        for tree in self.forest:
            start += tree.value[0]
            for rows, feature, before, after in tree.walk(x):
                moved[rows, feature] += tree.value[after] - tree.value[before]
        return start, moved

    def importance(self) -> np.ndarray:
        """Each feature's share of the total gain."""
        total = np.zeros(self.width)
        for tree in self.forest:
            used = tree.feature >= 0
            np.add.at(total, tree.feature[used], tree.gain[used])
        return total / total.sum() if total.sum() else total

    def to_dict(self) -> dict:
        data = {k: v for k, v in asdict(self).items() if k not in ("forest", "history")}
        return data | {"forest": [{k: v.tolist() for k, v in vars(t).items()} for t in self.forest]}

    @classmethod
    def from_dict(cls, data: dict) -> Booster:
        data = dict(data)
        forest, base, width = data.pop("forest"), data.pop("base"), data.pop("width")
        model = cls(**data)
        model.base, model.width = base, width
        model.forest = [Tree(**{k: np.array(v) for k, v in t.items()}) for t in forest]
        return model

    def save(self, path: str | Path) -> None:
        """Plain JSON, so loading a model can never run code."""
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | Path) -> Booster:
        return cls.from_dict(json.loads(Path(path).read_text()))
