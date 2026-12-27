"""Turn CSV columns into numbers. Text columns become one yes/no column per value."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EMPTY = {"", "na", "nan", "null", "none"}


def number(text: str) -> float:
    return float("nan") if text.strip().lower() in EMPTY else float(text)


def is_numeric(values: list[str]) -> bool:
    try:
        return any(not np.isnan(number(v)) for v in values)
    except ValueError:
        return False


def read_csv(path: str | Path) -> dict[str, list[str]]:
    with open(path, newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"{path} has no rows")
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path}: some rows have more or fewer cells than the header")
    return {name: [row[name] for row in rows] for name in rows[0]}


@dataclass
class Table:
    """Remembers how the training data was turned into numbers, so new data is treated the same way."""

    columns: list[tuple[str, str | None]]  # (column, value) or (column, None) for a number

    @classmethod
    def learn(cls, data: dict[str, list[str]], skip: set[str], most: int = 30) -> Table:
        columns = []
        for name, values in data.items():
            if name in skip:
                continue
            if is_numeric(values):
                columns.append((name, None))
                continue
            kinds = sorted({v.strip() for v in values if v.strip().lower() not in EMPTY})
            if len(kinds) > most:
                raise ValueError(f"column '{name}' has {len(kinds)} different texts. Leave it out with --skip {name}")
            columns += [(name, kind) for kind in kinds]
        if not columns:
            raise ValueError("there are no columns to learn from")
        return cls(columns)

    @property
    def names(self) -> list[str]:
        return [name if kind is None else f"{name}={kind}" for name, kind in self.columns]

    def numbers(self, data: dict[str, list[str]]) -> np.ndarray:
        if missing := {name for name, _ in self.columns} - data.keys():
            raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
        return np.array([[number(v) for v in data[name]] if kind is None else
                         [float(v.strip() == kind) for v in data[name]] for name, kind in self.columns]).T
