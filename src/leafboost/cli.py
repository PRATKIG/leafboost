from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import Booster, Table, __version__
from .table import is_numeric, number, read_csv


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """The chance that a random yes scores higher than a random no."""
    values, place, count = np.unique(p, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[place]
    yes = y.sum()
    return float((rank[y == 1].sum() - yes * (yes + 1) / 2) / (yes * (len(y) - yes)))


def train(args) -> None:
    data = read_csv(args.data)
    if args.target not in data:
        raise ValueError(f"there is no column named {args.target}")
    target = [v.strip() for v in data[args.target]]
    kinds = sorted(set(target))
    if len(kinds) == 2:
        goal, y = "chance", np.array([float(v == kinds[1]) for v in target])
    elif is_numeric(target):
        goal, y, kinds = "value", np.array([number(v) for v in target]), []
    else:
        raise ValueError(f"'{args.target}' must be a number or have exactly two values, it has {len(kinds)}")
    order = np.random.default_rng(args.seed).permutation(len(y))
    held, tune, rest = np.split(order, [len(y) // 5, len(y) // 5 * 2])  # 20% test, 20% to know when to stop
    if len(held) < 2:
        raise ValueError("there are too few rows")
    names = list(data)
    table = Table.learn({n: [data[n][i] for i in np.r_[rest, tune]] for n in names}, {args.target, *args.skip})
    x = table.numbers(data)
    model = Booster(goal=goal, depth=args.depth, rate=args.rate, trees=args.trees, seed=args.seed)
    model.fit(x[rest], y[rest], (x[tune], y[tune]))
    p, truth = model.predict(x[held]), y[held]
    print(f"{len(rest)} rows to learn, {len(tune)} to decide when to stop, {len(held)} for the test")
    print(f"{len(model.forest)} trees\n")
    if goal == "value":
        print(f"  typical error  {np.sqrt(np.mean((truth - p) ** 2)):.3f}")
        print(f"  always the mean  {np.sqrt(np.mean((truth - y[rest].mean()) ** 2)):.3f}")
    else:
        common = max(truth.mean(), 1 - truth.mean())
        print(f"  correct  {np.mean((p > 0.5) == truth):.1%} (always the common answer: {common:.1%})")
        if 0 < truth.mean() < 1:
            print(f"  ranking  {auc(truth, p):.3f} (0.5 is guessing, 1 is perfect)")
    print("\nMost useful")
    share = model.importance()
    for i in np.argsort(-share)[:8]:
        if share[i] > 0:
            print(f"  {table.names[i]:<20}{share[i]:>6.1%}")
    if args.model:
        Path(args.model).write_text(json.dumps(
            {"target": args.target, "kinds": kinds, "columns": table.columns, "booster": model.to_dict()}))


def predict(args) -> None:
    saved = json.loads(Path(args.model).read_text())
    table, model = Table([tuple(c) for c in saved["columns"]]), Booster.from_dict(saved["booster"])
    x = table.numbers(read_csv(args.data))
    label = f"chance of {saved['target']}={saved['kinds'][1]}" if saved["kinds"] else saved["target"]
    start, moved = model.explain(x)
    for i, p in enumerate(model.predict(x), 1):
        print(f"row {i}: {label} {p:.3f}")
        if args.explain:
            row = moved[i - 1]
            for j in np.argsort(-np.abs(row))[:args.explain]:
                value = f" = {x[i - 1, j]:g}" if table.columns[j][1] is None else (" yes" if x[i - 1, j] else " no")
                print(f"    {row[j]:+.3f}  {table.names[j]}{value}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="leafboost", description="Learn from a CSV file with gradient boosted trees.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(required=True, metavar="command")
    t = commands.add_parser("train", help="learn a model and test it on rows it has not seen")
    t.add_argument("data")
    t.add_argument("--target", required=True, help="column to predict")
    t.add_argument("--skip", action="append", default=[], metavar="COLUMN", help="column to leave out, such as an id")
    t.add_argument("--model", metavar="FILE", help="save the model as JSON")
    t.add_argument("--trees", type=int, default=500)
    t.add_argument("--depth", type=int, default=4)
    t.add_argument("--rate", type=float, default=0.05)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(run=train)
    p = commands.add_parser("predict", help="use a saved model on new rows")
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("--explain", type=int, default=0, metavar="N", help="show the N strongest reasons")
    p.set_defaults(run=predict)
    args = parser.parse_args(argv)
    try:
        args.run(args)
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(f"leafboost: {error}", file=sys.stderr)
        return 2
