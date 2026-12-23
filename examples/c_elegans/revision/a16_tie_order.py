"""A16 (post hoc): dependence of the composition-constraint results on tied scores.

Exact ties in a score matrix are broken by row and column order. Each check permutes the order
of cells and identities within the archived score matrices and decodes them again; no scorer is
refitted, and orderings are sampled, not enumerated.

  all_scorers.csv          fine-identity matches of greedy and optimal decoding, 200 orderings
  rule_orders.csv          the three pre-specified conditions for Seurat and SingleR on the
                           Cole-Yanai stages, one row per ordering (500; draw 0 is the archived order)
  rule_orders_summary.csv  the same, summarised by tool and stage
  singler_cells.csv        SingleR labels that differ from the archived order, cell by cell, 500 orderings

The random streams depend on the loop order, so do not reorder the loops.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _cli import argument_parser, fresh_output_directory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import constraint_benchmark as cb  # noqa: E402
import stage1_benchmark as s1  # noqa: E402

SCORERS = ("LR", "CH_S", "CH_L", "PC", "NN", "SR", "SU")
STAGES = ("CY15", "CY28", "CY51")


def load_scores(scores, dataset, scorer):
    matrices = []
    for fold in cb.make_folds(dataset):
        table = pd.read_csv(scores / dataset.name / scorer / f"{fold.name}.csv", index_col=0)
        table.index = table.index.astype(str)
        matrices.append((fold, table.loc[list(fold.target), list(fold.identities)]))
    return matrices


def shuffled(rng, table):
    rows = rng.permutation(len(table.index))
    return table.iloc[rows, rng.permutation(len(table.columns))]


def all_scorers(datasets, scores, draws=200, seed=20261220):
    rng = np.random.default_rng(seed)
    rows = []
    for dataset in datasets:
        fine = s1._metric_masks(dataset)[0]
        truth = dataset.cells["label"].astype(str)
        for scorer in SCORERS:
            original = {"greedy": 0, "optimal": 0}
            permuted = {decoder: np.zeros(draws) for decoder in original}
            tied = total = 0
            for fold, table in load_scores(scores, dataset, scorer):
                top = np.sort(table.to_numpy(), axis=1)[:, -2:]
                tied += int(np.isclose(top[:, 0], top[:, 1], rtol=0, atol=1e-12).sum())
                total += len(table)
                mask, labels = fine.loc[table.index], truth.loc[table.index]

                def matches(order, decoder):
                    called = cb.decode(order, fold.capacities, decoder).loc[labels.index]
                    return int(((called == labels) & mask).sum())

                for decoder in original:
                    original[decoder] += matches(table, decoder)
                for draw in range(draws):
                    order = shuffled(rng, table)
                    for decoder in original:
                        permuted[decoder][draw] += matches(order, decoder)
            for decoder, values in permuted.items():
                rows.append({
                    "dataset": dataset.name, "scorer": scorer, "decoder": decoder,
                    "fine_original": original[decoder], "perm_mean": values.mean(),
                    "perm_min": values.min(), "perm_max": values.max(),
                    "top2_tied_rows": tied, "rows": total,
                })
    return pd.DataFrame(rows)


def rule_orders(datasets, scores, draws=500, seed=20261221):
    rows = []
    for scorer in ("SU", "SR"):
        rng = np.random.default_rng(seed)
        for name in STAGES:
            dataset = datasets[name]
            fine, group = s1._metric_masks(dataset)
            truth = dataset.cells["label"].astype(str)
            matrices = load_scores(scores, dataset, scorer)
            for draw in range(draws + 1):
                deltas, counts = [], dict.fromkeys(
                    ("fine_argmax", "fine_optimal", "group_argmax", "group_optimal"), 0
                )
                for fold, table in matrices:
                    order = table if draw == 0 else shuffled(rng, table)
                    labels = truth.loc[table.index]
                    by_decoder = {}
                    for decoder in ("argmax", "optimal"):
                        match = cb.decode(order, fold.capacities, decoder).loc[table.index] == labels
                        by_decoder[decoder] = int((match & fine.loc[table.index]).sum())
                        counts[f"fine_{decoder}"] += by_decoder[decoder]
                        counts[f"group_{decoder}"] += int((match & group.loc[table.index]).sum())
                    deltas.append(by_decoder["optimal"] - by_decoder["argmax"])
                improved, worsened = sum(d > 0 for d in deltas), sum(d < 0 for d in deltas)
                conditions = {
                    "fine_gain_positive": sum(deltas) > 0,
                    "improved_at_least_worsened": improved >= worsened,
                    "group_not_lower": counts["group_optimal"] >= counts["group_argmax"],
                }
                rows.append({
                    "scorer": scorer, "dataset": name, "draw": draw, **counts,
                    "fine_gain": sum(deltas), "embryos_improved": improved,
                    "embryos_worsened": worsened, **conditions, "rule_holds": all(conditions.values()),
                })
    return pd.DataFrame(rows)


def summarise(orders):
    rows = []
    for (scorer, name), part in orders.groupby(["scorer", "dataset"], sort=False):
        original, sampled = part[part.draw.eq(0)].iloc[0], part[part.draw.gt(0)]
        failing = sampled[~sampled.rule_holds]
        only_group = failing.fine_gain_positive & failing.improved_at_least_worsened
        rows.append({
            "scorer": scorer, "dataset": name, "orderings": len(sampled),
            "original_holds": original.rule_holds, "original_fine_gain": original.fine_gain,
            "holds": int(sampled.rule_holds.sum()), "fails": len(failing),
            "fails_only_on_group": int(only_group.sum()),
            "fine_gain_min": sampled.fine_gain.min(), "fine_gain_mean": sampled.fine_gain.mean(),
            "fine_gain_max": sampled.fine_gain.max(),
            "fine_optimal_min": sampled.fine_optimal.min(), "fine_optimal_max": sampled.fine_optimal.max(),
        })
    return pd.DataFrame(rows)


def singler_cells(datasets, scores, draws=500, seed=20261221):
    rng = np.random.default_rng(seed)
    rows = []
    for name in STAGES:
        changed = {"argmax": 0, "optimal": 0}
        cells = 0
        for fold, table in load_scores(scores, datasets[name], "SR"):
            cells += len(table)
            base = {d: cb.decode(table, fold.capacities, d).loc[table.index] for d in changed}
            for _ in range(draws):
                order = shuffled(rng, table)
                for decoder in changed:
                    called = cb.decode(order, fold.capacities, decoder).loc[table.index]
                    changed[decoder] += int((called != base[decoder]).sum())
        rows += [
            {"dataset": name, "decoder": d, "cells": cells, "orderings": draws, "changed_labels": n}
            for d, n in changed.items()
        ]
    return pd.DataFrame(rows)


def main():
    parser = argument_parser(__doc__)
    args = parser.parse_args()
    scores = args.repo_root / "runs/m16_constraint_benchmark/scores"
    datasets = s1.load_real_datasets(args.repo_root)
    by_name = {dataset.name: dataset for dataset in datasets}
    output_dir = fresh_output_directory(parser, args.output_dir)
    orders = rule_orders(by_name, scores)
    summary = summarise(orders)
    orders.to_csv(output_dir / "rule_orders.csv", index=False)
    summary.to_csv(output_dir / "rule_orders_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    singler_cells(by_name, scores).to_csv(output_dir / "singler_cells.csv", index=False)
    all_scorers(datasets, scores).to_csv(output_dir / "all_scorers.csv", index=False)


if __name__ == "__main__":
    main()
