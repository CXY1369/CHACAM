"""Count available references and score-evaluable sister pairs in the archived pipeline."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from _cli import argument_parser, fresh_output_directory


ARCHIVE = Path("runs/c_elegans_tintori16.before-alias-fix")
BASELINE = Path("runs/tintori_alias_rerun_2026-12-15/baseline/derived")
REPORT = Path("data/reference/derived/conversion_report.json")


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text())


def label_index(rows, label_column):
    by_label = defaultdict(set)
    keys = set()
    for row in rows:
        fold, cell = row["sample_id"], row["cell_id"]
        if row.get("fold", fold) != fold or (fold, cell) in keys:
            raise ValueError(f"Invalid fold or duplicate cell for {fold}/{cell}")
        keys.add((fold, cell))
        by_label[fold, row[label_column]].add(cell)
    return by_label, keys


def make_summary(repo_root):
    archive = repo_root / ARCHIVE
    manifest = read_json(archive / "manifest.json")
    groups = {g["name"]: g for g in manifest["config"]["ambiguity_groups"]}
    folds = sorted(manifest["folds"])
    if not groups or any(len(g["candidates"]) != 2 or not g["references"] for g in groups.values()):
        raise ValueError("Expected binary ambiguity groups and configured references")
    labels, label_keys = label_index(read_csv(repo_root / BASELINE / "cells.csv"), "label")
    predictions, prediction_keys = label_index(read_csv(archive / "predictions.csv"), "stage1_label")
    if label_keys != prediction_keys or {fold for fold, _ in label_keys} != set(folds):
        raise ValueError("Baseline labels, archived predictions and manifest folds differ")

    # Check the constructed C labels against the current converter's bookkeeping.
    c_labels = defaultdict(set)
    for row in read_json(repo_root / REPORT)["ms_c_decisions"]:
        if row["result"] in {"Ca", "Cp"}:
            c_labels[row["sample_id"], row["result"]].add(row["cell_id"])
    for fold in folds:
        for identity in ("Ca", "Cp"):
            if c_labels[fold, identity] != labels[fold, identity]:
                raise ValueError(f"Constructed label {fold}/{identity} differs across inputs")

    # Preserve the multiplicity of archived L–R rows. A reference is evaluable
    # only when both candidate cells have evidence from the same reference cell.
    evidence = defaultdict(lambda: defaultdict(Counter))
    for row in read_csv(archive / "cci_evidence.csv"):
        fold, name = row["fold"], row["group"]
        reference, ref_cell, bucket_cell = (row[k] for k in ("reference_identity", "reference_cell", "bucket_cell"))
        if (
            fold != row["sample_id"] or fold not in folds
            or reference not in groups[name]["references"]
            or ref_cell not in predictions[fold, reference]
            or bucket_cell not in predictions[fold, name]
        ):
            raise ValueError(f"Orphaned archived evidence in {fold}/{name}/{reference}")
        evidence[fold, name, reference, ref_cell][bucket_cell][row["ligand"], row["receptor"]] += 1

    per_fold = []
    for name, group in groups.items():
        for fold in folds:
            bucket = sorted(predictions[fold, name])
            for reference in group["references"]:
                available = labels[fold, reference]
                predicted = predictions[fold, reference]
                scored = []
                for ref_cell in sorted(predicted):
                    by_candidate = evidence[fold, name, reference, ref_cell]
                    if not by_candidate:
                        continue
                    if (
                        len(bucket) != 2 or set(by_candidate) != set(bucket)
                        or by_candidate[bucket[0]] != by_candidate[bucket[1]]
                    ):
                        raise ValueError(f"Unpaired evidence in {fold}/{name}/{reference}/{ref_cell}")
                    scored.append(ref_cell)
                per_fold.append({
                    "bar": name,
                    "fold": fold,
                    "reference": reference,
                    "constructed_reference_cells": "|".join(sorted(available)),
                    "predicted_reference_cells": "|".join(sorted(predicted)),
                    "matching_reference_cells": "|".join(sorted(available & predicted)),
                    "stage1_bucket_cells": "|".join(bucket),
                    "evaluable_reference_cells": "|".join(scored),
                })

    summary = []
    for name, group in groups.items():
        references = group["references"]
        scopes = [
            ("any_configured_reference", references, any),
            ("all_configured_references", references, all),
            *(("per_reference", [reference], all) for reference in references),
        ]
        for scope, selected, combine in scopes:
            grouped = {
                fold: [
                    row for row in per_fold
                    if row["bar"] == name and row["fold"] == fold and row["reference"] in selected
                ]
                for fold in folds
            }
            if any(len(rows) != len(selected) for rows in grouped.values()):
                raise ValueError(f"Incomplete fold accounting for {name}/{scope}")
            summary_row = {
                "bar": name,
                "scope": scope,
                "references": "|".join(selected),
                "archived_folds": len(folds),
            }
            for prefix, field in (
                ("constructed_label_available", "constructed_reference_cells"),
                ("stage1_predicted_reference", "predicted_reference_cells"),
                ("reference_matches_constructed_label", "matching_reference_cells"),
                ("evaluable_pair", "evaluable_reference_cells"),
            ):
                matching_folds = [
                    fold for fold, rows in grouped.items() if combine(bool(row[field]) for row in rows)
                ]
                summary_row[f"{prefix}_count"] = len(matching_folds)
                summary_row[f"{prefix}_folds"] = "|".join(matching_folds)
            summary_row["embryos_plotted"] = ""
            summary_row["embryos_plotted_status"] = "unrecoverable"
            summary.append(summary_row)
    return summary, per_fold


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argument_parser(__doc__)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    registered = [args.repo_root / "runs" / name for name in (
        "m16_constraint_benchmark", "m17_ciona_constraint",
    )]
    if any(output.is_relative_to(path.resolve()) for path in registered):
        parser.error("The output directory must be outside the registered runs")
    summary, per_fold = make_summary(args.repo_root)
    output = fresh_output_directory(parser, output)
    write_csv(output / "Table_A12_Fig4I_counts.csv", summary)
    write_csv(output / "Table_A12_Fig4I_by_fold.csv", per_fold)


if __name__ == "__main__":
    main()
