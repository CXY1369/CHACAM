"""Summarize archived paired CCI evidence and identify unavailable measurements."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from _cli import argument_parser, fresh_output_directory

BASELINE = Path("runs/tintori_alias_rerun_2026-12-15/baseline")
REBUILD = Path("runs/supplementary_tables_2026-12-21/t16")
TINTORI = Path("data/reference/derived")
M6 = Path("runs/pseudo_ambiguity/decisions.csv")
M11 = Path("runs/m11_contact_cci/decisions.csv")
FIELDS = (
    "analysis", "dataset", "stage", "fold", "group", "mode", "reference_identity",
    "reference_cell", "candidate_cell", "other_candidate_cell", "score", "other_score",
    "score_minus_other", "n_lr_contribution_rows", "n_lr_ordered_distinct",
    "n_lr_selected", "contact_label_a", "contact_a", "contact_label_b", "contact_b",
    "contact_table", "candidate_assignment", "decision_status", "unresolved_reason",
    "missingness_reason", "source_file", "source_row",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def contact_map(path):
    return {tuple(sorted((r["identity_a"], r["identity_b"]))): r["contact"] for r in read_csv(path)}


def contact_columns(contacts, reference, labels, path, swap=False):
    a, b = labels
    ca, cb = (contacts.get(tuple(sorted((reference, label))), "") for label in labels)
    if swap and ca and cb:
        ca, cb = cb, ca
    return dict(contact_label_a=a, contact_a=ca, contact_label_b=b, contact_b=cb,
                contact_table=f"{path} (candidate contacts swapped)" if swap else str(path))


def pipeline_rows(root):
    evidence_path = REBUILD / "cci_evidence.csv"
    prediction_path = REBUILD / "predictions.csv"
    evidence = read_csv(root / evidence_path)
    predictions = read_csv(root / prediction_path)
    manifest = read_json(root / REBUILD / "manifest.json")
    contacts_path = TINTORI / "contacts.csv"
    contacts = contact_map(root / contacts_path)
    by_fold_label = defaultdict(list)
    for row in predictions:
        by_fold_label[row["fold"], row["stage1_label"]].append(row)
    evidence_by_pair = defaultdict(list)
    for row in evidence:
        key = (row["fold"], row["group"], row["reference_identity"], row["reference_cell"], row["bucket_cell"])
        evidence_by_pair[key].append(row)
    rows = []
    for fold, metadata in manifest["folds"].items():
        for config in manifest["config"]["ambiguity_groups"]:
            group = config["name"]
            candidates = by_fold_label[fold, group]
            for ref in config["references"]:
                has_ref = by_fold_label[fold, ref]
                contact_detail = contact_columns(contacts, ref, config["candidates"], contacts_path)
                for ref_row in has_ref or [{}]:
                    reference_cell = ref_row.get("cell_id", "")
                    scores = {}
                    for candidate in candidates:
                        key = (fold, group, ref, reference_cell, candidate["cell_id"])
                        contributions = evidence_by_pair.pop(key, [])
                        if contributions:
                            scores[candidate["cell_id"]] = (
                                math.fsum(float(r["contribution"]) for r in contributions),
                                len(contributions),
                                len({(r["ligand"], r["receptor"]) for r in contributions}),
                            )
                    for candidate in candidates or [{}]:
                        cell = candidate.get("cell_id", "")
                        other = next(r["cell_id"] for r in candidates if r["cell_id"] != cell) if len(candidates) == 2 else ""
                        score, n_rows, n_distinct = scores.get(cell, ("", "", ""))
                        other_score = scores.get(other, ("", "", ""))[0]
                        scored = score != ""
                        missing = ""
                        if not scored:
                            reasons = []
                            if len(candidates) != 2:
                                reasons.append("bucket_size_not_two")
                            if not reference_cell:
                                reasons.append("reference_not_predicted")
                            missing = ";".join(reasons) or "no_archived_contributions"
                        rows.append(dict(
                            analysis="T16 S2 rebuild", dataset="Tintori 16", stage=16, fold=fold,
                            group=group, mode="stage1_predicted_reference", reference_identity=ref,
                            reference_cell=reference_cell, candidate_cell=cell, other_candidate_cell=other,
                            score=score, other_score=other_score,
                            score_minus_other=score - other_score if scored and other_score != "" else "",
                            n_lr_contribution_rows=n_rows, n_lr_ordered_distinct=n_distinct,
                            n_lr_selected=metadata["n_selected_lr"], **contact_detail,
                            candidate_assignment=candidate.get("final_label", ""),
                            decision_status=candidate.get("status", "no_bucket"),
                            unresolved_reason=candidate.get("unresolved_reason", ""),
                            missingness_reason=missing,
                            source_file=str(evidence_path if scored else prediction_path),
                        ))
    accounted = sum(r["n_lr_contribution_rows"] or 0 for r in rows)
    if evidence_by_pair or accounted != len(evidence):
        raise ValueError(f"Evidence did not reconcile: {accounted} of {len(evidence)} rows")
    return rows, len(evidence)


def m6_rows(root):
    decisions = read_csv(root / M6)
    stages = {"16": "derived", **{str(n): f"derived_cole_yanai/stage{n}" for n in (15, 28, 51)}}
    contacts = {}
    cells = {}
    for stage, folder in stages.items():
        directory = BASELINE / folder
        contacts[stage] = contact_map(root / directory / "contacts.csv")
        index = defaultdict(list)
        for cell in read_csv(root / directory / "cells.csv"):
            index[cell["sample_id"], cell["label"]].append(cell["cell_id"])
        cells[stage] = index
    rows = []
    for source_row, d in enumerate(decisions, 2):
        stage, fold = d["stage"], d["fold"]
        path = BASELINE / stages[stage] / "contacts.csv"
        for ref in d["references"].split(";"):
            reference_ids = cells[stage].get((fold, ref), [""])
            if ref and reference_ids == [""]:
                raise ValueError(f"Cannot resolve M6 reference {ref} in {fold}")
            for reference_cell in reference_ids:
                contact_detail = contact_columns(contacts[stage], ref, d["pair"].split("+"), path,
                                                 swap=d["mode"] == "swap_control")
                for cell, other, final in ((d["cell_x"], d["cell_y"], d["final_x"]),
                                           (d["cell_y"], d["cell_x"], d["final_y"])):
                    missing = d["unresolved_reason"] if not cell or not ref else "m6_scores_not_archived"
                    rows.append(dict(
                        analysis="M6", dataset=d["dataset"], stage=stage, fold=fold, group=d["group"],
                        mode=d["mode"], reference_identity=ref, reference_cell=reference_cell,
                        candidate_cell=cell, other_candidate_cell=other, n_lr_selected=d["n_lr"],
                        **contact_detail, candidate_assignment=final, decision_status=d["status"],
                        unresolved_reason=d["unresolved_reason"], missingness_reason=missing,
                        source_file=str(M6), source_row=source_row,
                    ))
                    if not cell:
                        break
    status = Counter()
    for d in decisions:
        if d["dataset"] == "Cole-Yanai" and d["mode"] == "oracle":
            status["decisions"] += 1
            if d["status"] != "no_bucket":
                status["evaluable"] += 1
                status["with_reference"] += bool(d["references"])
            status["resolved"] += d["status"] == "resolved"
    return rows, list(enumerate(decisions, 2)), dict(status)


def m11_rows(root):
    decisions = read_csv(root / M11)
    rows = []
    for source_row, d in enumerate(decisions, 2):
        for method in ("D0", "D1", "D2", "D3", "S1", "S2a", "S2b", "S3"):
            rows.append(dict(
                dataset=d["dataset"], fold=d["sample_id"], unit=d["unit"], candidate_x=d["c1"],
                candidate_y=d["c2"], identity_x=d["X"], identity_y=d["Y"], method=method,
                aggregate_delta=d.get(f"{method}_delta", ""), aggregate_margin=d.get(f"{method}_M", ""),
                decision_call=d["D0"] if method == "D0" else d[f"{method}_call"],
                unresolved_reason=d["D0_reason"] if method == "D0" else "",
                n_reference=d["n_reference"], n_nonzero_area_reference=d["n_nonzero_reference"],
                n_exclusive_reference=d["n_exclusive_reference"], n_stage1_reference=d["n_s1_reference"],
                missingness_reason="per_reference_candidate_scores_and_pair_counts_not_archived",
                source_file=str(M11), source_row=source_row,
            ))
    return rows, len(decisions)


def main():
    parser = argument_parser(__doc__)
    args = parser.parse_args()
    pipeline, n_evidence = pipeline_rows(args.repo_root)
    m6, decisions, status = m6_rows(args.repo_root)
    m11, n_m11 = m11_rows(args.repo_root)
    args.output_dir = fresh_output_directory(parser, args.output_dir)
    write_csv(args.output_dir / "Table_A11_paired_scores.csv", FIELDS, pipeline + m6)
    decision_rows = [dict(source_row=i, **row) for i, row in decisions]
    write_csv(args.output_dir / "Table_A11_m6_decisions.csv", list(decision_rows[0]), decision_rows)
    write_csv(args.output_dir / "Table_A11_m11_decision_only.csv", list(m11[0]), m11)
    print(json.dumps(dict(m6_archived_decisions=len(decisions), m6_cole_yanai_oracle=status,
                          m6_long_rows=len(m6), pipeline_long_rows=len(pipeline),
                          pipeline_scored_rows=sum(r["score"] != "" for r in pipeline),
                          pipeline_evidence_rows=n_evidence, m11_archived_decisions=n_m11,
                          m11_decision_method_rows=len(m11)), sort_keys=True))


if __name__ == "__main__":
    main()
