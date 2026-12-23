"""Account for archived L–R inputs and subsets without rerunning any analysis."""

import csv
import hashlib
import json
from collections import Counter
from itertools import product
from math import comb
from pathlib import Path

from _cli import argument_parser, fresh_output_directory

STAGES = {"T16": "derived", **{f"CY{s}": f"derived_cole_yanai/stage{s}" for s in (15, 28, 51)}}
LABELS = {"T16": "Tintori 16 16", **{f"CY{s}": f"Cole-Yanai {s}" for s in (15, 28, 51)}}
ARCHIVE = Path("runs/tintori_alias_rerun_2026-12-15/baseline")
CURRENT = Path("data/reference")
FIELDS = ("analysis", "dataset", "lr_table", "lr_sha256", "expression_header",
          "rows_read", "rows_after_expression_filter", "ordered_distinct",
          "unordered_distinct", "subset_rule", "final_count_used", "evidence")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path, skip=0):
    with path.open(newline="", encoding="utf-8") as stream:
        for _ in range(skip):
            next(stream)
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pair(row):
    return row["ligand"], row["receptor"]


def unordered(pairs):
    return {tuple(sorted(p)) for p in pairs}


def verify(actual, expected, source):
    if actual != expected:
        raise ValueError(f"{source}: {actual!r} != {expected!r}")


def account(root):
    rows = [dict(analysis="Submission Fig. 4", dataset="T16",
                 lr_table="unknown", final_count_used="unknown",
                 evidence="Submitted workflow and input list unrecoverable")]
    m6_path = Path("runs/pseudo_ambiguity/decisions.csv")
    m6 = read_csv(root / m6_path)
    m11_dir = Path("runs/m11_contact_cci")
    m11_path = m11_dir / "run_manifest.json"
    m11_manifest = read_json(root / m11_path)
    lr_sets_path = m11_dir / "lr_sets.csv"
    lr_sets = read_csv(root / lr_sets_path)
    verify(sha(root / lr_sets_path), m11_manifest["output_sha256"]["lr_sets.csv"], lr_sets_path)
    for category in ("P", "Q"):
        verify([int(r["source_row"]) for r in lr_sets if r["set"] == category],
               m11_manifest["lr_sets_source_rows"][category], lr_sets_path)
    sensitivity_dir = Path("runs/m11_sensitivity")
    sensitivity_path = sensitivity_dir / "run_manifest.json"
    sensitivity = read_json(root / sensitivity_path)
    verify(sha(root / m11_path), sensitivity["m11_manifest_sha256"], sensitivity_path)
    survey_path = Path("runs/reference_probe/survey/run_manifest.json")
    survey = read_json(root / survey_path)
    candidates_path = survey_path.with_name("04_ordered_lr_candidates.csv")
    candidates = read_csv(root / candidates_path)
    m9_path = Path("runs/reference_probe/primary/results/run_manifest.json")
    m9 = read_json(root / m9_path)
    m12_dir = Path("runs/m12_m10_pipeline")
    m12_path = m12_dir / "run_manifest.json"
    m12 = read_json(root / m12_path)
    probe_paths = {name: Path("runs") / folder / "run_manifest.json" for name, folder in (
        ("M7", "lr_contact_information"), ("M8", "lr_contact_information_frames")
    )}
    probes = {name: read_json(root / path) for name, path in probe_paths.items()}

    for code, folder in STAGES.items():
        label = LABELS[code]
        old_lr = ARCHIVE / folder / "lr_pairs.csv"
        old_expr = old_lr.with_name("expression.csv")
        table = read_csv(root / old_lr)
        pairs = list(map(pair, table))
        old_sha = sha(root / old_lr)
        old_expr_sha = sha(root / old_expr)

        def retained(expression, source_rows):
            with (root / expression).open(newline="", encoding="utf-8") as stream:
                genes = set(next(csv.reader(stream))) - {"cell_id"}
            return [p for p in source_rows if set(p) <= genes]

        kept = retained(old_expr, pairs)
        ordered = list(dict.fromkeys(kept))
        unique = unordered(kept)
        base = dict(dataset=code, lr_table=str(old_lr), lr_sha256=old_sha,
                    expression_header=str(old_expr), rows_read=len(pairs),
                    rows_after_expression_filter=len(kept), ordered_distinct=len(ordered),
                    unordered_distinct=len(unique))

        def add(analysis, rule, count, evidence, **input_fields):
            rows.append(dict(base, analysis=analysis, subset_rule=rule,
                             final_count_used=count, evidence=evidence, **input_fields))

        selection = Counter(int(r["n_lr"]) for r in m6 if r["dataset"] ==
                            ("Tintori 16" if code == "T16" else "Cole-Yanai")
                            and r["stage"] == code.removeprefix("CY").removeprefix("T")
                            and r["mode"] == "oracle")
        add("M6", "Fold- and pseudo-group-specific positive training top-k; rows kept as ordered",
            "; ".join(f"{n} ({total} oracle decision records)" for n, total in sorted(selection.items())),
            f"{m6_path}; see archived M6 report for pre-alias provenance")
        for name, manifest in probes.items():
            verify(old_sha, manifest["input_sha256"][label][f"{label}/lr_pairs.csv"], probe_paths[name])
            verify(old_expr_sha, manifest["input_sha256"][label][f"{label}/expression.csv"], probe_paths[name])
            pool_b = unordered(product({p[0] for p in kept}, {p[1] for p in kept}))
            # The high-variance gene pool includes all retained L–R endpoints.
            pool_c_size = comb(manifest["h_genes"][label]["size"], 2) + sum(a == b for a, b in pool_b)
            counts = {"a": len(unique), "b": len(pool_b), "c": pool_c_size}
            verify(counts, manifest["candidate_counts"][label], probe_paths[name])
            add(name, "Tier a unordered curated pairs; b ligand × receptor reassortments; "
                "c high-variance gene pairs plus b; edge-specific rank/cap",
                "; ".join(f"{tier}={n}" for tier, n in counts.items()), str(probe_paths[name]))

        for manifest, path in ((survey, survey_path), (m9, m9_path)):
            verify(old_sha, manifest["input_sha256"][str(CURRENT / folder / "lr_pairs.csv")], path)
            verify(old_expr_sha, manifest["input_sha256"][str(CURRENT / folder / "expression.csv")], path)
        survey_rows = [r for r in candidates if f'{r["dataset"]} {r["stage"]}' == label]
        verify(list(map(pair, survey_rows)), ordered, candidates_path)
        verify(len(ordered), survey["stages"][label]["ordered_candidate_count"], survey_path)
        add("M9", "Tier a ordered pairs, keep first occurrence; send/receive features, "
            "reference-specific selection; tier c is a separate partner-gene pool",
            f"a={len(ordered)} pairs; {2 * len(ordered)} directional features before selection",
            f"{candidates_path}; {m9_path}")

        verify(pairs, list(map(pair, lr_sets)), lr_sets_path)
        verify(old_sha, m11_manifest["input_sha256"]["data"]["lr_pairs.csv"], m11_path)
        verify(old_expr_sha, m11_manifest["input_sha256"]["data"][f"{code}/expression.csv"], m11_path)
        verify(old_sha, sensitivity["input_sha256"]["lr_pairs.csv"], sensitivity_path)
        verify(old_expr_sha, sensitivity["input_sha256"]["expression"][code], sensitivity_path)
        subset = {}
        for category in ("P", "Q"):
            selected = [r for r in lr_sets if r["set"] == category]
            available = retained(old_expr, list(map(pair, selected)))
            verify(available, [pair(r) for r in selected if r[f"retained_{code}"] == "True"], lr_sets_path)
            subset[category] = f"{category}={len(available)}/{len(selected)} rows; " \
                f"{len(set(available))} ordered/{len(unordered(available))} unordered retained"
        shared_lr = str(ARCHIVE / STAGES["T16"] / "lr_pairs.csv")
        add("M11 primary/secondary", "P for D0–D3, S1 and S3; Q for S2a; P and Q for S2b",
            "; ".join(subset.values()), f"{lr_sets_path}; {m11_path}", lr_table=shared_lr)
        add("M11 sensitivity", "Same P/Q retained rows; combined Xie row uses both",
            "; ".join(subset.values()), f"{lr_sets_path}; {sensitivity_path}", lr_table=shared_lr)

        if code == "T16":
            def pipeline_count(run_dir):
                manifest_path = run_dir / "t16/manifest.json"
                manifest = read_json(root / manifest_path)
                selected_counts = {}
                for fold, recorded in manifest["folds"].items():
                    topk = run_dir / f"t16/topk/{fold}.csv"
                    selected_counts[fold] = len(read_csv(root / topk))
                    verify(selected_counts[fold], recorded["n_selected_lr"], topk)
                return ", ".join(f"{fold}={n}" for fold, n in selected_counts.items()), manifest_path, manifest

            verify(old_sha, m12["input_sha256"][f"{code}/lr_pairs.csv"]["sha256"], m12_path)
            verify(old_expr_sha, m12["input_sha256"][f"{code}/expression.csv"]["sha256"], m12_path)
            counts, path, recorded = pipeline_count(m12_dir)
            verify(Counter(pairs) - Counter(kept), Counter(map(pair, recorded["dropped_lr_pairs"])), path)
            add("M12 stage 2", "Fold training: positive contact-minus-noncontact effect; cap at top_k",
                counts, str(path))

            new_lr = CURRENT / folder / "lr_pairs.csv"
            new_expr = new_lr.with_name("expression.csv")
            new_pairs = list(map(pair, read_csv(root / new_lr)))
            new_kept = retained(new_expr, new_pairs)
            counts, path, recorded = pipeline_count(Path("runs/supplementary_tables_2026-12-21"))
            verify(Counter(new_pairs) - Counter(new_kept), Counter(map(pair, recorded["dropped_lr_pairs"])), path)
            conversion = read_json(root / new_lr.with_name("conversion_report.json"))
            verify(sha(root / new_lr), conversion["derived_files_sha256"]["lr_pairs"], new_lr)
            verify(sha(root / new_expr), conversion["derived_files_sha256"]["expression"], new_expr)
            base = dict(base, lr_table=str(new_lr), lr_sha256=sha(root / new_lr),
                        expression_header=str(new_expr), rows_read=len(new_pairs),
                        rows_after_expression_filter=len(new_kept), ordered_distinct=len(set(new_kept)),
                        unordered_distinct=len(unordered(new_kept)))
            add("T16 S2 rebuild", "Same fold training rule on alias-corrected inputs", counts, str(path))

    return rows


def verify_curation(root, curated_path):
    source = read_csv(root / CURRENT / "ligand_receptor_updated_C-elegans.csv", skip=1)
    curated = read_csv(curated_path)
    verify([r["annotation"] for r in source], [r["annotation_original"] for r in curated], curated_path)
    included = [r for r in curated if r["in_analysis_set"] == "True"]
    pairs = [(r["ligand_public_name"], r["receptor_public_name"]) for r in included]
    verify(pairs, list(map(pair, read_csv(root / CURRENT / STAGES["T16"] / "lr_pairs.csv"))), curated_path)
    duplicate_source_rows = {f"{a} / {b}": [int(r["source_row"]) for r, p in zip(included, pairs) if p == (a, b)]
                             for (a, b), n in Counter(pairs).items() if n > 1}
    return dict(source_rows=len(source), removed_rows=len(source) - len(included),
                analysis_rows=len(pairs), ordered_distinct=len(set(pairs)),
                unordered_distinct=len(unordered(pairs)), duplicate_source_rows=duplicate_source_rows)


def summarize_analyses(rows):
    """Keep one row per analysis, with dataset-keyed values when they differ."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["analysis"], []).append(row)
    for analysis, entries in grouped.items():
        result = {"analysis": analysis, "dataset": ", ".join(row["dataset"] for row in entries)}
        for field in FIELDS[2:]:
            values = {row["dataset"]: row.get(field, "") for row in entries}
            unique = set(values.values())
            result[field] = unique.pop() if len(unique) == 1 else " | ".join(
                f"{dataset}: {value}" for dataset, value in values.items()
            )
        yield result


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--curated-table", type=Path, help="Optional A3 export for the source-row check.")
    args = parser.parse_args()
    rows = account(args.repo_root)
    if args.curated_table:
        print(json.dumps(verify_curation(args.repo_root, args.curated_table), sort_keys=True))
    args.output_dir = fresh_output_directory(parser, args.output_dir)
    for name, data in (
        ("Table_A13_lr_accounting.csv", rows),
        ("Table_A13_lr_by_analysis.csv", summarize_analyses(rows)),
    ):
        with (args.output_dir / name).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    print(f"{len(rows)} accounting rows")


if __name__ == "__main__":
    main()
