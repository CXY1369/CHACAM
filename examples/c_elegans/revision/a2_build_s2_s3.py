"""A2: rebuild Supplementary Tables S2 (Tintori 16-cell) and S3 (Cole-Yanai 15/28/51-cell).

Steps:
1. Run the revised pipeline configurations (examples/c_elegans/config_m10_*.yaml) on the
   current derived inputs into a fresh output root (never the M12 run directory).
2. Gate: every stage-1 label equals the M10 assignment in runs/stage1_benchmark/predictions.csv
   (the post-alias re-run used for Results 3.2), with identical keys.
3. Write one row per source record, including the 5 Tintori cells excluded by the MS/C rule.
"""

from __future__ import annotations

import json
from dataclasses import replace

import sys
from pathlib import Path

import pandas as pd

from _cli import argument_parser, fresh_output_directory
from chacam.pipeline import run
from chacam.schema import load_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import convert_tintori  # noqa: E402


DATASETS = {
    "T16": "config_m10_t16.yaml",
    "CY15": "config_m10_cy15.yaml",
    "CY28": "config_m10_cy28.yaml",
    "CY51": "config_m10_cy51.yaml",
}


def main() -> None:
    parser = argument_parser(__doc__)
    args = parser.parse_args()
    repo = args.repo_root
    out_dir = fresh_output_directory(parser, args.output_dir)
    run_root = out_dir / "pipeline"

    pipeline = {}
    for name, cfg in DATASETS.items():
        config = load_config(repo / "examples" / "c_elegans" / cfg)
        config = replace(config, output_dir=run_root / name.lower())
        run(config)
        pred = pd.read_csv(
            run_root / name.lower() / "predictions.csv",
            dtype=str,
            keep_default_na=False,
        )
        trace = pd.read_csv(
            run_root / name.lower() / "assignment_trace.csv",
            dtype=str,
            keep_default_na=False,
        )
        trace = trace.loc[trace["status"].eq("selected"), ["fold", "cell_id", "L"]]
        pred = pred.merge(
            trace, on=["fold", "cell_id"], how="left", validate="one_to_one"
        )
        pred.insert(0, "dataset", name)
        pipeline[name] = pred

    # Gate against the post-alias M10 benchmark.
    bench = pd.read_csv(
        repo / "runs" / "stage1_benchmark" / "predictions.csv",
        dtype=str,
        keep_default_na=False,
    )
    bench = bench.loc[bench["method"].eq("M10")]
    allp = pd.concat(pipeline.values(), ignore_index=True)
    m = allp.merge(
        bench[
            ["dataset", "fold", "cell_id", "label", "label_kind", "assigned", "correct"]
        ],
        on=["dataset", "fold", "cell_id"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not m["_merge"].eq("both").all():
        raise SystemExit("gate failed: key sets differ from the M10 benchmark")
    if not m["stage1_label"].eq(m["assigned"]).all():
        raise SystemExit("gate failed: stage-1 labels differ from the M10 benchmark")
    fine = m.loc[m["label_kind"].eq("fine")]
    errors = (
        (~fine["stage1_label"].eq(fine["label"]))
        .groupby(fine["dataset"])
        .sum()
        .to_dict()
    )
    print("gate passed:", len(m), "cells; fine errors", errors)

    VALIDATION = (
        "Published annotation is expression-derived; agreement is with that annotation, "
        "not with an independent identity."
    )

    VALIDATION_CONSTRUCTED = (
        "The authors assigned the anterior and posterior identities within each MS or C pair "
        "from F19F10.1 expression. Agreement is with this constructed label, which is not an "
        "independent lineage measurement."
    )

    # ---- S2: Tintori 16-cell -------------------------------------------------
    s1 = pd.read_excel(
        repo
        / "data"
        / "reference"
        / "Table S1 Summary of All 219 Samples Sequenced Related to Experimental Procedures.xls",
        sheet_name=0,
        header=0,
    )
    selected = convert_tintori.select_samples(
        s1
    )  # 90 usable 16-cell samples, Table S1 order
    report = json.loads(
        (repo / "data" / "reference" / "derived" / "conversion_report.json").read_text()
    )
    msc = {d["cell_id"]: d for d in report["ms_c_decisions"]}
    cells = pd.read_csv(
        repo / "data" / "reference" / "derived" / "cells.csv", dtype=str
    )
    constructed = dict(zip(cells["cell_id"], cells["label"]))
    t16 = m.loc[m["dataset"].eq("T16")].set_index("cell_id")

    rows = []
    for r in selected.itertuples(index=False):
        d = msc.get(r.cell_id)
        row = {
            "embryo_id": r.sample_id,
            "cell_id": r.cell_id,
            "stage_cells": r.stage,
            "published_label": r.raw_label,
            "F19F10.1_RPKM": d["f19f10_1"] if d else "",
            "constructed_label": constructed.get(r.cell_id, ""),
            "included": r.cell_id in constructed,
        }
        if not row["included"]:
            group = [
                x
                for x in msc.values()
                if x["sample_id"] == r.sample_id and x["family"] == d["family"]
            ]
            row["exclusion_reason"] = (
                "only one cell of this family in the embryo"
                if len(group) != 2
                else "F19F10.1 threshold not met (hi >= 25 and hi >= 10*(lo+1))"
            )
            rows.append(row)
            continue
        p = t16.loc[r.cell_id]
        row.update(
            {
                "exclusion_reason": "",
                "label_level": "fine" if p["label_kind"] == "fine" else "group",
                "stage1_label": p["stage1_label"],
                "stage1_score_L": p["L"],
                "stage1_agrees_with_label": p["correct"],
                "stage2_label_putative": p["final_label"]
                if p["final_label"] != p["stage1_label"]
                else "",
                "stage2_status": p["status"],
                "stage2_unresolved_reason": p["unresolved_reason"],
                "validation_status": (
                    "Group label only; any stage-2 split of this group has no truth label (putative)"
                    if p["label_kind"] != "fine"
                    else VALIDATION_CONSTRUCTED
                    if d
                    else VALIDATION
                ),
            }
        )
        rows.append(row)
    s2 = pd.DataFrame(rows)

    # ---- S3: Cole-Yanai ------------------------------------------------------
    frames = []
    for name, stage in (("CY15", "15"), ("CY28", "28"), ("CY51", "51")):
        c = pd.read_csv(
            repo
            / "data"
            / "reference"
            / "derived_cole_yanai"
            / f"stage{stage}"
            / "cells.csv",
            dtype=str,
        )
        p = m.loc[m["dataset"].eq(name)]
        f = c.merge(
            p[["cell_id", "stage1_label", "L", "correct", "status"]],
            on="cell_id",
            how="left",
            validate="one_to_one",
        )
        if f["stage1_label"].isna().any():
            raise SystemExit(f"{name}: cells without predictions")
        frames.append(
            pd.DataFrame(
                {
                    "embryo_id": f["sample_id"],
                    "cell_id": f["cell_id"],
                    "sample_name": f["sample_name"],
                    "stage_cells": f["stage"],
                    "published_label": f["label"],
                    "label_level": f["label_kind"].map(
                        {"fine": "fine", "equivalence": "group"}
                    ),
                    "published_states": f["s4_state"],
                    "stage1_label": f["stage1_label"],
                    "stage1_score_L": f["L"],
                    "stage1_agrees_with_label": f["correct"],
                    "stage1_status": f["status"],
                    "unassigned_reason": f["status"].map(
                        lambda s: (
                            "more cells than slots for this identity group in the embryo"
                            if s == "unassigned"
                            else ""
                        )
                    ),
                    "stage2": "not run (no ambiguity groups configured for Cole-Yanai)",
                    "validation_status": VALIDATION,
                }
            )
        )
    s3 = pd.concat(frames, ignore_index=True)

    s2.to_csv(out_dir / "Table_S2_Tintori16.csv", index=False)
    s3.to_csv(out_dir / "Table_S3_ColeYanai.csv", index=False)
    print("S2 rows", len(s2), "included", int(s2["included"].sum()))
    print("S3 rows", len(s3), s3.groupby("stage_cells").size().to_dict())


if __name__ == "__main__":
    main()
