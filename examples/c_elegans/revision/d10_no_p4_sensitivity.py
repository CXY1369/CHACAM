"""D10 (post hoc): Tintori 16-cell stage 2 with P4 removed from the ABprx references (Ep only)."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
from chacam.pipeline import run
from chacam.schema import load_config

from _cli import argument_parser, fresh_output_directory


KEYS = ["fold", "cell_id"]
OUTCOME = ["final_label", "status", "unresolved_reason"]


def compare_predictions(old: pd.DataFrame, new: pd.DataFrame):
    """Return (ABpr rows, changed ABpr rows, changed rows outside ABpr).

    The baseline and the rerun must hold the same (fold, cell_id) keys, once
    each, with identical stage-1 labels.
    """
    m = old.merge(
        new,
        on=KEYS,
        how="outer",
        suffixes=("_base", "_noP4"),
        validate="one_to_one",
        indicator=True,
    )
    if not m["_merge"].eq("both").all():
        raise ValueError("key sets differ between baseline and rerun")
    if not m["stage1_label_base"].eq(m["stage1_label_noP4"]).all():
        raise ValueError("stage-1 labels differ between baseline and rerun")
    differs = pd.Series(False, index=m.index)
    for col in OUTCOME:
        differs |= m[f"{col}_base"] != m[f"{col}_noP4"]
    in_abpr = (
        m["stage1_label_base"].eq("ABprx")
        | m["final_label_base"].str.startswith("ABpr")
        | m["final_label_noP4"].str.startswith("ABpr")
    )
    return m[in_abpr], m[in_abpr & differs], m[~in_abpr & differs]


def main() -> None:
    parser = argument_parser(__doc__)
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        help="Override the baseline pipeline output directory",
    )
    args = parser.parse_args()
    repo = args.repo_root
    base = (
        args.baseline_dir or repo / "runs" / "supplementary_tables_2026-12-21" / "t16"
    )
    out = fresh_output_directory(parser, args.output_dir)

    cfg = load_config(repo / "examples" / "c_elegans" / "config_m10_t16.yaml")
    groups = tuple(
        replace(g, references=tuple(r for r in g.references if r != "P4"))
        if g.name == "ABprx"
        else g
        for g in cfg.ambiguity_groups
    )
    if [g.references for g in groups if g.name == "ABprx"] != [("Ep",)]:
        raise ValueError("expected exactly one ABprx group with references ('Ep',)")
    run(replace(cfg, ambiguity_groups=groups, output_dir=out))

    old = pd.read_csv(base / "predictions.csv", dtype=str, keep_default_na=False)
    new = pd.read_csv(out / "predictions.csv", dtype=str, keep_default_na=False)
    abpr, changed, outside = compare_predictions(old, new)
    cols = [
        "fold",
        "cell_id",
        "stage1_label_base",
        "final_label_base",
        "status_base",
        "final_label_noP4",
        "status_noP4",
        "unresolved_reason_noP4",
    ]
    print(abpr[cols].to_string(index=False))
    print("ABpr cells:", len(abpr), "changed:", len(changed))
    print("changes outside ABprx:", len(outside))

if __name__ == "__main__":
    main()
