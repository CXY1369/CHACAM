"""A6: Tintori RPKM of the four Fig. 5B genes in every 16-cell identity, by embryo.

Reads the raw Tintori Table S2 (RPKM) and maps rows to WormBase IDs with the
repository's gene-alias map. Cells and identity labels come from
data/reference/derived/cells.csv. Each value is checked against
data/reference/derived/expression.csv, which stores log1p(RPKM).

Outputs (in a new --output-dir):
  Table_A6_fig5b_expression_per_cell.csv
  Table_A6_fig5b_expression_summary.csv
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from _cli import argument_parser, fresh_output_directory

GENES = {  # WormBase ID -> public name of the genes in the submitted Fig. 5B
    "WBGene00018757": "gid-8",
    "WBGene00020098": "R144.10",
    "WBGene00015945": "lelo-4",
    "WBGene00006563": "teg-1",
}


def main() -> None:
    parser = argument_parser(__doc__.splitlines()[0])
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo_root / "examples" / "c_elegans"))
    from convert_tintori import build_gene_alias_map, map_gene_name

    ref = args.repo_root / "data" / "reference"
    out = fresh_output_directory(parser, args.output_dir)
    s2 = pd.read_excel(
        ref / "Table S2_RPKMs_Normalized Expression Levels for All Genes in All Samples Related to Figure 1.xls",
        sheet_name=0,
        header=0,
    )
    queries = pd.read_excel(ref / "Gene queries of C elegans.xlsx", sheet_name=0, header=0)
    aliases, public_names = build_gene_alias_map(queries)
    cells = pd.read_csv(ref / "derived" / "cells.csv")
    expr = pd.read_csv(
        ref / "derived" / "expression.csv",
        usecols=["cell_id", *GENES.values()],
        index_col="cell_id",
    )

    rows = []
    for _, rec in s2.iterrows():
        mapped = map_gene_name(rec["transcript"], aliases, public_names)
        if mapped is None or mapped[0] not in GENES:
            continue
        wbid, public = mapped
        rows.append((wbid, public, str(rec["transcript"]), rec))
    found = {r[0] for r in rows}
    if found != set(GENES) or len(rows) != len(GENES):
        raise SystemExit(f"expected one S2 row per gene, got {[(r[0], r[2]) for r in rows]}")

    records = []
    for wbid, public, s2_name, rec in rows:
        for cell in cells.itertuples(index=False):
            rpkm = float(rec[cell.cell_id])
            derived = float(expr.at[cell.cell_id, public])
            if not np.isclose(np.log1p(rpkm), derived, rtol=0, atol=1e-9):
                raise SystemExit(f"{public} {cell.cell_id}: log1p({rpkm}) != {derived}")
            records.append(
                {
                    "gene": public,
                    "wormbase_id": wbid,
                    "s2_row_name": s2_name,
                    "embryo": cell.sample_id,
                    "cell_id": cell.cell_id,
                    "identity": cell.label,
                    "rpkm": rpkm,
                    "log1p_rpkm": derived,
                }
            )
    per_cell = pd.DataFrame(records)
    order = list(GENES.values())
    per_cell["gene"] = pd.Categorical(per_cell["gene"], order, ordered=True)
    per_cell = per_cell.sort_values(["gene", "identity", "embryo", "cell_id"])
    per_cell.to_csv(out / "Table_A6_fig5b_expression_per_cell.csv", index=False)

    summary = (
        per_cell.groupby(["gene", "identity"], observed=True)
        .agg(
            n_cells=("rpkm", "size"),
            n_embryos=("embryo", "nunique"),
            n_detected=("rpkm", lambda v: int((v > 0).sum())),
            median_rpkm=("rpkm", "median"),
            mean_rpkm=("rpkm", "mean"),
            min_rpkm=("rpkm", "min"),
            max_rpkm=("rpkm", "max"),
        )
        .reset_index()
    )
    summary.to_csv(out / "Table_A6_fig5b_expression_summary.csv", index=False)
    print(per_cell.shape, summary.shape)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
