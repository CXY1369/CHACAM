"""A3: curated Supplementary Data S1 (ligand-receptor database).

One row per source row of data/reference/ligand_receptor_updated_C-elegans.csv (287 rows).
Adds WormBase gene IDs (same alias map as the conversion), the analysis status (281 kept,
6 removed as annotated non-L-R), an evidence tier, a proposed interaction category in the
reviewer's four classes (rule-based, provisional), and flags for the reviewer-named pairs.
The base-list flag compares each row with the curated pairs of Armingol et al. 2022
(S1 Table, doi:10.1371/journal.pcbi.1010715.s002, saved as
data/reference/armingol2022/Celegans-Curated-LR-pairs.xlsx): by WormBase IDs, then by gene
symbols, then reversed.
"""

import re

import sys
from pathlib import Path

import pandas as pd

from _cli import argument_parser, fresh_output_directory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import convert_tintori as ct  # noqa: E402


NAMED = {
    ("sel-12", "glp-1"),
    ("sel-12", "lin-12"),
    ("adm-4", "glp-1"),
    ("sup-17", "lin-12"),
    ("ins-18", "lag-2"),
    ("pssy-1", "psr-1"),
}


def tier(e):
    e = "" if pd.isna(e) else str(e)
    if re.search(r"PMID|PMC|DOI|doi|et al|\b(19|20)\d{2}\b", e):
        return "primary literature"
    if re.search(r"orthology|STRING", e, re.I):
        return "orthology or STRING only"
    return "pathway resource only (KEGG / WormBook / UniProt)"


def category(row):
    a = str(row.annotation)
    p = str(row.pathway_name)
    if (row.ligand, row.receptor) == ("ins-18", "lag-2"):
        return (
            "indirect molecular association",
            "manual: LAG-2 is a DSL ligand, not a receptor; support is one preprint",
        )
    if row.ligand == "cmd-1":
        return (
            "intracellular regulation",
            "manual: CMD-1 is calmodulin, a cytoplasmic Ca2+ sensor",
        )
    if re.search(r"intracellular|transcriptional|receptor level regulation", a, re.I):
        return "intracellular regulation", "annotation"
    if re.search(
        r"protease|enzyme|complex subunit|inhibitor|eat-me|lipid|co-receptor|modulator|"
        r"extracellular regulator|cuticle|non-binding|non-LR|non-ligand",
        a,
        re.I,
    ):
        return "indirect molecular association", "annotation"
    if re.search(r"adhesion", p, re.I) or a.startswith("ECM"):
        return "adhesion (cell-cell or cell-ECM)", "pathway/annotation"
    kind = "contact-dependent" if a.startswith("Cell-Cell Contact") else "secreted"
    return f"direct extracellular signalling ({kind})", "annotation"


def base_list_status(base):
    """Return a function giving a row's membership in the Armingol et al. 2022 base list."""
    ids = set(zip(base.Ligand_WB.str.strip(), base.Receptor_WB.str.strip()))
    symbols = set(
        zip(base.Ligand_symbol.str.strip().str.lower(), base.Receptor_symbol.str.strip().str.lower())
    )

    def status(ligand_id, receptor_id, ligand, receptor):
        if (ligand_id, receptor_id) in ids:
            return "yes"
        if (str(ligand).lower(), str(receptor).lower()) in symbols:
            return "yes (gene symbol; WormBase ID differs)"
        if (receptor_id, ligand_id) in ids:
            return "yes (reversed orientation)"
        return "no (added in this study)"

    return status


def main() -> None:
    parser = argument_parser(__doc__)
    args = parser.parse_args()
    output_dir = fresh_output_directory(parser, args.output_dir)
    ref = args.repo_root / "data" / "reference"
    lr = pd.read_csv(ref / "ligand_receptor_updated_C-elegans.csv", skiprows=1)
    aliases, public = ct.build_gene_alias_map(
        pd.read_excel(ref / "Gene queries of C elegans.xlsx")
    )
    in_base = base_list_status(
        pd.read_excel(ref / "armingol2022" / "Celegans-Curated-LR-pairs.xlsx")
    )

    rows = []
    for i, r in enumerate(lr.itertuples(index=False)):
        ann = "" if pd.isna(r.annotation) else str(r.annotation)
        removed = bool(re.search(r"non-lr|non-ligand-receptor", ann, re.I))
        lig, rec = (
            ct.map_gene_name(r.ligand, aliases, public),
            ct.map_gene_name(r.receptor, aliases, public),
        )
        cat, basis = category(r)
        rows.append(
            {
                "source_row": i + 1,
                "ligand": r.ligand,
                "receptor": r.receptor,
                "ligand_WBGene": lig[0] if lig else "",
                "receptor_WBGene": rec[0] if rec else "",
                "ligand_public_name": lig[1] if lig else "",
                "receptor_public_name": rec[1] if rec else "",
                "pathway_name": r.pathway_name,
                "annotation_original": ann,
                "evidence_original": r.evidence,
                "evidence_tier": tier(r.evidence),
                "cites_orthology_or_STRING": bool(
                    re.search(r"orthology|STRING", str(r.evidence), re.I)
                ),
                "proposed_category": cat,
                "category_basis": basis,
                "category_status": "provisional",
                "in_analysis_set": not removed,
                "removal_reason": "annotated as non-ligand-receptor in the source table"
                if removed
                else "",
                "reviewer_named": (r.ligand, r.receptor) in NAMED
                or r.ligand == "cmd-1",
                "in_Armingol2022_base": in_base(
                    lig[0] if lig else "", rec[0] if rec else "", r.ligand, r.receptor
                ),
            }
        )
    s1 = pd.DataFrame(rows)
    dup = s1[s1.in_analysis_set].duplicated(
        ["ligand_WBGene", "receptor_WBGene"], keep="first"
    )
    s1["duplicate_of_earlier_row"] = False
    s1.loc[dup[dup].index, "duplicate_of_earlier_row"] = True
    s1.to_csv(output_dir / "Data_S1_LR_database_curated.csv", index=False)

    k = s1[s1.in_analysis_set]
    print(
        "rows",
        len(s1),
        "analysis set",
        len(k),
        "distinct",
        len(k) - int(k.duplicate_of_earlier_row.sum()),
    )
    print(
        "unmapped ids:",
        int((s1.ligand_WBGene.eq("") | s1.receptor_WBGene.eq("")).sum()),
    )
    print(
        k.evidence_tier.value_counts().to_dict(),
        "cites orthology/STRING:",
        int(k.cites_orthology_or_STRING.sum()),
        "(all 287:",
        int(s1.cites_orthology_or_STRING.sum()),
        ")",
    )
    print(
        s1[s1.duplicate_of_earlier_row][
            ["source_row", "ligand", "receptor", "ligand_public_name"]
        ].to_string(index=False)
    )
    print(k.proposed_category.value_counts().to_dict())
    print("Armingol 2022 base list:", s1.in_Armingol2022_base.value_counts().to_dict())
    print(
        s1[s1.reviewer_named][
            ["ligand", "receptor", "proposed_category", "in_analysis_set"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
