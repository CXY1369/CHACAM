"""Build Tables 2 and 3 of the main text as Markdown.

Reads the CSV output of make_benchmark_tables.py (--benchmark-tables) and
runs/m16_constraint_benchmark/, and the ordering counts written by a16_tie_order.py
(--tie-order). Writes one Markdown file per table to --output-dir.
"""

import csv
import json
from pathlib import Path

from _cli import argument_parser, fresh_output_directory

DATASETS = [("T16", "Tintori 16-cell"), ("CY15", "Cole–Yanai 15-cell"), ("CY28", "Cole–Yanai 28-cell"), ("CY51", "Cole–Yanai 51-cell")]
SCORERS = [
    ("Logistic regression", "LR"), ("CHACAM cosine (S)", "CH-S"), ("CHACAM bidirectional softmax (L)", "CH-L"),
    ("Centroid Pearson", "PC"), ("1-nearest neighbor", "NN"), ("SingleR", "SR"), ("Seurat v5", "SU"),
    ("scANVI (diagnostic; range over 5 seeds)", "scANVI (5 seeds)"),
]
IMPORTED = [
    ("CHACAM stage 1, as submitted (imported)", "Submitted configuration"),
    ("CHACAM stage 1, baseline B0 (imported)", "Variable-gene baseline B0"),
]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def lookup(r15, ds, method, decoder):
    hits = [r for r in r15 if r["dataset"] == ds and r["method"] == method and r["decoder"] == decoder]
    assert len(hits) <= 1
    return hits[0] if hits else None


def agree(r15):
    out = ["**Table 2.** Agreement with the reference annotation by dataset, scorer and decoder: correctly labeled fine-identity and group-label cells (k/n), pooled over leave-one-embryo-out folds. Native, the tool's own labels; ranges for scANVI span five seeds; — not applicable. Balanced accuracy, macro-F1, coverage and intervals are in Table S8.", ""]
    out.append("| Dataset | Scorer | Fine: argmax | greedy | optimal | native | Group: argmax | greedy | optimal | native |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for ds, dsname in DATASETS:
        first = True
        for method, short in IMPORTED:
            r = lookup(r15, ds, method, "pipeline (imported)")
            if r:
                # the submitted configuration and B0 are decoded greedily
                f, g = (["—"] * 4 for _ in range(2))
                f[1], g[1] = r["fine"], r["group"]
                out.append(f"| {dsname if first else ''} | {short} (pipeline) | " + " | ".join(f + g) + " |")
                first = False
        for method, short in SCORERS:
            cells = {d: lookup(r15, ds, method, d) for d in ("argmax", "greedy", "optimal", "native")}
            if not any(cells.values()):
                continue
            f = [cells[d]["fine"] if cells[d] else "—" for d in cells]
            g = [cells[d]["group"] if cells[d] else "—" for d in cells]
            out.append(f"| {dsname if first else ''} | {short} | " + " | ".join(f) + " | " + " | ".join(g) + " |")
            first = False
    out.append("")
    out.append("Abbreviations as in Section 2.4.1. Rows marked (pipeline) are from the stage-1 run of Section 3.2; both configurations use greedy assignment. The revised stage 1 of CHACAM is CH-L with optimal assignment: its predictions in the stage-1 run equal the CH-L optimal labels on every dataset.")
    return "\n".join(out)


def fmt(x, sign=False):
    t = f"{x:+.1f}" if sign else f"{x:.1f}"
    return t.replace("-", "−")


def rule(r15, result, bootstrap, orderings):
    boot = {(b["dataset"], b["scorer"]): b for b in bootstrap if b["baseline"] == "argmax" and b["comparison"] == "optimal" and b["scope"] == "all_folds" and b["seed"] == ""}
    out = ["**Table 3.** Pre-specified comparison of optimal assignment with argmax on the same score matrix, for SingleR and Seurat on the Cole–Yanai stages. Entries run from argmax to optimal. Embryos improved and worsened refer to fine-identity matches. The last column gives the change in agreement over all cells (fine and group labels), in percentage points, with a descriptive 95% embryo-bootstrap interval at fixed predictions (2,000 resamples).", ""]
    out.append("| Tool | Stage (embryos) | Fine matched | Group matched | Embryos improved / worsened / tied | All-cell change [95% interval] |")
    out.append("|---|---|---|---|---|---|")
    for tool, name in (("SR", "SingleR"), ("SU", "Seurat")):
        for st in ("CY15", "CY28", "CY51"):
            r = result["tools"][tool]["stages"][st]
            assert r["status"] == "pass"
            b = boot[(st, tool)]
            ne = len(r["fine_delta_by_embryo"])
            row = lookup(r15, st, {"SR": "SingleR", "SU": "Seurat v5"}[tool], "argmax")
            nf, ng = (row[k].split("/")[1] for k in ("fine", "group"))
            d, lo, hi = (100 * float(b[k]) for k in ("accuracy_delta", "ci_lower", "ci_upper"))
            out.append(f"| {name} | {st[2:]}-cell ({ne}) | {r['fine_argmax']}→{r['fine_optimal']} / {nf} | {r['group_argmax']}→{r['group_optimal']} / {ng} | {r['embryos_improved']} / {r['embryos_worsened']} / {r['embryos_tied']} | {fmt(d, True)} [{fmt(lo)}, {fmt(hi)}] |")
    out.append("")
    assert all(s["original_holds"] == "True" for s in orderings)
    seurat = next(s for s in orderings if s["scorer"] == "SU" and s["dataset"] == "CY15")
    out.append("All three conditions held for both tools at every stage in the order of cells and identities used in the formal run. "
               f"In a post hoc check, Seurat at the 15-cell stage met them in {seurat['holds']} of {seurat['orderings']} sampled orderings (Section 2.4.4).")
    return "\n".join(out)


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--benchmark-tables", type=Path, required=True, help="Output directory of make_benchmark_tables.py")
    parser.add_argument("--tie-order", type=Path, required=True, help="Output directory of a16_tie_order.py")
    args = parser.parse_args()
    run = args.repo_root / "runs/m16_constraint_benchmark"
    agreement = read_csv(args.benchmark_tables / "agreement_full.csv")
    tables = {
        "table2_agreement.md": agree(agreement),
        "table3_rule.md": rule(
            agreement,
            json.loads((run / "reporting_rule.json").read_text(encoding="utf-8")),
            read_csv(run / "bootstrap.csv"),
            read_csv(args.tie_order / "rule_orders_summary.csv"),
        ),
    }
    output_dir = fresh_output_directory(parser, args.output_dir)
    for name, text in tables.items():
        (output_dir / name).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
