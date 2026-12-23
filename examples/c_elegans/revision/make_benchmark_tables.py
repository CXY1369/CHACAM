"""Build the full agreement and decoder tables from the archived composition-constraint benchmark.

Reads only runs/m16_constraint_benchmark/ (no refitting). Writes Markdown and CSV to --output-dir.
"""
import pandas as pd

from _cli import argument_parser, fresh_output_directory

DATASETS = ["T16", "CY15", "CY28", "CY51"]
SCORER_NAMES = {
    "LR": "Logistic regression", "CH_S": "CHACAM cosine (S)", "CH_L": "CHACAM bidirectional softmax (L)",
    "PC": "Centroid Pearson", "NN": "1-nearest neighbor", "SR": "SingleR", "SU": "Seurat v5",
}
IMPORTED_NAMES = {
    "M4": "CHACAM stage 1, as submitted (imported)",
    "B0": "CHACAM stage 1, baseline B0 (imported)",
    "M10": "CHACAM stage 1, revised M10 (imported)",
}
DECODERS = ["argmax", "greedy", "optimal", "native"]


def pct(x):
    return "NA" if pd.isna(x) else f"{100 * x:.1f}"


def ci(row):
    if pd.isna(row.get("ci_lower")):
        return ""
    return f"{100 * row['accuracy_delta']:+.1f} [{100 * row['ci_lower']:+.1f}, {100 * row['ci_upper']:+.1f}]"


def load(run):
    summary = pd.read_csv(run / "summary.csv")
    summary = summary[(summary["scope"] == "all_folds") & (summary["scale"] == "native")]
    r15 = pd.read_csv(run / "r1_5_table.csv")
    boot = pd.read_csv(run / "bootstrap.csv")
    timing = pd.read_csv(run / "timing.csv")
    scanvi = pd.read_csv(run / "scanvi_seed_ranges.csv")
    return summary, r15, boot, timing, scanvi


def boot_lookup(boot, dataset, scorer, baseline):
    rows = boot[(boot.dataset == dataset) & (boot.scorer == scorer) & (boot.baseline == baseline)
                & (boot.comparison == "optimal") & boot.seed.isna()]
    return None if rows.empty else rows.iloc[0]


def r1_5(summary, r15, boot, scanvi):
    rows = []
    for ds in DATASETS:
        n = summary[summary.dataset == ds].iloc[0]
        for code, name in IMPORTED_NAMES.items():
            hit = r15[(r15.dataset == ds) & (r15.scorer == code)]
            if hit.empty:
                continue
            h = hit.iloc[0]
            rows.append(dict(dataset=ds, method=name, decoder="pipeline (imported)", fine=f"{int(h.fine_correct)}/{int(h.fine_total)}",
                             group=f"{int(h.group_correct)}/{int(h.group_total)}", accuracy=pct(h.accuracy),
                             balanced_accuracy=pct(h.balanced_accuracy), macro_f1=pct(h.macro_f1),
                             coverage=pct(h.coverage), gain_vs_argmax=""))
        for scorer, name in SCORER_NAMES.items():
            for dec in DECODERS:
                hit = summary[(summary.dataset == ds) & (summary.scorer == scorer) & (summary.decoder == dec)
                              & summary.seed.isna()]
                if hit.empty:
                    continue
                h = hit.iloc[0]
                b = boot_lookup(boot, ds, scorer, "argmax") if dec == "optimal" else None
                rows.append(dict(dataset=ds, method=name, decoder=dec, fine=f"{int(h.fine_correct)}/{int(h.fine_total)}",
                                 group=f"{int(h.group_correct)}/{int(h.group_total)}", accuracy=pct(h.accuracy),
                                 balanced_accuracy=pct(h.balanced_accuracy), macro_f1=pct(h.macro_f1),
                                 coverage=pct(h.coverage), gain_vs_argmax="" if b is None else ci(b)))
        if ds != "T16":
            for dec in ["argmax", "greedy", "optimal"]:
                s = scanvi[(scanvi.dataset == ds) & (scanvi.decoder == dec)].set_index("metric")
                rng = lambda m, f=pct: f"{f(s.loc[m, 'min'])}–{f(s.loc[m, 'max'])}"
                cnt = lambda m: f"{int(s.loc[m, 'min'])}–{int(s.loc[m, 'max'])}"
                rows.append(dict(dataset=ds, method="scANVI (diagnostic; range over 5 seeds)", decoder=dec,
                                 fine=f"{cnt('fine_correct')}/{int(n.fine_total)}", group=f"{cnt('group_correct')}/{int(n.group_total)}",
                                 accuracy=rng("accuracy"), balanced_accuracy=rng("balanced_accuracy"),
                                 macro_f1=rng("macro_f1"), coverage=rng("coverage"), gain_vs_argmax=""))
    return pd.DataFrame(rows)


def r2_4(summary, boot, timing):
    rows = []
    t = timing[timing.seed.isna()].groupby(["dataset", "scorer"])["seconds"].agg(["sum", "median"])
    for ds in DATASETS:
        for scorer, name in SCORER_NAMES.items():
            opt = summary[(summary.dataset == ds) & (summary.scorer == scorer) & (summary.decoder == "optimal")].iloc[0]
            arg = summary[(summary.dataset == ds) & (summary.scorer == scorer) & (summary.decoder == "argmax")].iloc[0]
            gre = summary[(summary.dataset == ds) & (summary.scorer == scorer) & (summary.decoder == "greedy")].iloc[0]
            b_arg = boot_lookup(boot, ds, scorer, "argmax")
            b_gre = boot_lookup(boot, ds, scorer, "greedy")
            rows.append(dict(
                dataset=ds, scorer=name,
                acc_argmax=pct(arg.accuracy), acc_greedy=pct(gre.accuracy), acc_optimal=pct(opt.accuracy),
                bal_acc_optimal=pct(opt.balanced_accuracy), macro_f1_optimal=pct(opt.macro_f1),
                coverage_optimal=pct(opt.coverage),
                optimal_minus_argmax=ci(b_arg), optimal_minus_greedy=ci(b_gre),
                seconds_total=f"{t.loc[(ds, scorer), 'sum']:.0f}", seconds_median_fold=f"{t.loc[(ds, scorer), 'median']:.1f}",
            ))
    return pd.DataFrame(rows)


def to_md(frame, path, title, notes):
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"# {title}\n\n")
        for ds, part in frame.groupby("dataset", sort=False):
            handle.write(f"## {ds}\n\n")
            cols = [c for c in part.columns if c != "dataset"]
            handle.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
            for _, row in part.iterrows():
                handle.write("| " + " | ".join(str(row[c]) for c in cols) + " |\n")
            handle.write("\n")
        handle.write("**Notes.**\n\n" + "\n".join(f"- {n}" for n in notes) + "\n")


def main():
    parser = argument_parser(__doc__)
    args = parser.parse_args()
    tables = load(args.repo_root / "runs/m16_constraint_benchmark")
    out = fresh_output_directory(parser, args.output_dir)
    summary, r15, boot, timing, scanvi = tables
    t1 = r1_5(summary, r15, boot, scanvi)
    t2 = r2_4(summary, boot, timing)
    t1.to_csv(out / "agreement_full.csv", index=False)
    t2.to_csv(out / "decoder_full.csv", index=False)
    common = [
        "Source: archived formal run (`runs/m16_constraint_benchmark/`), leave-one-embryo-out; "
        "agreement is with the published annotation, not with lineage-traced identity.",
        "Percentages: accuracy over all cells; balanced accuracy and macro-F1 over truth labels present in the dataset; "
        "coverage = labeled cells / all cells (CY15 constrained decoders leave 1 of 59 cells unassigned: 16 cells, 15 slots in embryo 17c2).",
        "Intervals: 95% embryo-bootstrap percentile interval (2,000 resamples, seed 20261219) of the paired all-cell accuracy difference, "
        "in percentage points. Descriptive; with 5–6 embryos per dataset they are not significance tests.",
        "Stage-two triangulation outputs are excluded because their fine identities have no truth labels.",
    ]
    to_md(t1, out / "agreement_full.md", "Per-dataset agreement with the published annotation", common + [
        "decoder: argmax = row-wise maximum; greedy / optimal = capacity-constrained assignment (optimal = Hungarian-type, maximizes summed score); "
        "native = the tool's own label output (SingleR fine-tuned labels; Seurat predicted.id). `gain_vs_argmax` is given on optimal rows.",
        "Imported rows are recomputed from the frozen predictions of the 2026-12-15 stage-1 re-run without refitting. "
        "`M4` is the stage-1 configuration of the submitted manuscript (T16 only).",
        "scANVI is a diagnostic only (Cole-Yanai stages; T16 has no raw counts); ranges over seeds 0–4.",
        "Pre-specified rule (fixed before any SingleR or Seurat output): optimal vs argmax for SingleR and Seurat on CY15/CY28/CY51; outcome both_pass.",
    ])
    to_md(t2, out / "decoder_full.md", "Baselines, metrics, decoders and runtime", common + [
        "Comparators: correlation matching (centroid Pearson), nearest neighbor, supervised classification (logistic regression), "
        "reference-based tools (SingleR, Seurat; scANVI in the agreement table), and expression-only CHACAM (S and L) under the same capacity constraint.",
        "`optimal_minus_greedy` compares greedy with optimal (Hungarian-type) assignment.",
        "Runtime: wall-clock seconds summed over folds and median per fold, on one Apple-silicon (arm64) Mac. Python scorer times include a shared "
        "per-fold feature fit (marker selection and standardization), so they are not independent; R times include container start-up. Descriptive only.",
    ])


if __name__ == "__main__":
    main()
