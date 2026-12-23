"""Draw Figs. 1-4 of the main text from archived run outputs.

Needs matplotlib. Writes PDF, SVG and 300-dpi PNG files to --output-dir.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from _cli import argument_parser, fresh_output_directory

TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
DEC = {"argmax": ("Argmax", "#257de0", "o"), "greedy": ("Greedy", "#f47230", "s"), "optimal": ("Optimal", "#00b894", "^")}
SCORERS = {"LR": "Logistic\nregression", "PC": "Centroid\nPearson", "NN": "Nearest\nneighbor",
           "CH_S": "CHACAM\n(S)", "CH_L": "CHACAM\n(L)", "SR": "SingleR", "SU": "Seurat"}
SHORT = {"LR": "LR", "PC": "PC", "NN": "NN", "CH_S": "CH-S", "CH_L": "CH-L", "SR": "SR", "SU": "SU"}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42,
})


def save(fig, out, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def style(ax, ylabel=None):
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel)


def fig2(runs, out):
    d = pd.read_csv(runs / "m16_constraint_benchmark/per_embryo.csv")
    d = d[(d.scale == "native") & d.dataset.isin(["CY15", "CY28", "CY51"]) & d.scorer.isin(SCORERS) & d.decoder.isin(DEC)]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharey=True)
    rng = np.random.default_rng(0)
    for c, stage in enumerate(["CY15", "CY28", "CY51"]):
        for r, sub in enumerate(["fine", "group"]):
            ax = axes[r, c]
            s = d[d.dataset == stage]
            for i, sc in enumerate(SCORERS):
                for j, (dec, (lab, col, mk)) in enumerate(DEC.items()):
                    x0 = i + (j - 1) * 0.26
                    e = s[(s.scorer == sc) & (s.decoder == dec) & (s[f"{sub}_total"] > 0)]
                    frac = e[f"{sub}_correct"] / e[f"{sub}_total"]
                    ax.scatter(x0 + rng.uniform(-0.04, 0.04, len(frac)), frac, s=7, color=col, marker=mk, alpha=0.5, linewidths=0)
                    pooled = e[f"{sub}_correct"].sum() / e[f"{sub}_total"].sum()
                    ax.plot([x0 - 0.1, x0 + 0.1], [pooled, pooled], color=col, linewidth=2, solid_capstyle="round")
            n = int(s[(s.scorer == "LR") & (s.decoder == "argmax")][f"{sub}_total"].sum())
            ne = s.fold.nunique()
            ax.set_title(f"{stage[2:]}-cell, {sub}\n{n} cells, {ne} embryos", fontsize=8, loc="left")
            ax.set_xticks(range(len(SCORERS)))
            ax.set_xticklabels(SHORT.values() if r == 1 else [], fontsize=7)
            ax.set_ylim(-0.03, 1.03)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
            style(ax, "Agreement with annotation" if c == 0 else None)
    handles = [Line2D([], [], color=col, marker=mk, markersize=3.5, linewidth=2, label=lab) for lab, col, mk in DEC.values()]
    handles.append(Line2D([], [], color="none", label="markers: one embryo; line: pooled"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out, "Fig2_ColeYanai_agreement")


def fig3(runs, out):
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], hspace=0.55, wspace=0.32)

    # A: masked-pair benchmark per embryo (Cole-Yanai, oracle)
    ax = fig.add_subplot(gs[0, 0])
    pe = pd.read_csv(runs / "pseudo_ambiguity/per_embryo.csv")
    pe = pe[(pe.dataset == "Cole-Yanai") & (pe["mode"] == "oracle") & (pe.resolved > 0)]
    stages = [15, 28, 51]
    rng = np.random.default_rng(1)
    for i, st in enumerate(stages):
        e = pe[pe.stage == st]
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(e)), e.correct / e.resolved, s=12 + 10 * e.resolved, color="#257de0",
                   alpha=0.7, linewidths=0)
        k, n = int(e.correct.sum()), int(e.resolved.sum())
        ax.text(i, 1.08, f"{k}/{n}", ha="center", fontsize=7, color=MUTED)
    ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=0.7)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{s}-cell" for s in stages])
    ax.set_ylim(-0.05, 1.15)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0%", "50%", "100%"])
    style(ax, "Agreed / resolved, per embryo")
    formal = pd.read_csv(runs / "pseudo_ambiguity/summary.csv")
    formal = formal[(formal.dataset == "Cole-Yanai") & (formal.stage == "all") & (formal["mode"] == "oracle")].iloc[0]
    ax.set_title(f"A  Masked-pair benchmark (Cole–Yanai)\n    all stages {int(formal.correct)}/{int(formal.resolved)} agreed; sign test p = {formal.sign_test_p:.2f}", loc="left", fontsize=8)

    # B: sensitivity to K and to the L-R list
    ax = fig.add_subplot(gs[0, 1])
    k = pd.read_csv(runs / "a14_k_sensitivity_2026-12-21/summary_by_K.csv")
    k = k[(k.dataset == "Cole-Yanai") & (k.stage == "all") & (k["mode"] == "oracle")]
    s = pd.read_csv(runs / "a15_base_vs_expanded_2026-12-21/summary_by_set.csv")
    s = s[(s.dataset == "Cole-Yanai") & (s.stage == "all") & (s["mode"] == "oracle")]
    rows = [(("all" if int(r.K) > 1000 else f"K={int(r.K)}"), r.correct, r.resolved, r.sign_test_p, "#257de0") for r in k.itertuples()]
    names = {"base": "Armingol list", "added": "Added pairs", "expanded": "Expanded list"}
    rows += [(names[r.lr_set], r.correct, r.resolved, r.sign_test_p, "#f47230") for r in s.itertuples() if r.lr_set != "expanded"]
    for i, (lab, c, n, p, col) in enumerate(rows):
        ax.scatter([i], [c / n], s=22, color=col, zorder=3, edgecolors="white", linewidths=0.8)
        ax.text(i, c / n + 0.05, f"{int(c)}/{int(n)}", ha="center", va="bottom", fontsize=5.5, color=TEXT)
        ax.text(i, 0.93, f"p={p:.2f}", rotation=90, ha="center", va="bottom", fontsize=6, color=MUTED)
    ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=0.7)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], rotation=40, ha="right", fontsize=6.5)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0%", "50%", "100%"])
    style(ax, "Agreed / resolved")
    ax.set_title("B  Post hoc sensitivity: number of pairs (K=50 formal)\n    and ligand–receptor list (expanded = K=50)", loc="left", fontsize=8)

    # C: contact information in L-R co-expression (original contact table), six primary tests
    ax = fig.add_subplot(gs[1, 0])
    sm = pd.read_csv(runs / "lr_contact_information/summary.csv")
    nd = pd.read_csv(runs / "lr_contact_information/null_distribution.csv")
    sm = sm[sm.primary.astype(str) == "True"].reset_index(drop=True)
    for i, r in sm.iterrows():
        null = nd[(nd.tier == r.tier) & (nd.k == r.k)].stratified_auroc
        v = ax.violinplot([null], positions=[i], widths=0.7, showextrema=False)
        for b in v["bodies"]:
            b.set_facecolor("#cfcfcf")
            b.set_alpha(1)
        ax.scatter([i], [r.observed_auroc], color="#257de0", s=20, zorder=3)
        ax.text(i, 0.75, f"{r.holm_p_value:.2f}", ha="center", fontsize=6, color=MUTED)
    ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=0.7)
    ax.set_xticks(range(len(sm)))
    ax.set_xticklabels([f"tier {r.tier}\nK={int(r.k):,}" for r in sm.itertuples()], fontsize=6.5)
    ax.set_ylim(0.3, 0.8)
    style(ax, "Stratified AUROC")
    ax.set_title("C  Contact information in L–R co-expression\n    original contact table; observed (dot) vs 999 flips;\n    Holm p above (frame-level rerun in Table 4)", loc="left", fontsize=8)

    # D: contact-geometry scoring
    ax = fig.add_subplot(gs[1, 1])
    p = json.loads((runs / "m11_contact_cci/primary.json").read_text())
    vals = [("Correct", p["C"], "#00b894"), ("Wrong", p["W"], "#f47230"), ("Tied", p["ties"], "#9c9c9c")]
    ax.barh(range(3), [v[1] for v in vals], color=[v[2] for v in vals], height=0.55)
    for i, (lab, v, _) in enumerate(vals):
        ax.text(v + 0.8, i, str(v), va="center", fontsize=7)
    ax.set_yticks(range(3))
    ax.set_yticklabels([v[0] for v in vals])
    ax.invert_yaxis()
    ax.set_xlabel("Sister decisions")
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_title(f"D  Contact-geometry scoring (area-weighted)\n    exact test over $2^{{21}}$ flips of 21 leaf sister pairs, p = {p['p']:.2f}", loc="left", fontsize=8)
    save(fig, out, "Fig3_stage2_tests")


def fig4(runs, out):
    d = pd.read_csv(runs / "m17_ciona_constraint/per_embryo.csv")
    t = pd.read_csv(runs / "m17_ciona_constraint/ties.csv")
    d = d[(d.scale == "native") & d.decoder.isin(["argmax", "optimal"]) & d.scorer.isin(SCORERS)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, ds, title in zip(axes, ["CI16H", "CI16M"], ["HiSeq", "MiSeq"]):
        for i, sc in enumerate(SCORERS):
            e = d[(d.dataset == ds) & (d.scorer == sc)].pivot(index="fold", columns="decoder", values="fine_correct")
            for fold, r in e.iterrows():
                ax.plot([i - 0.17, i + 0.17], [r["argmax"], r["optimal"]], color="#bdbdbd", linewidth=0.7, zorder=1)
            ax.scatter(np.full(len(e), i - 0.17), e["argmax"], color=DEC["argmax"][1], s=14, zorder=2, linewidths=0)
            ax.scatter(np.full(len(e), i + 0.17), e["optimal"], color=DEC["optimal"][1], marker="^", s=16, zorder=2, linewidths=0)
            tt = t[(t.dataset == ds) & (t.scorer == sc)]
            if len(tt) and ((tt.optimal_max > tt.optimal_min).any() or (tt.argmax_max > tt.argmax_min).any()):
                for q, (fold, r) in enumerate(tt.set_index("fold").iterrows()):
                    dx = 0.30 + 0.035 * q
                    ax.plot([i - dx, i - dx], [r.argmax_min, r.argmax_max], color=DEC["argmax"][1], linewidth=0.6, alpha=0.7)
                    ax.plot([i + dx, i + dx], [r.optimal_min, r.optimal_max], color=DEC["optimal"][1], linewidth=0.6, alpha=0.7)
            ax.text(i, 8.6, f"{int(e["argmax"].sum())}→{int(e["optimal"].sum())}", ha="center", fontsize=6.5, color=MUTED)
        ax.set_xticks(range(len(SCORERS)))
        ax.set_xticklabels(SCORERS.values(), fontsize=6.5)
        ax.set_ylim(-0.4, 9.2)
        ax.set_yticks(range(0, 9, 2))
        style(ax, "Cells agreeing (of 8 per embryo)" if ds == "CI16H" else None)
        ax.set_title(f"{title} (4 embryos; totals of 32 above)", loc="left", fontsize=8)
    handles = [Line2D([], [], color=DEC["argmax"][1], marker="o", linestyle="", label="Argmax"),
               Line2D([], [], color=DEC["optimal"][1], marker="^", linestyle="", label="Optimal"),
               Line2D([], [], color="#bdbdbd", label="same embryo"),
               Line2D([], [], color=MUTED, linewidth=0.6, label="range over tied scores (one per embryo)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "Fig4_Ciona")


@plt.rc_context({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
def fig1(runs, out):
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

    fig = plt.figure(figsize=(7.2, 6.48))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 90)
    ax.axis("off")

    def box(x, y, w, h, title, body, edge="#257de0"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec=edge, lw=1))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=7.5, fontweight="bold")
        ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top", fontsize=6.5, color=MUTED, linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, color=MUTED, lw=0.8))

    ax.text(0, 89, "A  Stage 1: assignment under known composition", fontsize=8.5, fontweight="bold", va="top")
    box(1.5, 68.5, 20, 15.5, "Training embryos", "annotated cells\nmarkers per identity\n(≤20, training fold only)\nz-scores, clipped ±10")
    box(26, 68.5, 21, 15.5, "Score matrix", "cells × identities\ncosine similarity S,\nthen two-way softmax L\n(panel B)")
    box(52, 68.5, 21, 15.5, "Decoder", "argmax (no constraint)\ngreedy\noptimal assignment\nwith capacities")
    box(78, 68.5, 21, 15.5, "Held-out embryo", "one identity per cell;\nsisters as a group label\n(capacity 2); excess cells\nleft unassigned", edge="#00b894")
    for x in (22.3, 47.8, 73.8):
        arrow(x, 76.2, x + 3.6, 76.2)
    ax.text(62.5, 65.6, "capacities from the known composition: cells per identity in one embryo", ha="center", fontsize=6.3, color=MUTED, style="italic")

    # B: the archived scores of one held-out embryo; L is recomputed from S and compared with the archive.
    ax.text(0, 61, "B  Computation of the score matrix (one held-out embryo)", fontsize=8.5, fontweight="bold", va="top")
    scores, embryo = runs / "m16_constraint_benchmark/scores/CY15", "13c"
    order = ["ABala", "ABalp", "ABara", "ABarp", "ABpxa", "ABpxp", "MSx", "Ea", "Ep", "Cx", "P3"]
    sim = pd.read_csv(scores / f"CH_S/{embryo}.csv", index_col=0)[order]
    truth = pd.read_csv(runs / "m16_constraint_benchmark/predictions.csv", dtype=str)
    truth = truth[(truth.dataset == "CY15") & (truth.fold == embryo)].drop_duplicates("cell_id").set_index("cell_id").label
    sim = sim.loc[sorted(sim.index, key=lambda c: (order.index(truth[c]), c))]
    e = np.exp(sim)
    p_col, p_row = e / e.sum(axis=0), e.div(e.sum(axis=1), axis=0)
    archived = pd.read_csv(scores / f"CH_L/{embryo}.csv", index_col=0).loc[sim.index, order]
    if not np.allclose(p_col * p_row, archived, rtol=0, atol=1e-12):
        raise SystemExit("two-way softmax of S differs from the archived L")
    blues = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#257de0", "#0c3566"])
    signed = LinearSegmentedColormap.from_list("signed", ["#f47230", "#f1f1f1", "#257de0"])
    panels = [("S", "cosine similarity", sim, signed), ("P$_\\mathbf{col}$", "softmax over cells\n(each column sums to 1)", p_col, blues),
              ("P$_\\mathbf{row}$", "softmax over identities\n(each row sums to 1)", p_row, blues), ("L", "element-wise product", archived, blues)]
    x0, y0, w, h = [6.5, 31.3, 55, 79.3], 29, 19.5, 21
    for i, ((name, note, m, cmap), x) in enumerate(zip(panels, x0)):
        a = fig.add_axes([x / 100, y0 / 90, w / 100, h / 90])
        lim = np.abs(m.to_numpy()).max()
        im = a.imshow(m, cmap=cmap, aspect="auto", **({"norm": TwoSlopeNorm(0, -lim, lim)} if name == "S" else {}))
        a.set_xticks(np.arange(len(order) + 1) - 0.5, minor=True)
        a.set_yticks(np.arange(len(m) + 1) - 0.5, minor=True)
        a.grid(which="minor", color="white", linewidth=0.6)
        a.tick_params(which="both", length=0, pad=1.5)
        a.spines[:].set_visible(False)
        a.set_xticks(range(len(order)), order, rotation=90, fontsize=6.8)
        a.set_yticks(range(len(m)), [f"cell {k + 1}" for k in range(len(m))] if i == 0 else [], fontsize=6.8)
        if name in "SL":
            for r, c in enumerate(m.index):
                a.add_patch(Rectangle((order.index(truth[c]) - 0.5, r - 0.5), 1, 1, fill=False, ec=TEXT, lw=0.9, zorder=3))
                a.scatter(m.loc[c].to_numpy().argmax(), r, s=11, color="white", edgecolors=TEXT, linewidths=0.6, zorder=4)
        ax.text(x + w / 2, y0 + h + 4.6, name, ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.text(x + w / 2, y0 + h + 4.3, note, ha="center", va="top", fontsize=6.8, color=MUTED, linespacing=1.2)
        bar = fig.add_axes([(x + 3) / 100, (y0 - 7.2) / 90, (w - 6) / 100, 0.8 / 90])
        cb = fig.colorbar(im, cax=bar, orientation="horizontal")
        cb.outline.set_visible(False)
        lo, hi = im.get_clim()
        cb.set_ticks([lo, 0, hi] if name == "S" else [lo, hi])
        cb.ax.set_xticklabels([f"{v:.2f}".replace("-", "−") for v in cb.get_ticks()] if name != "L" else [f"{v:.3f}" for v in (lo, hi)], fontsize=6.8)
        cb.ax.tick_params(length=0, pad=1.5)
    ax.add_patch(Rectangle((61.5, 59.1), 1.5, 1.4, fill=False, ec=TEXT, lw=0.9))
    ax.text(63.9, 59.8, "published label", fontsize=6.5, va="center")
    ax.scatter(80, 59.8, s=11, color="white", edgecolors=TEXT, linewidths=0.6)
    ax.text(81.4, 59.8, "highest score of the cell", fontsize=6.5, va="center")
    mid = y0 + h / 2
    arrow(x0[0] + w + 0.9, mid, x0[1] - 0.9, mid)
    ax.text((x0[1] + w + x0[2]) / 2, mid, "$\\odot$", ha="center", va="center", fontsize=10, color=MUTED)
    ax.text((x0[2] + w + x0[3]) / 2, mid, "=", ha="center", va="center", fontsize=11, color=MUTED)

    ax.text(0, 16.5, "C  Stage 2: triangulation (tested; no signal detected)", fontsize=8.5, fontweight="bold", va="top")
    cells = {"r": (8, 6), "X": (20, 10), "Y": (20, 2.6)}
    for name, (x, y) in cells.items():
        ax.add_patch(Circle((x, y), 2.4, fc="#eaf2fc" if name == "r" else "white", ec="#257de0", lw=1))
        ax.text(x, y, name, ha="center", va="center", fontsize=7.5)
    ax.plot([10.3, 17.7], [6.8, 9.2], color="#00b894", lw=2)
    ax.text(10.6, 9, "contact", fontsize=6, color=MUTED, rotation=17)
    ax.text(25, 6.2, "r contacts sister position X, not Y.\nTwo candidate cells $c_1$, $c_2$: orientation ($c_1$→X, $c_2$→Y)\nis preferred if $c_1$ co-expresses ligand–receptor pairs\nwith r more than $c_2$ does (≤50 pairs, selected in\ntraining embryos).", fontsize=6.5, color=TEXT, va="center")

    ax.text(66, 16.5, "D  Evaluation", fontsize=8.5, fontweight="bold", va="top")
    ax.text(66, 12, "• agreement with published\n   expression-based annotation\n   (Tintori; Cole–Yanai)\n• masked-pair benchmark for stage 2\n• dissection labels ($Ciona$)", fontsize=6.5, va="top", linespacing=1.4)
    save(fig, out, "Fig1_workflow")


def main():
    parser = argument_parser(__doc__)
    args = parser.parse_args()
    runs = args.repo_root / "runs"
    out = fresh_output_directory(parser, args.output_dir)
    fig1(runs, out)
    fig2(runs, out)
    fig3(runs, out)
    fig4(runs, out)


if __name__ == "__main__":
    main()
