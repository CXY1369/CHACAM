# Stage-1 benchmark (scientific extract)

Scientific extract of the specification frozen on 2026-11-01 (v3) and supplemented on 2026-11-02 (v3.1), before any new method below or the baseline B0 was run on the real expression data. The submitted configuration had already been run on Tintori (section 1). It is translated from the original language.

- SHA-256 of the frozen specification (v3.1, the file recorded by the run): `d1868b74518c235f9abe93936803e992ded1e8c5fe1fb08dd35e0c145da11404`
- SHA-256 of the earlier v3 text, which v3.1 cites in full: `8af8874dc7af0ffe1315ce41107f2f324b8e3f68552aba54a4eec65f6fe17879`

This extract is not the frozen file. It keeps the scientific rules: question, data, folds, identities, capacities, methods, metrics, the acceptance rule, descriptive statistics and the transfer test. It leaves out implementation instructions, test lists, local paths and the drafting record. Section numbers in brackets refer to the frozen specification.

- **What v3.1 changed.** v3.1 only filled one omission (zero target-side variance in the transfer test) and clarified three passages (no clipping for unstandardized methods; per-embryo scoring in the transfer test; the veto compares stage totals). The acceptance rule and its constants are unchanged from v3.
- **Later re-run (note added to this extract; not in the frozen file).** The analysis was repeated under this specification on inputs with a corrected gene-name map. The manifests of both runs record the v3.1 digest.
- **Manuscript.** Methods 2.3; Results 3.2; Table 3; Fig. 1; Table S7. Data S2–S3 are downstream outputs.

## 1. Blinding [§0]

Before the formal run, no new method and no baseline B0 was run on the Tintori or Cole–Yanai expression, and their scores were not inspected. Tests used synthetic data. Format checks, cell counts and an existing diagnostic script, whose outputs had already been seen, were allowed. Stage 1 had previously been run only on Tintori 16-cell (the submitted configuration, 27 of 40 fine-identity cells, and 16 diagnostic configurations). The Cole–Yanai stages had never been run with any stage-1 method and are the main test data.

## 2. Question [§1]

Keeping the stage-1 skeleton (identity means → similarity → bidirectional normalization → capacity-constrained assignment), do these three changes together clearly reduce stage-1 errors?

1. markers selected from training cells, instead of hand-picked or highly variable genes;
2. per-gene standardization with training-cell statistics before the similarity;
3. optimal instead of greedy assignment.

A logistic regression with fixed settings answers a diagnostic question: is the skeleton itself the bottleneck?

## 3. Data, folds, identities [§2]

| Code | Expression | Embryos | Cells | Fine-identity cells |
|---|---|---|---|---|
| T16 | Tintori 16-cell, log1p(RPKM) | 6 | 85 | 40 |
| CY15 | Cole–Yanai 15-cell, log1p(CPM) | 5 | 59 | 28 |
| CY28 | Cole–Yanai 28-cell, log1p(CPM) | 6 | 132 | 57 |
| CY51 | Cole–Yanai 51-cell, log1p(CPM) | 5 | 204 | 101 |

- **Datasets.** Each dataset is processed separately. Scores and accuracies are not compared across units.
- **Folds.** Leave one embryo out. Everything fitted (gene selection, standardization means and SDs, identity means, logistic-regression weights) uses training cells only. Held-out labels are used only for scoring.
- **Identity set.** Labels present in the training cells, in order of first appearance. Embryo and cell order follow the rows of the cell table. Every held-out label occurs in training in every fold.
- **T16.** 12 labels. ABalx, ABarx, ABplx and ABprx are ambiguous groups, each with capacity 2, from the submitted configuration. The other 8 are fine identities with capacity 1.
- **Cole–Yanai.** `label_kind = fine` gives capacity 1. Equivalence groups get the number of identities listed in the annotation field `s4_state` (2 on all three stages).
- **Structural errors.**
  - The source annotation over-subscribes 8 fine-identity cells (the same fine identity twice in one embryo: 1 in CY28, 7 in CY51) and 5 equivalence-group cells.
  - Under unique assignment, any method makes at least 8 fine errors, so the reachable Cole–Yanai fine agreement is 178/186.
  - Avoidable errors are counted as E − 8.
- **Absent identities.** A cell may be assigned an identity that its embryo lacks. This is not corrected (that would need a new threshold, or held-out labels); it is reported in `assigned_in_embryo`.

## 4. Methods [§3]

On T16, `F19F10.1` (used to construct the MS/C labels) is removed from the gene pool for every method except the submitted configuration. B0 on T16 therefore uses a different gene set from an earlier top-500-gene diagnostic, and its result is not to be reported as a reproduction of that diagnostic's 25/40.

| Name | Role | Genes | Preprocessing | Similarity → normalization | Assignment |
|---|---|---|---|---|---|
| Submitted configuration | T16 only, reproduction | the 26 configured genes | none | cosine → l1 | greedy unique |
| B0 | **baseline** | training-fold top-500 variance genes | none | cosine → l1 | greedy unique |
| Revised stage 1 | **main method** | training-fold markers, 20 per identity | training z-score, clipped ±10 | cosine → softmax (τ = 1) | optimal unique |
| A1 | decomposition | as main | none | cosine → softmax | optimal unique |
| A2 | decomposition | top-500 variance | as main | as main | optimal unique |
| A3 | decomposition | as main | as main | as main | greedy unique |
| A4 | decomposition | as main | as main | cosine, no normalization | optimal unique on Σ S |
| A5 | decomposition | as main | as main | as main | per-cell argmax of L |
| LR | diagnostic | as main | as main | logistic-regression probabilities P | optimal unique on Σ P |
| LR_argmax | diagnostic | as main | as main | P | per-cell argmax |

- **Top-500 variance genes.** Population variance (ddof = 0) on training cells; ties keep column order.
- **Markers.** Computed on training log1p expression, before standardization:
  1. Take the identity means m_k,g, with cells weighted equally within an identity.
  2. Score d_k,g = m_k,g − mean over j ≠ k of m_j,g. Identities are weighted equally.
  3. Take the top 20 genes with d_k,g > 0 per identity (all of them if fewer), with ties in column order.
  4. Merge in identity order and, within an identity, by rank, keeping first occurrences.

  The specification describes the value 20 as set before seeing the data; it is not chosen on any dataset. No detection threshold is added. An empty marker list is an error.
- **Standardization.**
  - Fit μ_g and σ_g (ddof = 0) on training cells; z = clip((x − μ_g)/σ_g, −10, 10).
  - The identity reference profile is the mean of the clipped training z-scores: clip first, then average.
  - Methods without standardization use raw log1p means and are not clipped.
  - σ_g = 0 within a dataset is an error.
- **Similarity and normalization.** Cosine S, then softmax (τ = 1) or l1 bidirectional normalization, L = P_col ⊙ P_row. The column direction runs over the held-out embryo's cells.
- **Optimal assignment.**
  - Each identity is expanded into capacity slots, and `scipy.optimize.linear_sum_assignment(maximize=True)` maximizes the summed score. Slots follow the identity order and, within an identity, the copy index.
  - Capacities must be positive integers.
  - Cells beyond the slots are unassigned and count as errors.
  - The objective is Σ score, not Σ log score, because L is not a calibrated joint probability.
  - Ties follow the solver and are reproducible within one SciPy version only.
- **Logistic regression.**
  - Multinomial, with intercept, on the standardized markers.
  - Objective: summed cross-entropy + ½‖W‖²_F, intercept unpenalized.
  - Solver: L-BFGS-B with analytic gradient, zero start, gtol 1e-6, maxiter 1000.
  - Non-convergence is an error.

## 5. Metrics [§4]

- **Primary: fine-identity agreement.** Cole–Yanai `label_kind = fine` cells and the 8 T16 fine identities. Reported pooled and as the mean over embryos.
- **Secondary.** Equivalence-group agreement. On T16, MS/C (MSa, MSp, Ca, Cp) is reported separately, because these labels are constructed from `F19F10.1`.
- **Wording.** The Cole–Yanai labels are the authors' cluster annotation, so results are called "agreement with the authors' annotation", not accuracy. (Added note: "authors" means the authors of the source dataset.)

## 6. Acceptance rule (primary decision) [§5]

The rule is computed on CY15, CY28 and CY51 only, comparing the revised stage 1 (M) with B0 (B).

- **Notation.** E_B and E_M are the fine-identity errors summed over the three stages, including the 8 structural errors. e_B,s and e_M,s are the per-stage totals.
- **Decision.** Integer comparisons, applied in order:
  1. **Improvement holds** if all of:
     - E_B − E_M ≥ 5;
     - 4 · (E_B − E_M) ≥ E_B − 8, i.e. avoidable errors fall by at least 25%;
     - e_M,s ≤ e_B,s on every stage. This compares the three stage totals, not individual embryos.
  2. **Worse** if E_M > E_B.
  3. **Near ceiling, no decision** if E_B − 8 < 5.
  4. Otherwise, **improvement criterion not met**.
- **Why.** The leave-one-embryo-out folds share training data, so p-values are not inference from independent replicates. The specification describes the thresholds 5 and 25% as judgements made before seeing the data. (Added note: this means before the new comparisons; earlier Tintori runs and data surveys were known.) The rule requires:
  - a minimum absolute gain;
  - a proportional reduction of avoidable errors;
  - no stage getting worse, so that CY51 (101 of 186 cells) does not carry the result alone. (Added note: the rule does not fully ensure this. It can still be met by a gain on CY51 alone if the other stages tie.)
- **Descriptive, decision unchanged:**
  - **Embryo sign test.** Per-embryo error differences d_e = e_B,e − e_M,e (16 embryos). The exact sign-flip one-sided p = #{Σ ±d_e ≥ Σ d_e}/2¹⁶ is reported, with a note that the folds are not independent.
  - **Paired cell counts** on fine cells: only B right, only M right, both right, both wrong.
  - **Decomposition differences** for A1–A5.
- **Diagnostic comparison.** The same rule is applied to LR vs the revised stage 1. If the improvement holds, the paper writes that a trained classifier clearly outperforms the revised skeleton on these data. The main method is not switched.
- **T16 is secondary.** Error counts and paired cell counts are reported against both B0 and the submitted configuration. The rule is computed there too, with structural floor 0, but descriptively only: T16 configurations had already been examined, and the MS/C labels are circular.

## 7. Transfer test (secondary) [§6]

- **Design.** Tintori 16-cell ↔ Cole–Yanai 15-cell. One dataset trains; each embryo of the other is the target.
- **Fitting.** Markers, identity means and logistic regression use the training side only. The gene intersection of both sides is taken first, and markers are selected inside it. When T16 trains, `F19F10.1` is removed. B0 uses unstandardized log1p expression on both sides (RPKM vs CPM), for coarse-class agreement only.
- **Standardization.**
  - Training side: training-cell statistics.
  - Target side: statistics from all target-dataset cells except the current target embryo, without labels.
- **Zero target-side variance (v3.1).**
  - A marker with zero variance on the target side is dropped from both the target matrix and the reference profile for that target embryo, even if that embryo itself is non-zero on the gene. The standard deviation is not replaced by 1.
  - For LR_argmax its input is set to 0, which is equivalent.
  - No genes left is an error.
- **Per-embryo scoring (v3.1).** Each target embryo is scored alone.
- **Methods.** Only per-cell argmax for the revised stage 1, B0 and LR_argmax, because capacities do not transfer.
- **Coarse classes.** Labels are mapped to 8 coarse classes, and coarse-class agreement is reported per direction:

  | Class | T16 | CY15 |
  |---|---|---|
  | ABal | ABalx | ABala, ABalp |
  | ABar | ABarx | ABara, ABarp |
  | ABp | ABplx, ABprx | ABpxa, ABpxp |
  | C | Ca, Cp | Cx |
  | MS | MSa, MSp | MSx |
  | Ea | Ea | Ea |
  | Ep | Ep | Ep |
  | P | D, P4 | P3 |

## 8. Code constraint [§7]

- **New library functions:** `chacam.preprocess.select_hvg_genes`, `select_markers`, `fit_standardizer`, and `chacam.assignment.optimal_assign`.
- **Unchanged:** the pipeline, schema, reference and attention modules, and the configuration format.
- **Entry check.** The submitted configuration's per-cell T16 labels must reproduce the earlier diagnostic output exactly (27/40), or the run stops.

## 9. Interpretation [§10]

- **Improvement holds.** The revised stage 1 is integrated into the pipeline in a later step.
- **Not met, or worse.** Stage 1 keeps the submitted configuration, and the paper states that the three changes gave no clear improvement on these data. Decomposition results are descriptive and are not used to pick a new main method.
- **Near ceiling.** The paper states this, makes no improvement claim, and refers to the T16 description and the transfer test.
- **LR clearly better.** The paper notes that the skeleton may be the bottleneck, as a future direction.
