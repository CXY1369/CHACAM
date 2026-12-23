# Composition constraint across scorers, *C. elegans* (scientific extract)

Scientific extract of the specification frozen on 2026-12-19, before any of the third-party scorers was run on the real labels, and of its one amendment, frozen on the same day before the formal run.

- SHA-256 of the frozen specification: `f404a99445fd73b871ff7a670c680f6df5d9af750d822392232619150ecd002a`
- SHA-256 of the frozen amendment 1: `1043f36e2f31ceeff655f72795f6512e8a5807420178243b0657724e573adfae`

This extract is not the frozen file. It keeps the scientific rules: questions, data, folds, scorers, decoders, metrics, the reporting rule, robustness, blinding and amendments. It leaves out implementation instructions, test lists, local paths and the drafting record. Section numbers in brackets refer to the frozen specification. Manuscript: Methods 2.4; Results 3.3–3.4; Tables 2–5; Fig. 2; Tables S4 and S8–S10.

## 1. Prior exposure and blinding [§0]

- The stage-1 benchmark (Methods 2.3) had already been run. Its logistic-regression, CHACAM S and CHACAM L outputs, and their decoders, had been read. They are re-run here for completeness and **do not enter the reporting rule**.
- **What those outputs had shown.** With the same logistic-regression probabilities, fine-label correct counts rose from argmax to optimal assignment on all four datasets. The bidirectional softmax changed only 9 of 480 assignments under optimal assignment. This post hoc observation motivated the analysis.
- **Registration constraint.** Until the formal run, nobody was to run SingleR, Seurat, centroid Pearson, nearest-neighbour or scANVI on the real Tintori or Cole–Yanai expression with the real labels, or to look at their scores. Tests were to use synthetic data only.
- One exception: a smoke run with labels permuted within each embryo (all cells, `numpy.random.default_rng(1)`; on Cole–Yanai one permutation applied jointly to label, label kind and the equivalence-group field `s4_state`). Only exit status, per-fold status codes and runtimes were to be kept; all other outputs were to be deleted unread.

## 2. Questions [§1]

**Primary (governs the wording; section 7).** For SingleR and for Seurat, on the Cole–Yanai stages, does optimal assignment agree with the published annotation more often than row argmax on the same score matrix, without losing group-label agreement?

**Descriptive.**

1. The same comparison for every scorer, including greedy assignment, on all four datasets.
2. Robustness of the gain when cells are missing or capacities are wrong (section 8).
3. Per dataset, per scorer, accuracy under each decoder and each tool's native output (section 9).
4. scANVI as a diagnostic on the Cole–Yanai stages.

**Not asked.** Whether the constraint helps cell annotation in general, or whether any method recovers *true* identity. The specification describes all labels as the published, largely expression-based annotations; the analysis measures agreement with them. (Added note: this is not exact. The Tintori labels that separate the two daughters of MS and of C are not published. They were constructed with an `F19F10.1` rule whose threshold was set after inspecting the data.)

## 3. Data, folds, identities and capacities [§2]

| Code | Expression | Embryos (folds) | Cells | Fine-label cells |
|---|---|---|---|---|
| T16 | Tintori 16-cell, log1p(RPKM) | 6 | 85 | 40 |
| CY15 | Cole–Yanai 15-cell, log1p(CPM) | 5 | 59 | 28 |
| CY28 | Cole–Yanai 28-cell, log1p(CPM) | 6 | 132 | 57 |
| CY51 | Cole–Yanai 51-cell, log1p(CPM) | 5 | 204 | 101 |

- **Inputs.** The same post-alias inputs as the stage-1 benchmark, checked against a SHA-256 allowlist before loading. scANVI uses the Cole–Yanai raw counts (GEO GSE83523), subset to the analysed cells.
- **Folds.** Leave one embryo out. Gene selection, standardization, models and references are fitted on training cells only, with these stated exceptions, which use held-out *expression* and never held-out *labels*:
  - Seurat's anchors and transfer weights depend on the query set;
  - scANVI trains with the held-out cells unlabelled;
  - CHACAM L normalizes across the held-out cells (column softmax).
- **Identity set.** The labels present in the training cells, in order of first appearance.
- **Fine and group cells.** The distinction is used for evaluation only and does not affect scoring.
- **Capacities.** Computed from **training rows only**, by the stage-1 capacity rule. Held-out labels are never used for scoring or capacities; they are used for evaluation and to choose which cells the deletion analyses remove.
- **Structural errors.** The source annotation over-subscribes some identities within an embryo: 1 fine cell in CY28; 7 fine cells and 5 group cells in CY51. Constrained decoders cannot get all of these right. Report them as they fall; no adjustment.
- **Small classes.** The smallest training class has 1 cell in some CY51 folds. Every scorer must handle this, or else it follows the failure rule.

## 4. Scorers [§3]

Each scorer returns, per fold, a held-out-cell × identity score matrix: higher is better, values finite, native scale.

- **Shared Python features.** These are the stage-1 features: 20 training-fold markers per identity (`F19F10.1` excluded on T16), with z-scores fitted on training cells and clipped at ±10.
- **LR.** Logistic-regression `predict_proba`, unchanged from the stage-1 benchmark.
- **CH_S and CH_L.** CHACAM cosine S, and the bidirectional softmax L with τ = 1.
- **PC.** Pearson correlation with each identity's training centroid. A constant vector gives 0.
- **NN.** The largest Pearson correlation with any single training cell of the identity.
- **Expression passed to R.** On T16, `F19F10.1` is removed from the matrix before it is written for SingleR and Seurat.
- **Labels passed to R.** Training labels are mapped to safe ids before R is called. The mapping is checked as a bijection on return.
- **SR (SingleR):**
  - Input is the stored log expression.
  - Call: `SingleR(test = held-out, ref = training, labels, de.method = "wilcox", fine.tune = FALSE, prune = FALSE)`.
  - The score matrix is `$scores`.
  - The native output is `$labels` from a second call with `fine.tune = TRUE, prune = FALSE`.
- **SU (Seurat v5):**
  - Data: the stored log values go into the `data` layer; `NormalizeData` is not called.
  - Reference: dispersion-based 2,000 variable features, `ScaleData`, `RunPCA(npcs = d)`.
  - Anchors: `FindTransferAnchors(reduction = "pcaproject", dims = 1:d, k.anchor = a, k.filter = NA, k.score = s)`.
  - Transfer: `TransferData(k.weight = w, prediction.assay = FALSE)`.
  - Score matrix: the per-identity `prediction.score.*` columns. These are weighted anchor votes, not probabilities. A missing identity column fails the fold.
  - Native output: `predicted.id`.
  - Fixed small-sample rule, with n_ref training and n_q held-out cells:
    - d = min(30, n_ref − 1, n_q − 1);
    - a = min(5, n_q − 1);
    - s = min(30, n_q − 1);
    - w = min(50, U), where U is the number of distinct query cells in the anchor set.
  - Seurat's default seeds are used and recorded.
- **SCANVI (diagnostic only, Cole–Yanai only):**
  - raw integer counts, duplicated gene ids dropped;
  - `SCVI(n_latent = 10)`, trained for 200 epochs with `train_size = 1.0`;
  - then `SCANVI.from_scvi_model`, trained for 100 epochs with `train_size = 1.0`;
  - soft predictions for the held-out cells;
  - seeds 0–4, kept per seed. It has no native decoder.
- **Failure rule:**
  - Failures are recorded per tool and fold, and per seed for scANVI.
  - A fold fails on an error, on U < 2 for Seurat, on any non-finite score, or on a key mismatch.
  - No retry with other settings.
  - All outputs are reconciled against the expected roster; anything missing or invalid is recorded as failed.
  - A failed fold keeps its cells' rows, marked failed, and is never treated as `unassigned`.

## 5. Decoders [§4, §5]

| Decoder | Rule |
|---|---|
| argmax | Row maximum over the fold's identities; ties go to the earliest identity. No capacity. |
| greedy | Greedy capacity-constrained assignment over all finite entries (`include_nonpositive=True`). |
| optimal | Assignment that maximizes the summed native scores under the capacities. |
| native | SingleR and Seurat only: the tool's own label. |

- Slots ≥ cells in every fold except CY15 fold `17c2`, which has 16 cells and 15 slots. There, greedy and optimal leave one cell `unassigned`. It counts as wrong and lowers coverage.
- **Primary scale:** native scores, untransformed.
- **Descriptive sensitivity:** for LR and SU, greedy and optimal are also run on log(score + 1e-12). This is not part of the reporting rule.

## 6. Metrics [§6]

- **Pooling.** Metrics are computed per dataset, scorer and decoder (and seed for scANVI), pooled over folds. An `unassigned` cell is a false negative for its true label.
- **Reported metrics:**
  - fine and group correct counts;
  - accuracy, balanced accuracy (mean recall over the truth labels) and macro-F1 (a label never predicted has precision 0);
  - coverage;
  - the share of labelled cells given an identity present in their own embryo.
- **Failed folds.** If any fold of a scorer failed on a dataset, that dataset's metrics are NA in the primary tables. Coverage is the exception and is always reported over all expected cells. Metrics over the successful folds are shown separately, with their number.
- **Per-embryo** fine and group correct counts.
- **Paired switches per cell, optimal vs argmax:** both right, corrected, harmed, both wrong (same label), both wrong (changed). The same is reported for greedy vs optimal.
- **Embryo bootstrap (descriptive).** The 95% percentile interval of the dataset-level accuracy difference, optimal − argmax:
  - embryos are resampled with replacement, and paired counts are summed with multiplicity;
  - 2,000 resamples, seed 20261219;
  - the same is done for greedy vs optimal.

## 7. Reporting rule (frozen) [§7]

The rule applies to SR and SU only, each separately, comparing optimal with argmax on the same score matrix. It uses the correct counts of section 6, so an `unassigned` cell counts as not correct.

For each Cole–Yanai stage s ∈ {CY15, CY28, CY51}:

1. **Fine gain.** The sum over the stage's embryos of (fine correct under optimal − fine correct under argmax) is > 0.
2. **Embryo direction.** The number of embryos with a positive fine-correct difference is ≥ the number with a negative one.
3. **Group guardrail.** Group correct under optimal is ≥ group correct under argmax, summed over the stage.

A tool **passes** if conditions 1–3 hold on all three stages. A tool with any failed fold on a Cole–Yanai stage is **not evaluable**.

**Wording.**

- **Both tools pass.** The paper may state: "Adding the composition constraint improved agreement with the published annotation for both SingleR and Seurat on all three Cole-Yanai stages, without reducing agreement at the group level."
- **Otherwise.** The paper states the result as mixed. It names each failed condition (tool, stage, condition) or each tool that was not evaluable, and reports all numbers. It does not claim a consistent improvement.

**Fixed scope.**

- LR, CH_S, CH_L, PC, NN, SCANVI and T16 are descriptive and cannot change the outcome.
- **No rescue:** after the formal run, no change of score transformation, decoder, parameters, stages or tools may be used to revisit the outcome.

## 8. Robustness (descriptive) [§8]

Robustness is reported for LR, CH_L, PC, NN, SR and SU, on all four datasets.

**Frozen scores.** Each perturbation reuses the unperturbed fold's scores for the remaining cells, so only the decoder input changes. Seurat's and CH_L's scores depend on the query set; that effect is omitted, which is stated as a limitation.

**Ledger.** One perturbation ledger is built before any scoring, from cells, identity sets and capacities only. Every scorer uses the same rows.

| Code | Perturbation | Replicates |
|---|---|---|
| DEL1, DEL2 | Delete 1 or 2 held-out cells, without replacement; capacities unchanged | 20 per fold per k |
| DELID | Delete all held-out cells of one truth label present in the embryo | one per label |
| MOVE | Move one slot from a donor identity (capacity ≥ 1) to another identity; a donor left at 0 is dropped from the constrained decoders' input | 20 per fold |
| PLUS | Add one slot to a random identity | 20 per fold |

**Draws.** `numpy.random.default_rng(20261219)`, in fixed order: dataset, fold, perturbation, replicate.

Capacities are never reduced for deleted cells, and argmax always keeps every original identity column.

**Reported per row:**

- agreement with the original optimal and with argmax on the surviving cells;
- correct counts, corrected and harmed cells;
- placements on identities absent from the surviving truth labels (`unassigned` cells excluded);
- coverage changes.

## 9. Per-dataset table [§9]

- **Rows:** scorer × decoder, including native.
- **Columns:**
  - counts of cells, fine cells, group cells and successful folds;
  - fine and group correct;
  - accuracy, balanced accuracy, macro-F1 and coverage;
  - the bootstrap interval.
- **Imported context rows.** The submitted configuration (T16 only), baseline B0 and the revised stage 1 are imported from the stage-1 benchmark outputs without refitting.
- **Stage-2 outputs.** These are not scored, because their fine identities have no truth labels.

## 10. Code constraint [§10.1]

`greedy_assign` gains a keyword `include_nonpositive` (default `False`). With the default, behaviour is byte-for-byte unchanged. No other library change.

## 11. Amendment 1 (frozen before the formal run)

- SingleR and Seurat run inside a Docker image pinned by base-image digest:
  - platform `linux/arm64`;
  - R packages from a dated Posit Package Manager snapshot, captured in `renv.lock`;
  - no network access at run time.
- The run manifest records:
  - the Dockerfile hash, base digest, platform and image ID;
  - the image archive hash and the `renv.lock` hash;
  - `sessionInfo()`.
- The Methods name the exact SingleR and Seurat versions.
- No change to the scorer calls, to section 7 or to any other rule.

## 12. Interpretation [§13]

- Section 7 alone decides what the paper may say about the constraint and the third-party tools. Everything else is descriptive, and is labelled post hoc where it touches stage-1 benchmark outputs already seen.
- The paper says "agreement with the published annotation", never "correct identity". (Added note: where Tintori is included, the manuscript says "reference annotation", because of the constructed MS and C daughter labels.)
- Robustness results describe when the constraint helps or harms; they do not change section 7.
- *Ciona* is not part of this analysis; it has its own specification.
