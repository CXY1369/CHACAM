# Composition constraint on *Ciona* embryos with dissection labels (scientific extract)

Scientific extract of the specification frozen on 2026-12-20, before any *Ciona* expression value was read, and of its two amendments, each frozen on 2026-12-20 before the formal run.

- SHA-256 of the frozen specification: `03c187b65ecf7a054f658cd2b245801cbc80357de6bae21329d3289eb6fce0fe`
- SHA-256 of the frozen amendment 1: `7e2a71d4bdd58f1880520eab0df626cd5b08be1b609bd6bfb9f9cdce7f9ba10b`
- SHA-256 of the frozen amendment 2: `877a96b93f2e2bedad0cf4f98237332b2cb4291064a893d9176f80c43b190e01`

This extract is not the frozen file. It keeps the scientific rules: questions, data, intake, scorers, decoders, metrics, tie analysis, the reporting rule with its sentence templates, robustness, blinding, amendments and void attempts. It leaves out implementation instructions, test lists, local paths and the drafting record. Section numbers in brackets refer to the frozen specification. Manuscript: Methods 2.7; Results 3.6; Table 7; Fig. 4.

## 1. Background and blinding [§0]

- **The *C. elegans* result.** Optimal assignment had higher accuracy than argmax for all seven scorers on the three Cole–Yanai stages, and both SingleR and Seurat passed the pre-specified rule (separate specification).
- **The tie problem.** A post hoc check found that Seurat's pass on the 15-cell stage held in only 340 of 500 random orderings of its frozen score matrices. This specification therefore fixes tie handling in advance.
- **The label limitation.** The *C. elegans* labels were inferred from expression. Here, Ilsley et al. 2020 (ArrayExpress E-MTAB-6117) identified each of the eight right-half blastomeres of 16-cell *Ciona* embryos under the microscope before lysis.
  - The labels were therefore ascertained before, and without, expression measurement. This is a statement about how they were obtained, not a proof that they are error-free.
  - Each embryo has exactly one cell of each identity.
- **What it can show.** On four embryos, descriptively, whether optimal assignment agrees with the dissection labels more often than argmax on the same scores.
- **What it cannot show.**
  - It cannot give a confirmatory test. The leave-one-embryo-out fits share training embryos, and with four non-zero differences the sign-symmetry fraction cannot fall below 1/16.
  - It cannot show generality beyond two species.
- **Prior exposure.** No *Ciona* expression value had been read. Prior knowledge was limited to:
  - the metadata;
  - the paper's Abstract, Methods, Data availability statement and Fig. 1 legend. From these it was known that cells were more similar within than between embryos, that one embryo had fewer detected genes in some cells, and that each embryo was collected on a different day. No per-identity expression information had been seen.
- **Registration constraint.** Until the formal run, no person was to open, print or plot *Ciona* expression, or open the files that map opaque cell ids back to identities. The exceptions were:
  - the intake (section 3), which reported only checks and counts;
  - a label-permuted smoke run, which retained statuses, codes and runtimes only;
  - synthetic-data tests.

## 2. Questions [§1]

**Primary (governs the wording; section 7).** For SingleR (SR) and Seurat (SU), on the HiSeq counts: does optimal assignment agree with the dissection labels strictly more often than row argmax on the same score matrix, with at least as many embryos improving as worsening? And does this still hold under the conservative tie analysis (tie-robust)?

**Pre-registered, separate sentence.** The same question for CHACAM's L (CH_L).

**Descriptive.**

1. Every scorer and decoder on HiSeq.
2. The same on the MiSeq counts of the same libraries. This is a paired platform and depth sensitivity check, not a replicate.
3. Robustness.
4. scANVI as a diagnostic.
5. Tie diagnostics, the per-embryo table and the per-dataset table.

**Not asked.** Whether any scorer annotates *Ciona* well in general; whether the constraint helps when capacities are unknown; anything about stage 2.

## 3. Data and intake [§2]

- **Source.** E-MTAB-6117: `HiSeqCountData.tsv`, `MiSeqCountData.tsv`, the SDRF and the IDF, checked against SHA-256 values recorded at download.
  - Units: HTSeq raw gene counts on the KH genome and KH 2013 gene models.
  - Individual 5 is MiSeq-only and excluded by the authors; a MiSeq column for it is dropped, and a HiSeq column for it stops the intake.
- **Cells.** 4 embryos × 8 identities = 32 cells (A5.1, A5.2, a5.3, a5.4, B5.1, B5.2, b5.3, b5.4).
  - Label: `Factor Value[single cell identifier]`.
  - Platform is taken from the SDRF assay name and processed-file link.
- **Capacities.** 1 for every identity, derived from the training rows. Each held-out embryo has 8 cells and 8 slots, so the constrained decoders return a perfect matching. There are no group cells.
- **Column map.** Built from line 1 of each count file only.
  - Every column after the gene-id field must match exactly, and case-sensitively, an identifier of an SDRF row of the same platform. There are four kinds: `Source Name`, the platform's `Assay Name`, `Comment[ENA_RUN]`, and the submitted file name without its mate suffix. Amendment 1 added a fifth.
  - A field may match several kinds for the same source. A match to more than one source, two fields for one source, or an unmatched field stops the intake.
  - The map must be a bijection onto the 32 cells.
  - No positional or fuzzy matching.
- **Conversion.** Per platform, independently:
  1. **Validate** every row, including rows that are then removed: row width, a non-empty and unique id, and finite non-negative integer counts. **Remove** HTSeq counter rows (prefixed and legacy names) and spike-ins matching `^ERCC-\d{5}$`. Any other `__` or `ERCC` id stops the intake.
  2. **Require** a positive retained total for every cell.
  3. **Map** ids with characters outside `[A-Za-z0-9.-]` to safe `CIG-` ids.
  4. **Order and ids (tie neutralization).** For each embryo E1–E4, take its 8 cells in the canonical identity order. Permute them with one `numpy.random.default_rng(20261220)` stream, in E1–E4 order. Assign opaque ids C01–C32 in the shuffled order. Both platforms carry the same id for the same cell. Because a fold's identity order is first appearance in the training rows, it is random too.
  5. **Expression:** ln(1 + 10⁶ · count / library size), where library size is the sum over **retained** genes.
- **Report.** The intake report holds only hashes, the column map, pass/fail results, removed-row counts, the number of genes kept and the number of ids mapped; Amendment 2 added whether each file's ids are quoted. It holds no per-cell or per-gene statistic.

## 4. Scorers, decoders, folds [§3–§5]

- **Scorers.** As in the *C. elegans* specification, with these differences:
  - Python scorers: 20 training-fold markers per identity, z-scores clipped at ±10, τ = 1, no gene excluded. Each training fold has 3 cells per identity.
  - SR and SU: the unchanged R script in the same pinned Docker image, on the stored log expression. Seurat's rule with n_ref = 24 and n_q = 8 gives d = 7, k.anchor = 5, k.score = 7, k.weight = min(50, U). U < 2 fails the fold, with no retry.
  - scANVI (diagnostic): the same settings, seeds 0–4, on the retained counts.
  - The same failure rule.
- **Decoders.** argmax, greedy (`include_nonpositive=True`), optimal, and native for SR and SU.
  - Native scores are primary.
  - The log(score + 10⁻¹²) arm for LR and SU is descriptive.
- **Datasets.** CI16H (HiSeq) is primary; CI16M (MiSeq) is descriptive.
- **Folds.** Leave one embryo out (4 folds), fitted on 24 training cells. The exceptions are the same: Seurat anchors, scANVI semi-supervision and the CH_L column softmax.

## 5. Metrics [§6.1–§6.3]

- **Counts.** Correct of 32, and per embryo correct of 8, with accuracy, balanced accuracy, macro-F1 and coverage.
- **Per-embryo differences.** d_e = correct under optimal − correct under argmax, and likewise optimal − greedy. Report d_1…d_4, their sum, n₊ and n₋.
- **Sign-symmetry reference fraction.** The share of the 2⁴ sign patterns whose sum is ≥ the observed sum.
  - It is descriptive only, reported with its attainable floor 2⁻ᵐ for m non-zero d_e.
  - It is not a calibrated p-value.
  - If any fold failed, the pooled values are NA.
- **Switches and confusions.** Switches per cell, and 8 × 8 confusions with sister pairs flagged.

## 6. Tie diagnostics [§6.4]

Ties are assessed for each dataset × scorer (× seed) × fold, on native scores. Two values x ≤ y are tied when y − x ≤ 10⁻¹² · max(1, |y|).

- **argmax range.** For each row, the set of columns tied with its maximum.
  - A_max counts rows whose set contains the truth.
  - A_min counts rows whose set is the truth alone.
- **optimal range.** Enumerate all 8! = 40,320 matchings and sum each with `math.fsum`. Keep those tied with the maximum, and record their number and the minimum and maximum correct count (O_min, O_max).
- **Assertion.** The registered counts lie within their ranges.
- **Worst-case vector.** d_e^worst = O_min,e − A_max,e. This is a conservative lower bound over all admissible tie resolutions. It does not show that any actual ordering attains it.

## 7. Reporting rule (frozen) [§7]

### 7.1 Outcome per scorer

The rule is computed on CI16H for SR, SU and CH_L separately, comparing optimal with argmax on the same native score matrix.

- **Notation.** A and O are the correct counts (of 32) in the registered order; n₊ = #{d_e > 0} and n₋ = #{d_e < 0}.
- **Outcome.** The first matching line wins:
  1. **not evaluable**: any CI16H native fold of this scorer failed or is missing;
  2. **worse**: O < A;
  3. **ceiling**: A = 32;
  4. **consistent**: O > A and n₊ ≥ n₋;
  5. **mixed**: O > A and n₊ < n₋;
  6. **no gain**: O = A < 32.
- **Tie robustness.** A_min, A_max, O_min and O_max are sums of per-fold extrema.
  - *consistent* is tie-robust if Σ d_e^worst > 0 and #{d_e^worst > 0} ≥ #{d_e^worst < 0};
  - *ceiling* is tie-robust if A_min = O_min = 32;
  - *no gain* is tie-robust if A_min = A_max = O_min = O_max;
  - for *worse* and *mixed*, no inference is drawn from the bounds.
- **Near ceiling.** A = 31 is flagged; the flag does not change the outcome.
- **Corrected and harmed.** Counts of cells that optimal corrected and harmed relative to argmax are reported, with corrected − harmed = O − A asserted.

### 7.2 Sentence templates

[tool] is SingleR, Seurat or, for CH_L, "CHACAM's own scores". For an evaluable tool, each sentence is followed by A, O, d_E1…d_E4, the corrected and harmed counts, the reference fraction with its floor, and the bound fields. For a tool that is not evaluable, the paper gives the failure reason and the observed d_e, with NA for pooled values.

| Outcome | Tie-robust | Sentence |
|---|---|---|
| consistent | yes | "For [tool], optimal assignment under the known composition agreed with the dissection labels more often than argmax (O vs A of 32), and at least as many embryos improved as worsened. Both criteria also held under a conservative analysis of tied scores." |
| consistent | no | "For [tool], optimal assignment matched more dissection labels than argmax in the registered order (O vs A of 32), and at least as many embryos improved as worsened. A conservative analysis of tied scores did not guarantee [the failed criterion: the total gain / the embryo direction / both]." The failed criterion is taken from the worst-case vector. A criterion that still holds there is never described as failed. |
| ceiling | yes | "For [tool], argmax already agreed with all 32 dissection labels, leaving the constraint nothing to correct." |
| ceiling | no | "For [tool], both decoders matched all 32 dissection labels in the registered order. A conservative analysis of tied scores did not guarantee perfect agreement for [argmax / optimal assignment / either decoder]." The decoder named is the one whose minimum is below 32. |
| no gain | yes / no | "For [tool], optimal assignment and argmax agreed with the same number of dissection labels (A = O = …)", plus corrected and harmed counts. If not tie-robust: "this equality was not guaranteed under a conservative analysis of tied scores." |
| mixed | — | "For [tool], in the registered order, optimal assignment agreed with more dissection labels in total (O vs A of 32), but fewer embryos improved than worsened." |
| worse | — | "For [tool], in the registered order, optimal assignment agreed with fewer dissection labels than argmax (O vs A of 32)." |
| not evaluable | — | "[Tool] could not be evaluated: [failure code and fold]." |

**Lead sentence for SR and SU.** The first matching line decides:

1. **SR or SU is worse or mixed.** "The composition constraint did not consistently improve agreement with the dissection labels." Then both per-tool sentences, including any failure reason.
2. **Both are not evaluable.** "Neither primary tool could be evaluated." Then both failure sentences.
3. **Exactly one is not evaluable.** The other tool's sentence, then the failure sentence.
4. **Both are consistent and tie-robust.** "On *Ciona* embryos whose blastomeres were identified at dissection, before expression was measured, optimal assignment under the known composition agreed with the dissection labels more often than argmax for both SingleR and Seurat (four embryos; descriptive)." Then both per-tool sentences.
5. **Otherwise.** No lead sentence; both per-tool sentences.

**The CH_L sentence** follows separately and never changes the lead line.

**In every case**, the paper reports all numbers and states:

- that the four embryos were collected on four days, so embryo and batch are confounded. (Added note: the MiSeq assay names in the archive carry four different dates. All four are distinct once the excluded individual 5 is set aside. The four collection days are taken from the source paper and were not checked separately.)
- that the sign-symmetry fraction is descriptive, with its floor.

**Fixed scope.**

- LR, CH_S, PC, NN, scANVI, CI16M, greedy, the log arm, the tie ranges and robustness are descriptive.
- **No rescue:** after the formal run, no change of normalization, filtering, platform, ordering, scorer, decoder or parameter may be used to revisit the outcome.

## 8. Robustness (descriptive) [§8]

Robustness uses frozen scores, on CI16H and CI16M, for LR, CH_L, PC, NN, SR and SU. The perturbations are enumerated exhaustively per fold:

| Code | Perturbation | Per fold |
|---|---|---|
| DEL1 | Delete one held-out cell | 8 |
| DEL2 | Delete two held-out cells | 28 |
| MOVE | Move identity i's slot to j (i ≠ j); i loses its slot and j has capacity 2 | 56 |
| PLUS | Give identity i a second slot | 8 |

That is 100 perturbations per fold. MOVE always forces at least one mismatch. Deletions leave the capacities unchanged. In MOVE, identity i is unavailable only to the perturbed optimal assignment; both comparators, the original optimal and the original argmax assignments, keep all identities.

## 9. Interpretation [§12]

- A comparison with outcome ceiling, no gain or not tie-robust is not presented as support for the constraint. This applies per comparison.
- **Stated limits:** four embryos collected on four days; one stage and eight identities; capacity 1 throughout; HTSeq counts as deposited.

## 10. Amendments and void attempts

**Amendment 1 (column labels).**

- **First intake attempt.** It stopped at the column map, because none of the header fields matched an SDRF identifier. Nothing was converted.
- **Diagnosis.** Line 1 only was read. The headers use depositor labels of the form `Em<n>_<identity>`, the same 32 in both files, with no embryo-5 column.
- **Change.** A fifth identifier kind is added: `Em` + `Factor Value[individual]` + `_` + `Factor Value[single cell identifier]`, matched exactly.
- **Unchanged:** all other intake rules, the order seed, the canonical cell order used before the shuffle, the output formats and the rule.

**Amendment 2 (quoted gene ids).**

- **Second intake attempt.** It passed its checks. Its report, column map and gene-id map were read; no expression-bearing file was opened. (Added note: the gene-id map holds identifiers only. The specification had listed the report and the column map, but not this file, for inspection. Reviewers of Amendment 2 later confirmed the diagnosis from the raw files' first column only.) The gene-id map showed that every id was wrapped in one pair of literal double quotes. As a result, 92 ERCC spike-in rows were kept as genes and counted in library sizes, which contradicts the frozen intake rule.
- **That conversion was declared void.** Its outputs were deleted without any expression-bearing file being opened.
- **Change.** The first field of each body row must be either unquoted (no double quote) or quoted with exactly one outer pair, in one mode per file. Exactly that pair is removed. Anything else stops the intake. The intake report also records whether each file's ids were quoted.
- **Unchanged:** the removal rules, the library size over retained genes, the column map, the cell order, the scorers, the decoders and the rule.
- **Valid intake.** (Added note: the third attempt, under both amendments, was the valid intake. It removed the 92 spike-in rows and kept 15,288 genes per platform.)
