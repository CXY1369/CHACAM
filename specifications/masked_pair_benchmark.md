# Masked-pair (pseudo-ambiguity) benchmark (reconstruction)

This document is a **reconstruction**, prepared retrospectively. Its run recorded no specification digest, so it cannot be published as an extract of a digest-verified frozen file.

**Sources:**

- an archived copy of the original specification (v3, dated 2026-10-28), recovered from the authors' document archive of 2026-11-01;
- the analysis code `examples/c_elegans/pseudo_ambiguity.py`;
- the archived run report and code check of the same date;
- Methods 2.5.1.

**About the archived copy:**

- SHA-256, computed retrospectively: `2541b92237607b01a876ffda9ac0de557353b3a5c9112e12e4072d6895aaaa45`.
- This digest was not recorded at run time. It identifies the archived bytes; it does not establish when the rules were fixed.
- File and commit times: the archived copy carries a modification time of 2026-10-28 16:12, and the benchmark script was committed the same day at 16:46 (`b0ef781`). File times can be changed, and a commit does not date the first run, so these times are not proof.
- The archived copy states that its rules were fixed before any Cole–Yanai result was seen. That statement is the authors' own record; it cannot be verified independently.

**Scope.** The reconstruction keeps the scientific rules: data, sister pairs, decisions, references, selection, the primary endpoint, interpretation and descriptive outputs. It leaves out the data-conversion procedure, test lists and the drafting record. Section numbers in brackets refer to the archived copy.

**Manuscript.** Methods 2.5.1; Results 3.5; Table 6; Fig. 3A–B; Tables S11–S13.

## 1. Background [§0]

- **The claim being tested.** Triangulation (reference-cell contacts plus L–R scoring) can separate sisters that expression alone cannot. Real AB ambiguity groups have no fine truth, so the claim had not been tested on real data.
- **The benchmark.** Two **known** sister fine identities are merged into one group in all cells, training and held-out, and triangulation is asked to separate them.
- **Prior exposure.** A Tintori prototype, with all reference identities correct, resolved 4 of 8 decisions correctly. Eight alternative CCI settings gave between 4/8 and 6/8. Cole–Yanai data were added to increase the number of decisions.
- **Timing, as stated in the archived copy.** All rules were fixed before anyone saw a Cole–Yanai result. Decisions had been counted from labels and the contact table only, and triangulation had not been run on Cole–Yanai expression. That expression had been used to check the data conversion, by comparing cells with their labels.

## 2. Data, pairs and decisions [§3]

- **Datasets.**
  - Tintori 16-cell: fine identities exclude the four AB groups.
  - Cole–Yanai 15/28/51: `label_kind = fine`; equivalence groups are never candidates or references.
  - Each dataset is run leave-one-embryo-out.
  - Five early Cole–Yanai embryos (4c3, 4c5, 7c1, 8c1 and 8c2) were excluded before the benchmark by a transcript-total check (ratio outside [0.95, 1.06]); none belongs to the three stages used.
  - Contact values: 1 if the pair reaches the highest CShaper level (all 17 embryos), 0 if both identities occur in CShaper and the pair is absent from all levels. Intermediate levels are unknown and are not used. Pairs involving an identity that CShaper does not contain are omitted. (Added note: the Tintori table also keeps two pairs, MSa–ABala and Ca–ABara, set to 0 on the evidence of a single embryo; Methods 2.1.)
- **Sister pair.** Two fine labels differing only in the last character, which is a/p or l/r. The pseudo-group name is "X+Y".
- **Decision.** For each dataset, sister pair (X, Y) and held-out embryo e:
  1. **Evaluable** if e has exactly one cell labelled X and one labelled Y. Otherwise the row is `no_bucket` and enters no proportion.
  2. **Merge** X and Y into the pseudo-group in **all** cells of the dataset. Truth is used only at step 6.
  3. **References.** Fine labels R ≠ X, Y with (R, X) and (R, Y) both recorded in the contact table with different values, and exactly one cell labelled R in e. If there is none, the decision is `unresolved_no_reference` and stays in the coverage denominator.
  4. **Selection.** `train_topk` on the training embryos with merged labels, `transform = none`, `top_k = 50`. Only pairs with effect > 0 are kept; if fewer than 50, all are kept. Group names are the dataset's groups plus the pseudo-group. The selection is made separately for each held-out embryo and sister pair, because the merged labels differ.
  5. **Triangulation.** `triangulate` on e's merged labels, direction both.
  6. **Scoring.** For a resolved decision, correct = 1 if both cells receive their annotated identities, else 0. Other statuses are not scored.
  7. **Swap control.** X and Y are exchanged in the contact table passed to triangulation; the selected pairs are reused. The control must reproduce every status and unresolved reason and give the complementary outcome for every resolved decision. Any mismatch stops the run. This is a code check, not a null.

## 3. Primary endpoint (as described in the archived copy) [§4]

1. **Embryo-level sign test.**
   - Data: the Cole–Yanai 15-, 28- and 51-cell stages pooled; oracle mode (the merged pair and all reference identities are taken from the annotation; only the orientation of the merged pair is withheld from the prediction); resolved decisions only.
   - For each embryo, a_e = correct_e / resolved_e. a_e > 0.5 is a win and a_e < 0.5 a loss. a_e = 0.5 is a tie; ties and embryos with no resolved decision are excluded.
   - Test: one-sided exact binomial, wins ~ Binomial(wins + losses, 0.5), α = 0.05.
   - Why: decisions within an embryo share training embryos and the selected pairs, so the embryo is the unit. (Added note: this is the archived rationale. By the selection rule in section 2, decisions for different sister pairs share training embryos but not the selected pairs.)
   - Stated limitation: leave-one-embryo-out folds still share most training embryos, so treating embryos as independent is approximate and the p-value may be optimistic.
2. **Interpretation from the primary endpoint only.**
   - p < 0.05: triangulation signal exceeds chance on these data.
   - p ≥ 0.05: the signal is indistinguishable from chance. Coverage and descriptive intervals are reported, and the method is not called ineffective.
   - Per-stage results, decision-level tests and the swap control cannot replace or overturn the primary endpoint.
3. **Descriptive outputs.**
   - coverage (resolved / evaluable);
   - per-stage agreement;
   - the decision-level one-sided binomial p and Clopper–Pearson interval, which assume independence;
   - per-embryo results.
4. **Tintori** is exploratory, because the prototype had been seen.
5. **Fixed choices:**
   - The CCI setting is the submitted one (`train_topk`, `top_k = 50`, direction both, `transform = none`). No other setting is reported as part of this analysis.
   - No minimum number of pairs. No usable pairs gives `unresolved_no_lr`.
   - The denominator for agreement and a_e is the number of resolved decisions. Ties, reference conflicts and missing references are not scored as 0.5.
   - All sister pairs from the naming rule are used.
6. **Power (described in the archived copy as computed before the results).** 14 embryos had at least one decision with a reference. With 14 untied embryos, at least 11 wins are needed (P = 0.029; 10 wins give 0.090). At 75% per-decision agreement, the probability of detection was:
   - 0.72 (all decisions resolved) or 0.58 (75% resolved), if decisions within an embryo are independent;
   - 0.52 (all embryos contribute) or 0.37 (75% contribute), if they are fully correlated.

   These are illustrations of scale. They are not power estimates and not bounds. So p ≥ 0.05 is not evidence of no signal.

## 4. Later events

- **A code correction after the run.** Two issues were found and corrected after the first run: a cell-count exception in the data converter was too broad, and a decision with neither a reference nor a selected pair did not have a defined unresolved reason; the correction reports the missing reference first. The conversion and the benchmark were then rerun. All 18 CSV files compared (converted inputs and benchmark outputs) were byte-identical before and after the correction.
- **Post hoc sensitivity analyses** (Methods 2.5.1; Tables S12–S13): K from 10 to all positive-effect pairs, and the L–R list restricted to the Armingol et al. rows or to the added rows. These analyses were designed after the result was known and are not part of the original analysis. They used the later 281-row L–R table.
- **Provenance gaps, stated in Supplementary File 1.**
  - The outputs record no execution commit. The run report names `9143fcc` for the rerun after the correction.
  - For the Tintori run, which had no input manifest, the L–R table was inferred from the archived input snapshot.
