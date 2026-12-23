# Contact-area-weighted sister-orientation test (scientific extract)

Scientific extract of the specification frozen on 2026-11-03 (v2.1). It forbids computing any of the scores below on real expression values before the formal run. It is translated from the original language.

- SHA-256 of the frozen specification: `7608791e48584d826d9d6cf44bb5e5146eddad0a27291e89ba461b3077f5cbb3`

This extract is not the frozen file. It keeps the scientific rules: question, decisions, units, references, geometry, L–R sets, the score, ties, methods, the flip group, the primary test, power and interpretation. It leaves out implementation instructions, test lists, local paths and the drafting record. Section numbers in brackets refer to the frozen specification.

- **Distance-kernel sensitivity grid.** A post hoc grid (Methods 2.5.4) used a separate specification, listed by digest in Supplementary File 1.
- **Manuscript.** Methods 2.5.4; Results 3.5; Table 6; Fig. 3D.

## 1. Background and blinding [§0]

- **Earlier tests.** Earlier sister-resolution tests used 0/1 contacts. A reference was usable only if it contacted exactly one of the two candidates, and decisions required unanimity among references.
- **Source of the idea.** Following Xie et al. (Cell 2025), communication strength = distance decay × ligand expression × receptor expression. Here the weight is the **membrane contact area** segmented by CShaper, not centre distance, because juxtacrine signals (Notch, Eph) need membrane contact.
- **Three changes:**
  1. continuous contact-area ratios instead of 0/1;
  2. all references are usable;
  3. evidence is summed rather than voted.
- **Blinding.** Until the formal run, nobody was to run any of these scores on Tintori or Cole–Yanai expression values or look at results. Tests used synthetic data. Headers, cell counts and geometry were allowed. The power table used synthetic numbers only.

## 2. Question [§1]

With reference identities known (annotated labels), does contact-area-weighted scoring with contact-type and ECM-type L–R pairs resolve the orientation of a sister pair (which of two cells is X and which is Y) better than chance?

The Cole–Yanai labels are cluster annotations, and the Tintori MS/C labels are constructed from `F19F10.1`. Results are therefore described as "agreement with the annotated sister orientation", not accuracy.

## 3. Decisions, units, references [§2]

- **Data.** Tintori 16-cell (log1p RPKM; fine identities exclude the four AB groups) and Cole–Yanai 15/28/51 (log1p CPM; `label_kind = fine`), used untransformed. There are 8, 7, 12 and 25 fine identities, 45 in the union.
- **Sister pair.** Two fine identities X < Y in one dataset whose names are equal after dropping the last character, with different last characters. D and P4 are not a pair under this naming rule but serve as references.
- **Decision.** (dataset, embryo, X, Y), where the embryo has exactly one cell of X (c1) and one of Y (c2).
  - Counts: T16 13, CY15 10, CY28 17, CY51 29, a total of **69 decisions** from 22 embryos.
  - In CY51, five embryo × pair cases are excluded because one side has 2 cells: 48c ABalapa/ABalapp, 48c ABalppa/ABalppp, 48c MSaaa/MSaap, 51c Cpa/Cpp and 55c Caa/Cap.
- **Unit.** Decisions are pooled across datasets by sister-pair name. That gives **20 units**, with n_u = 10, 6, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 1.
- **References.** All fine-labelled cells in the same embryo other than c1 and c2, including duplicates, D, P4, P3, and sisters that do not form a decision. AB-group and equivalence-group cells are excluded, because their geometry is undefined.

## 4. Geometry [§3]

- **Source.** All 17 CShaper embryos (Sample04–20). The geometry is independent of expression.
- **Directed contact-area ratio (primary).**
  - Contact frames and surface frames are aligned by row position.
  - Missing or non-finite contact areas count as 0.
  - For ordered identities i → j, in embryo e with frames T_e where both surfaces are finite, and |T_e| ≥ 2:

    f_e = mean over t ∈ T_e of A_t(i, j) / S_t(j).

    The denominator is the **receiver's** surface.
  - a(i → j) = the mean of f_e over qualifying embryos if at least 9 qualify, else 0.
  - a is directed. The self-contact a(i → i) is never used.
- **0/1 contacts** (decomposition only). The frame-level majority contact tables. A pair absent from a table is unlabelled, not a non-contact.
  - A reference identity v is **exclusive** for (X, Y) if (v, X) and (v, Y) are both labelled, one 1 and one 0.
  - Exclusivity depends on the identity, so it is re-judged after relabelling.
- **Centre distance and diameter** (secondary S2 only).
  - Nuclear coordinates are converted with x, y = 0.09 µm per pixel (empirical; a geometric consistency check estimated 0.086) and z = 0.42 µm per slice. The source paper gives 0.42 or 0.43 µm depending on the microscope and does not say which embryo used which, so 0.42 is used throughout.
  - d(i, j) = the mean Euclidean distance over time points where both nuclei appear (at least 2), averaged over at least 9 embryos; otherwise missing.
  - D_s = the mean over identity × embryo of 0.25·(6V̄/π)^(1/3) µm, with V̄ the mean voxel count.
  - Secreted weight: b(i, j) = 2^(−d/D_s), halving per mean cell diameter.

## 5. L–R sets [§4]

From the 280-row literature table, with all weights equal to 1:

| Set | Rule | Rows |
|---|---|---|
| P (primary) | annotation `Cell-Cell Contact` or `ECM-Receptor`, pathway not `Stress response` (removes 5 `hsp-1` rows) | 109 |
| Q (secondary S2) | annotation `Secreted Signaling`, pathway not `Insulin signaling` (43 rows removed), and (ligand, receptor) not in P | 98 |

`T19D12.6`–`casy-1` is listed twice, once as contact-type and once as secreted, and enters only P. Rows are filtered per dataset to genes present in the expression matrix. That leaves P = 109 in all four datasets; Q = 97 in Tintori (`svh-1` is absent) and 98 elsewhere.

## 6. Score [§5]

For decision (c1 = X, c2 = Y), with reference r of identity id(r) and n_r the number of references with that identity:

ΔR = E(c1, R) − E(c2, R), ΔL = E(c1, L) − E(c2, L)

Δ = Σ_r (1/n_r) Σ_(L,R)∈P [ E(r, L)·(a(id(r)→X) − a(id(r)→Y))·ΔR + E(r, R)·(a(X→id(r)) − a(Y→id(r)))·ΔL ]

- **The two terms.** The first term has the reference sending and the candidate receiving. The second has the candidate sending and the reference receiving.
- **Summation order.** References by cell id; L–R pairs by table row.
- **Tie rule.** M = Σ_r (1/n_r) Σ_(L,R) (|first term| + |second term|).
  - |Δ| ≤ 10⁻¹²·max(1, M) is a tie (0), as is the case where all geometry differences are 0.
  - Otherwise Δ > 0 is correct (+1) and Δ < 0 is wrong (−1).

| Method | Weight | References | Aggregation | Role |
|---|---|---|---|---|
| **D3** | contact-area ratio a | all | summed Δ | **primary** |
| D0 | 0/1 | exclusive | unanimous vote (the existing triangulation) | descriptive |
| D1 | 0/1 | exclusive | summed Δ | descriptive |
| D2 | a | exclusive | summed Δ | descriptive |
| S1 | as D3 | references identified by the stage-1 predictions | summed Δ | secondary |
| S2a | secreted b, set Q | all | summed Δ | secondary |
| S2b | Δ of D3 + Δ of S2a, unstandardized | all | summed Δ | secondary |
| S3 | as D3, reference expression centred | all | summed Δ | secondary |

- **S1.**
  - It uses the `assigned` column of the stage-1 benchmark predictions for the revised stage 1. The input file is pinned by SHA-256 `09656341a5eaabfb8877bcf8d0605cc064d21787f619a942aff83ada17088159`. (Note added to this extract: this file is the output of the stage-1 run made before the later alias correction.)
  - Decisions and c1, c2 are unchanged.
  - References predicted as X or Y, as a group label, or unassigned are excluded.
  - References predicted as a fine identity that is absent from their embryo are included.
- **S3.** For each gene, the centre is the mean over identities of the within-identity mean of the references.

## 7. Primary test [§6]

- **Statistic.**
  - For each unit, C_u correct and W_u wrong decisions (ties not counted); s_u = (C_u − W_u)/n_u; T = Σ_u s_u, so units are weighted equally.
  - It is computed exactly as the integer T_int = Σ_u 2520·(C_u − W_u)/n_u.
- **Flip group.**
  - It swaps **leaf sisters only**. There are 21 sister pairs by name: the 20 units, plus ABalppa/ABalppp, which forms no decision but serves as a reference. One bit per pair, in (X, Y) order, gives G = {0, 1}²¹ with |G| = 2,097,152.
  - A set bit swaps the annotated labels X and Y in **all datasets and embryos**. Physical cells keep their ids and expression, and the geometry is read by identity name.
  - Decisions are unchanged: c1 is always the cell currently labelled X, and correctness follows the swapped labels.
  - n_r counts physical cells, and n_u is unchanged.
  - For S1, the same swap is applied to the predicted labels, so a reference follows the pair of its predicted identity. This approximates rerunning stage 1 on swapped labels; exact equality is not claimed, because exact ties may resolve differently.
- **Why leaf sisters only.** A whole-subtree flip group (used in earlier tests) also swaps cousins, which tests a broader null. Only sister orientation is asked here.
- **Why synchronized.** The sister difference of a pair is the same biological fact in every stage and embryo. Flipping separately would treat one unit as several.
- **p-value.** p = #{g ∈ G : T_int(g) ≥ T_int(identity)}/|G|, with the identity counted, one-sided, **α = 0.05**.
  - D3 is the only primary test; there is no multiplicity adjustment.
  - D1, D2, S1, S2a, S2b and S3 are enumerated exactly and are descriptive only.
  - D0 is reported as observed values only.

## 8. Power (synthetic, computed before the run) [§6.4]

**Model.**

- Each decision is correct with probability q, with no ties.
- Within a unit, all decisions share one outcome with probability ρ; otherwise they are independent. The n_u are the real ones.
- The null is approximated by sign flips of s_u.
- One-sided α = 0.05; 2,000 simulations and 4,000 flips per grid setting; seed 20261103.

| q | ρ = 0 | ρ = 0.5 | ρ = 1 |
|---|---|---|---|
| 0.5 | 0.05 | 0.04 | 0.02 |
| 0.6 | 0.43 | 0.28 | 0.14 |
| 0.7 | 0.89 | 0.71 | 0.43 |
| 0.8 | 1.00 | 0.95 | 0.80 |
| 0.9 | 1.00 | 1.00 | 0.99 |

- **Optimistic.** Real data have ties, which lower power. The sign-flip null also ignores that the real null moves references.
- **No gate.** The table only shows what effect size is detectable under this model. It is neither a confidence interval nor an exclusion bound. The run proceeds, and a null result is reported, whatever the power.

## 9. Interpretation [§11]

| Result | Reading |
|---|---|
| D3 p ≤ 0.05 | With annotated references, contact-area-weighted contact/ECM L–R scoring resolves sister orientation better than chance (agreement with the annotation). S1 is descriptive only: if annotated references pass and predicted references do not, this is consistent with stage-1 errors weakening stage 2 but does not prove that they are a sufficient cause. |
| D3 p > 0.05 | Not detected in this structure of 69 decisions and 20 units. The power table does not give an exclusion interval for the true effect. Reported as a null result with the earlier tests. |
| T_int(identity) < 0 | Descriptive only. There is no re-test in the other direction. |

- **No switching.** Whatever the outcome, the primary method, coefficients and L–R set are not changed on the basis of D0–D2, S1–S3 or per-dataset results.
- **Stated limitations:**
  - mRNA readout, while many early signals are translationally regulated (for example GLP-1);
  - geometry from other embryos, as identity-level averages;
  - annotation-based labels;
  - few decisions and units;
  - an empirical xy scale in S2;
  - unstandardized addition in S2b.
