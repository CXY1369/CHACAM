# Contact-information tests of L–R candidates (scientific extract)

Scientific extract of the specification v3 (2026-10-29). Its section 4 describes the analysis as fixed before the results were seen, and it states that no association between expression and contact had been computed while it was drafted and reviewed. The run manifest records its SHA-256. It is translated from the original language.

- SHA-256 of the specification, as recorded by the run: `5cd057ef8932a654338960d59f2a77d4be81552718fe1837c17ce10f0290dd85`

This extract is not the original file. It keeps the scientific rules: question, data, candidate tiers, selection, scoring, hold-out, the null, the primary endpoint, multiplicity, interpretation and descriptive outputs. It leaves out implementation instructions, test lists, local paths and the drafting record. Section numbers in brackets refer to the original specification.

- **Frame-level follow-up (note added to this extract).** It used the same statistics on the frame-level contact table, under a separate specification. That specification is listed by digest in Supplementary File 1.
- **Manuscript.** Methods 2.5.2; Results 3.5; Table 6; Fig. 3C.

## 1. Background and prior exposure [§0]

- **Previous result.** The masked-pair benchmark gave a triangulation result indistinguishable from chance on Cole–Yanai (p = 0.623), and 4/8 on Tintori, with about 280 literature L–R pairs.
- **Hypothesis under test.** The literature pairs are a small part of real signalling. Many brief, low-concentration interactions might be missed.
- **Question.** At the identity level, does L–R scoring predict which identities are in contact beyond what lineage structure explains apart from sister orientation (a/p, l/r)? The candidate pool is expanded from the literature pairs, to all recombinations of known signalling genes, to all pairs of highly variable genes.
- **Why orientation.** Sisters are at the same lineage distance from every external reference and differ only in orientation, so triangulation can use only orientation information. That is what this test measures.
- **Traps addressed:**
  1. **Contact and lineage are entangled.** The null is therefore not AUROC = 0.5. It is a permutation that keeps lineage structure and swaps only sister orientation (section 6).
  2. **Leaving out an embryo is not enough.** The contact table is defined at the identity level and is the same in every embryo. Hold-out is therefore by contact pair (section 4).
- **Prior exposure.**
  - Only structural counts had been computed: identities, known contact pairs, flippable lineage nodes, duplicate L–R rows, training sizes after hold-out.
  - The literature pairs had been seen only as triangulation decisions in the masked-pair benchmark. No contact AUROC had been computed.
  - Tiers b and c had never been examined with contacts.
  - Both datasets had been used before, so the conclusions are **exploratory**.

## 2. Data [§2]

- **Datasets.** Tintori 16-cell (log1p RPKM) and Cole–Yanai 15-, 28- and 51-cell stages (log1p CPM). The L–R table is loaded as in the masked-pair benchmark, dropping rows whose genes are absent from the expression matrix.
- **Identity-level expression.** Fine identities only. Each identity's expression is the arithmetic mean over all cells of that identity in all embryos of the stage; duplicate cells count once each. No transform.
  - This is a denoising diagnostic on identity means, not a general ceiling for single-cell triangulation. Signals that are transient, present in only some cells, or opposed so that they cancel in the mean are not visible here and may still exist in single cells. A negative result says only that the identity means carry no detectable information.
- **Unit of evaluation.** An identity pair (i, j), i ≠ j, with a known contact value (0 or 1) in the stage's contact table. CShaper levels 1–3 are treated as unknown. (Added note: the Tintori table also keeps two pairs, MSa–ABala and Ca–ABara, set to 0 on the evidence of a single embryo; Methods 2.1.)

| Stage | Fine identities | Known pairs | Contact = 1 | Flippable nodes |
|---|---:|---:|---:|---:|
| Tintori 16 | 8 | 21 | 9 | 3 |
| Cole–Yanai 15 | 7 | 19 | 5 | 4 |
| Cole–Yanai 28 | 12 | 53 | 11 | 8 |
| Cole–Yanai 51 | 25 | 162 | 25 | 20 |
| Total | | 255 | 50 | |

After hold-out (section 4), the minimum number of contacts and the minimum number of non-contacts in a training set are 2 and 3 for Tintori, 1 and 5 for Cole–Yanai 15, 6 and 25 for Cole–Yanai 28, and 16 and 101 for Cole–Yanai 51. (Added note: each minimum is taken separately over hold-outs; in no stage do the two occur in the same training set.)

## 3. Candidate tiers [§3.1]

All candidates are unordered gene pairs {g, h}, deduplicated by (min, max), keeping the first row.

| Tier | Definition | Size |
|---|---|---:|
| a | literature L–R pairs after deduplication | Tintori 276, Cole–Yanai 278 |
| b | all ligand genes × all receptor genes, as unordered pairs; {g, g} kept for genes with both roles | Tintori 13,390, Cole–Yanai 13,722 |
| c | all pairs g < h within H, united with tier b | about 2.4 million |

- **Ligand and receptor sets** are taken from the rows before deduplication.
- **H** is defined per stage, without reading the contact table. It is the 2,000 genes with the largest variance across fine-identity means (zero variance excluded; ties broken by gene name), plus all literature genes. Permutations reorder rows only, so H is computed once per stage.
- **Self-pairs.** Tier c contains no self-pairs other than those in tier b, so a ⊆ b ⊆ c.
- **Candidate order**, used for ties: tier a in file order; tiers b and c lexicographic.

## 4. Selection, scoring and hold-out [§3.2–§3.4]

- **Selection statistic.** E is the identity × gene mean expression. A₁ and A₀ are the symmetric adjacency matrices of the training pairs with contact 1 and 0, with n₁ and n₀ pairs. Then

  effect(g, h) = [Eᵀ(A₁/n₁ − A₀/n₀)E]₍g,h₎.

  This equals `train_topk` with each identity treated as one cell. If n₁ = 0 or n₀ = 0, the selection is empty and all scores are 0.
- **Selection rule.** Keep candidates with effect > 0. Sort by (−effect, candidate order) and take the top Kmax = 1,000. K = 10, 50 and 200 are prefixes. A tie at the threshold is filled in candidate order.
- **Score** (`score_pairs`, direction both): s(i, j) = Σ over selected pairs (g, h) of (E_ig·E_jh + E_jg·E_ih). An empty selection scores 0.
- **Hold-out by contact pair.** For each evaluated pair (i, j), training uses all known pairs of the stage with **neither endpoint equal to i or j**. Every evaluated pair has its own selection. Training and evaluation stay within one stage. Sisters are not additionally excluded: sister contacts are lineage information, which the null removes.
- **AUROC.** Per stage, Mann–Whitney U/(n₁n₀), with ties counted as 0.5.
- **Stratified AUROC (primary statistic).** ΣU over the four stages / Σ n₁n₀. The weights are 108, 70, 462 and 3,425, so CY51 carries about 84%.

## 5. Primary endpoint and multiplicity [§4.1–§4.2]

- **The six tests.** Three tiers × K ∈ {50, 1000}. The statistic is the stratified AUROC; p comes from the sister-orientation permutation.
- **Multiplicity.** Holm step-down (not Hochberg) over the six p-values. A test **passes** if its Holm-adjusted p ≤ 0.05, one-sided.
- **Why these K.** K = 50 matches the earlier settings. K = 1000 represents the hypothesis that many weak signals act together. K = 10 and K = 200 are descriptive only.
- **Resolution.** With B = 999 the minimum p is 0.001, below Holm's first threshold of 0.05/6.
- **Literature tier at K = 1000.** Tier a then equals all literature pairs with effect > 0. This is expected.

## 6. Sister-orientation permutation (null) [§4.3]

**Null hypothesis.** The joint distribution of (expression, contact) is invariant under identity relabellings that keep lineage topology and founder identities and swap only sister orientation (a/p, l/r).

**Lineage tree.** It follows *C. elegans* nomenclature: AB and P1 from P0; EMS and P2 from P1; MS and E from EMS; C and P3 from P2; D and P4 from P3. For descendants of AB, MS, E, C and D, the parent is the name without its last character.

**Flippable node.** A node is flippable when all of these hold:

- it has exactly two children;
- their names differ only in the last character;
- swapping that character maps one subtree's fine identities exactly onto the other's.

**Permutation.**

- Each flippable node is selected independently with probability 1/2.
- For each original name f, and for each selected ancestor N of f, character len(N)+1 of f is replaced by the other child letter of N. The letters come from that node's own children: l/r under ABa, a/p under MSa.
- Ancestry is judged on original names, so this is one simultaneous rewrite. It is uniform sampling on the flip subgroup.

**What the group is.** It is the sister-orientation flip subgroup, not the full group of lineage-distance-preserving permutations:

| Stage | Flip subgroup | All distance-preserving permutations |
|---|---:|---:|
| Tintori 16 | 8 | 128 |
| Cole–Yanai 15 | 16 | 16 |
| Cole–Yanai 28 | 256 | 1,024 |
| Cole–Yanai 51 | 2²⁰ | 2²⁰ |

The extra permutations swap founder identities (MS↔E, D↔P4), whose expression differences are real lineage information. They are deliberately excluded.

**Application.** π relabels the rows of the mean-expression matrix; the contact table is fixed. The whole hold-out, selection and scoring procedure is rerun. Each stage draws its permutation independently.

**Draws and p-value.**

- B = 999, with `numpy.random.default_rng(20261029)`.
- Order: permutation index 0–998; within an index, Tintori 16, CY15, CY28, CY51; within a stage, nodes from deepest to shallowest, then by name. One `rng.integers(0, 2)` per node.
- p = (1 + #{permuted statistic ≥ observed}) / (B + 1). Each p-value is reported with its permutation count.
- All tiers and both K use the same permutations.

**Reading.** Gene pairs that encode only lineage topology and founder identity have the same predictive power before and after permutation. Only orientation information can exceed the null. The null mean is reported as the AUROC achievable without orientation information.

## 7. Interpretation (first matching row) [§4.4]

| Result | Meaning | Next step |
|---|---|---|
| Tier b or c passes at either K | Expanded candidates carry orientation-specific contact information in identity means | Single-cell masked-pair triangulation with the passing (tier, K), exploratory; the report names every passing combination, and if there are several the next specification chooses before any single-cell result is seen; prepare confirmation data |
| b and c all fail; a passes at K = 50 | Literature pairs carry information at the earlier settings; the earlier failure lies at the single-cell level or in the rule | Two-reference triangulation |
| b and c all fail; a passes only at K = 1000 | Literature pairs carry information only when more than 50 accumulate; the earlier failure at K = 50 cannot then be attributed to the single-cell level or to the rule | Single-cell triangulation with tier a, K = 1000 |
| All fail | No detectable orientation-specific contact information in identity means in these data; transient or heterogeneous single-cell signals are not excluded | Recompute the contact table, or check at the single-cell level; otherwise report a null result |

"Orientation" here means the whole flip subgroup, including shallow nodes such as ABa (exchange of the ABal and ABar branches), not only the last division.

Selected pairs are only candidates that predict contact. They are not established L–R interactions.

## 8. Descriptive outputs, which do not change section 5 [§4.5–§4.7]

1. **Per-stage AUROC and per-stage p.**
   - Where the flip subgroup G is no larger than B (Tintori 16, CY15, CY28), all elements are enumerated, including the identity, and the exact p = #{g: T(g) ≥ T(identity)}/|G|. For Tintori, |G| = 8, so the minimum is 1/8.
   - CY51 uses the 999 permutations.
2. **Stratified AUROC and p at K = 10 and 200.**
3. **Transcriptome-similarity baseline.** The Pearson correlation of two identities' mean expression over H, with the same permutations.
4. **Sister triplets.**
   - A triplet is a reference r with sisters X and Y whose contacts with r differ, with both pairs known. 19 exist (4 + 2 + 7 + 6).
   - The higher-scoring sister is called the contact.
   - The number correct is reported per tier and K.
5. **Top pairs of tier c.** The 30 tier-c pairs selected most often at K = 50 and K = 1000.
6. **Power.** No analytic power formula exists. The null mean and SD are reported for each tier and K.
7. **Confirmation.** A pass in row 1 of section 7 would need unseen single-cell data, pre-specified separately.
