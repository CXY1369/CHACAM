# Reference-specific contact probes (scientific extract)

Scientific extract of the protocol frozen on 2026-11-01 (v4) and of the primary-run specification frozen on the same day (v2), both fixed before any real statistic of the primary run was computed. It is translated from the original language.

- SHA-256 of the frozen protocol v4 (recorded by the primary run): `18c047094cfc60d56a40624fa7e25f96f59b98fd2402ed7f6efcbc14145a96bd`
- SHA-256 of the frozen primary-run specification v2: `38aec4f18abb528aaa995a6b1462f638e480720cbe655a0cb182882f7198070a`
- SHA-256 of the protocol v3 (recorded by the survey and calibration runs): `f04667903c3607d8d481bfaf619bfa6c891af5cf45dc6d41d3ac51825a2524bd`

This extract is not the frozen files. v4 differs from v3 only by additions: the selected variants, the computing-budget revisions and the calibration results. The three calibration notes corrected the implementation so that it matched v3 and revised the computing budget; they changed no registered seed, grid, variant or threshold. They are listed by digest in Supplementary File 1.

It keeps the scientific rules: evaluation units, probes, the variant grid, phantom calibration and variant selection, the primary test, multiplicity, stop rules, secondary statistics and interpretation. It leaves out implementation instructions, test lists, local paths and the drafting record. Section numbers in brackets refer to v4 unless marked "primary".

Manuscript: Methods 2.5.3; Results 3.5; Table 6.

## 1. Background and status [§0]

- **Earlier results:**
  - The masked-pair benchmark was indistinguishable from chance (p = 0.623).
  - The contact-information tests failed on the original contact table (minimum Holm p = 0.672) and on the frame-level table (0.276).
  - On sister triplets, the shared ("one dictionary for all references") selection was right in only 24–33 of 69 cases.
  - A descriptive transcriptome-similarity baseline in the frame-level follow-up had a nominal p = 0.009 (unadjusted, not a primary endpoint). It suggested that expression differences between sisters might relate to contact, or might reflect contact-label error.
- **New hypothesis.** Each reference cell may have its own signalling pattern. The aim is a sharp probe, so the comparison is one specific contact (r, X) against its closest non-contact control (r, Y), the sister of X. The rest of r's partners train the probe.
- **Settled design points:**
  - Simulation is used only to calibrate the probe (phantom planting with known strength), never to enlarge the sample.
  - A triplet's own labels never enter training. For a sign-adaptive probe trained on its own X–Y contrast, that triplet's contribution is unchanged when the expression of X and Y is swapped, so it carries no information about which sister is the contact.
  - With a fixed reference, a gene pair's contribution to the sister difference splits as R_g·(Q_X,h − Q_Y,h) + R_h·(Q_X,g − Q_Y,g), where R = Q_r. There is no partner × partner product.
  - r, X and Y need not occur in the same embryo; labels are the stage-typical contacts.
- **Status: exploratory.** The probe was proposed after the earlier negative results, on the same data. The protocol, including the single calibrated variant, was fixed before the run. A pass would still be only a candidate for testing on new data.

## 2. Data and units [§2, §3]

- **Expression.** Tintori 16-cell (log1p RPKM) and Cole–Yanai 15/28/51 (log1p CPM), loaded as in the contact-information tests. Datasets are analysed separately, and only the statistics are added.
- **Embryo identity profiles.**
  - P[e, i] is the mean of identity i's cells in embryo e.
  - L_i is the list of P[e, i] over the n_i embryos containing i.
  - Q_i is the equal-weight mean of L_i, so each embryo counts once.
  - H (per stage): the 2,000 highest-variance genes across Q plus the L–R genes. It is computed once per stage, because permutations reorder rows only.
- **Contacts.** The frame-level majority contact tables. **High-confidence triplets** have an effective contact in at least 13 of 17 embryos (`k_effective` ≥ 13) on the contact side and in at most 4 on the non-contact side. There are 56 (9/1/10/36).
- **Sister triplets.** t = (r; X, Y) with X, Y sisters and r having known, different labels with them; X is the contact. There are **69** (9/3/12/45). D and P4 are excluded by the naming rule and are never exchanged.
- **Cousin comparisons (secondary).** X and Y share a grandparent but not a parent: 24/4/16/92 = 136.

## 3. Probe [§4]

**Training set.** For t, the training partners are all identities q with a known label with r, excluding X and Y. C⁺ are the contacts and C⁻ the non-contacts.

- If n⁺ = 0 or n⁻ = 0, the probe is empty and d_t = 0. Currently there is one such case: CY15, r = P3, with Ep and Ea. Eight triplets have n⁺ = 1 and are scored normally.

**Partner-gene effect.**

- e_x(r) = mean over C⁺ of Q_q,x − mean over C⁻ of Q_q,x.
- s_x(r) = the SD (ddof = 1) over C⁺ ∪ C⁻.
- The raw variant uses e_x. The standardized variant uses e_x/s_x, drops genes with s_x = 0, and divides contributions by the same s_x.

**Tier a: directed literature L–R.**

- Candidates are ordered (ligand g, receptor h) pairs with both genes present in the expression matrix, deduplicated keeping the first row: 277 for Tintori and 279 per Cole–Yanai stage.
- Each candidate has two readings:
  - **send**: effect R_g·e_h(r), contribution R_g·(Q_X,h − Q_Y,h);
  - **receive**: effect R_h·e_g(r), contribution R_h·(Q_X,g − Q_Y,g).
- **Selection.** Keep rows with effect > 0. Sort by effect descending, then file order, with send before receive. Take the top m (all, if fewer). d_t is the sum of the contributions.

**Tier c: one entry per partner gene.**

- Each gene x ∈ H can be selected once, with effect e_x (or e_x/s_x).
- Keep effect > 0, sort by effect descending, then gene name, and take the top m.
- The contribution is Q_X,x − Q_Y,x (divided by s_x if standardized).
- Over H × H with the diagonal included, this gives the same partner ranking and the same sign as pairing each partner with the best reference gene, up to a common positive factor. Tier c is empty if max_x R_x = 0.

**Stability (optional knob).**

- Per stage, B_s = 50 bootstrap resamples of each L_i (n_i draws with replacement), shared by all triplets of the stage.
- A candidate is stable if it enters the top m in at least ceil(50·π) resamples (30 for π = 0.6).
- Final selection: stable candidates with effect > 0 under the unresampled Q, top m in the unresampled order. d_t uses the unresampled Q.

**Triplet score.** w_t = 1 if d_t > 0, 0.5 if d_t = 0, and 0 if d_t < 0.

## 4. Variant grid and selection [§5.2, §6]

The variant grid has 12 cells:

- m ∈ {1, 3, 10};
- raw or standardized effect;
- π ∈ {off, 0.6}.

Each tier chooses its own variant.

**Calibration worlds.**

- W = 20 worlds. For each stage, a world applies one flip-group element g_w drawn uniformly, **identity allowed**, to the embryo-profile lists (`default_rng(20261032)`). Real contact labels and triplets are used.
- Under the null, given the orbit, the data's position in it is uniform. Because G is a group and the world draws are independent and uniform, the worlds are then independent of that position, so a variant selected on them leaves the primary rank test valid. Validity holds on average over the random draws, not for each realized seed. It requires that the seeds be fixed before the contact data are used. (Added note: the same data had already been used in the earlier tests, so this means before their use in this analysis.)

**Planting.**

- σ_x is the pooled between-embryo SD, which is invariant under list moves. If it is 0, the SD across identity means is used. A gene that is still 0 cannot be planted.
- In each world, half of each stage's triplet references (floor(n/2)) are drawn.
- Tier a:
  - draw a ligand among the eligible ligands expressed at or above the 75th percentile in R;
  - draw one of its receptors h with σ_h > 0;
  - add δ·σ_h to h in every embryo profile of every contact partner of r (send-reading signal).
- Tier c: draw x ∈ H with σ_x > 0 and plant the same way, in separate worlds from tier a's plants but on the same base worlds.
- Plants from several references that fall on the same partner add up. An empty draw pool stops the run.
- δ ∈ {0, 0.25, 0.5, 1, 2}, with the same sites for every δ; `default_rng(20261033)`.
- This is an idealized plant, so the minimum detectable effect is an optimistic bound.

**Detection.**

- Each world gets a null of 199 permutations (`default_rng(20261034)`; stability resamples from `default_rng(20261035)`), shared across δ, tiers and variants.
- Detection means p = (1 + count)/200 ≤ 0.025, Holm's first threshold for two tests. The rate is k/20.

**Selection rule.** Choose the highest mean detection over δ ∈ {0.5, 1}. Break ties by smaller m, then raw effect, then π off.

**Stop rules,** fixed:

1. If a selected variant detects in ≥ 4/20 at δ = 0, on 20 independent check worlds (seeds 20261036, 20261037 and 20261038 for worlds, null and resamples), stop and report an anomaly.
2. If both selected variants detect < 10/20 at δ = 2, the primary run does not proceed, and the author decides.

After a stop, the probe, the variant selection and the grid may not be changed.

**Computing budget.** The timing pre-check limit for calibration was originally 6 hours. Before any calibration result, it was revised twice by the author:

- first, a parallel tier was added to the 6-hour limit;
- second, after a pre-check had given 45.96 h single and 19.15 h parallel, the limit was raised to 24 hours.

The next pre-check gave 54.91 h single and 24.48 h parallel, and still stopped the run. After seeing this, the author allowed one re-timing of the unchanged code under machine conditions fixed in advance (the earlier conditions had never been specified, and heavy load was observed when the timing was reviewed). It passed (19.75 h single, 5.60 h parallel with 7 processes), and would also have passed the first revision's 6-hour parallel tier. Grid, seeds and thresholds were unchanged.

**Calibration result** (v4 addition):

| Tier | Selected variant | δ = 0 | 0.25 | 0.5 | 1 | 2 |
|---|---|---:|---:|---:|---:|---:|
| a | m = 3, standardized, π = 0.6 | 3 | 2 | 3 | 4 | 12 |
| c | m = 10, raw, π off | 1 | 2 | 2 | 2 | 2 |

- **Minimum detectable effect.** Both tiers: "still below 16/20 at δ = 2".
- **δ = 0 check:**
  - tier a: 1/20, Clopper–Pearson 95% interval [0.0013, 0.249];
  - tier c: 0/20, [0, 0.168].
- **Stop rules.** Neither was triggered.
- **For interpretation.** Tier a: no variant exceeded 4/20 at δ ≤ 1. Tier c: the selected variant stayed at 2/20 from δ = 0.25 to δ = 2 (interval at δ = 2: [0.012, 0.317]). The specification concludes that tier c showed no ability to detect the registered plant, so a tier-c failure in the primary run is not informative evidence, although the test remains valid. (Added note: this concerns the selected variant. At δ = 2, tier-c variants that were not selected detected up to 9/20.)

## 5. Primary test [§5.1; primary §2.1, §4, §5]

**Statistic.** Two tests, tier a and tier c, each with T = Σ_t w_t over the 69 triplets, summed across stages. Values are stored as the integer 2T. One-sided.

**Permutation.**

- A flip map π (sister-orientation flip subgroup, four stages independent) moves whole lists: L′_π(i) = L_i, carrying the embryo count with the list.
- Contact labels, training sets and triplets are fixed.
- Q, effects, denominators, stability resamples and selection are all recomputed after each permutation; H is not.

**Draws.**

- B = 999 with `default_rng(20261030)`, consumed as in the contact-information tests, identity allowed.
- Stability resamples come from `default_rng(20261031)`. This stream is fully consumed whatever the variant, in the order: evaluation index 0–999, stage, resample 1–50, identity name.

**p-value and multiplicity.**

- p = (1 + #{b: T_b ≥ T_obs})/1000.
- Holm over the two p-values: p₍₁₎′ = min(1, 2p₍₁₎), p₍₂₎′ = min(1, max(p₍₁₎′, p₍₂₎)).
- A test passes if adjusted p ≤ 0.05.

**Run-time limit.** The pre-check budget for the primary run was 2 hours, with a parallel tier added by the author before any primary timing or statistic. The results do not depend on the number of processes.

## 6. Interpretation [§5.3]

| Result | Meaning |
|---|---|
| Both tiers fail | No contact information detected on sister controls by reference-specific directed probes; the calibration's optimistic detection bound states the scope |
| Tier a passes | Candidate reference-specific, directed contact signal in literature L–R; confirm on new data with the probe unchanged |
| Only tier c passes | Candidate signal at the partner-gene level, outside known L–R. (Added note: H includes the L–R genes, so this alone would not show that the signal lies outside known pairs.) |

Every outcome is reported as exploratory, after the earlier tests, with "contact" meaning the frame-level majority label.

## 7. Secondary and descriptive [§5.4; primary §2.1, §4]

These outputs do not enter Holm. They use the same variants and permutations.

1. **Per-stage T.**
   - For Tintori, CY15 and CY28, all |G| = 8, 16 and 256 elements are enumerated.
   - The identity element reuses the observed resamples; the other elements draw stability resamples from `default_rng(20261039)`.
   - p = #{g: T_g ≥ T_obs}/|G|.
   - CY51 uses the 999 permutations.
2. **High-confidence triplets.** Only the summation range changes, to the 56 high-confidence triplets.
3. **Cousin statistic.** A separate statistic over the 136 comparisons, with X and Y excluded from training. CY51 dominates it.
4. **Tier a readings separated.** Send-only and receive-only, each with its own filtering, ordering, top m and stability on the restricted table.
5. **Reproducibility.** N_c is the number of distinct references whose selection contains candidate c. The statistic is the sum over stages of max_c N_c, compared with the same statistic under permutation.
6. **Per-triplet details.** d_t, w_t, the selected candidates, n⁺ and n⁻.
