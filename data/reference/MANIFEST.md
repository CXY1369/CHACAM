# Reference data

Data files are not stored in this repository. This page lists the source files, where to place them, their SHA-256 digests, and how the derived inputs are built. The converters read only the paths below.

## Tintori 16-cell stage

### Source files (`data/reference/`)

| File | SHA-256 | Source |
|---|---|---|
| `Table S1 Summary of All 219 Samples Sequenced Related to Experimental Procedures.xls` | `2a503ccfab008be29c855f7e6bfacebb33526263f82545f3aabd739d222c0f6c` | Tintori et al., Developmental Cell (2016), PMID 27554860 |
| `Table S2_RPKMs_Normalized Expression Levels for All Genes in All Samples Related to Figure 1.xls` | `172804f02f3009aefed615a346274377245cbdd5616eac4bfc562d3a37853160` | Tintori et al. (2016) |
| `Supplementary Data 5_Identified Cell-Cell Contacts.xlsx` | `5867842937d54adb8fad08c7cd3b5bd1b7276a5edeef0c7a2fa9cb3b8877d923` | Cao et al., Nature Communications (2020) |
| `Gene queries of C elegans.xlsx` | `187986b1f3faa1b2d9c8ec96985c5b79a50c2bd8bfc724e3d0050ff0c5d671e9` | Gene-name table, prepared by the authors |
| `ligand_receptor_updated_C-elegans.csv` | `3366b45ee385cd690290c2aca139656534c0e7c16624287de9cb778fc76c9721` | L–R table, curated by the authors |

Expression values are RPKM.

### Conversion

`python examples/c_elegans/convert_tintori.py` writes `data/reference/derived/`.

1. Only samples of the 16-cell stage with `Usable Quality? == Yes` are kept, in source order. All sample names must match a fixed pattern.
2. Anterior and posterior MS and C daughters are told apart, per embryo and family, by the raw `F19F10.1` RPKM. A pair that cannot be decided is removed; the suffixes `x1`/`x2` carry no position.
3. Gene aliases are mapped to one WormBase ID through `Your Input`, `Public Name` and `Sequence Name`. The row with the public name is kept when an ID occurs twice.
4. Values are written as `numpy.log1p(RPKM)`, so configurations use `expression_scale: log1p` and `transform: none`.
5. Feature genes use the same mapping; a feature missing from the expression matrix is an error.
6. L–R rows marked as non-L–R, or that cannot be mapped, are dropped. Mapped rows whose genes are absent from the matrix are kept and handled at load time.
7. For each unordered identity pair, the highest level in the four CShaper sheets is used. Level 4 gives contact 1 and absence gives contact 0 in `contacts.csv`; all 120 pairs are in `contact_levels.csv`.
8. `conversion_report.json` lists dropped cells, genes and L–R rows, the MS/C values and the input digests.

Two pairs with CShaper level 3 are set to non-contact, following a single-embryo morphology record (CMOS, <https://bcc.ee.cityu.edu.hk/cmos/ME.html?TP=&SM=200109plc1p1>): ABala–MSa and ABara–Ca. They are listed in `examples/c_elegans/contact_overrides.csv`.

### Two versions of the derived inputs

A correction of the gene-name map added genes to the Tintori matrix and one row to the L–R table. Both versions are used in the paper. `cells.csv`, `features.csv`, `contacts.csv` and `contact_levels.csv` are the same in both.

| File in `data/reference/derived/` | Earlier version | Current version |
|---|---|---|
| `expression.csv` | `32fa9e278d6a0449f50edf3bce5b3595a287131e1558aef430404dfd3495665c` | `a8567c3fef82d1eeb4c013657aa37a6b8ac657a228e81d7f370472dd5b202c39` |
| `lr_pairs.csv` | `121806a7429d3db20aaeb40cceace1ab569a9800d84dd64a39a42104e7b27581` (280 rows) | `0909062eeca63cbf17ad3b33b527acbcafc4083d383577eb3fff27ab131f9dbc` (281 rows) |
| `cells.csv` | `3ec49139a4d343fac80c2e2bf58e844efe45fffd35c76b3164f9a9b13b4a1f88` | same |
| `features.csv` | `ca736eaeeb4425c6a2238bc0b7f72b5a11f6d32479b03cd9c07fca1963bda5b9` | same |
| `contacts.csv` | `5a6c64ff9a6536f754a054787299c8e4519d92011bd44de4a3b51010544cbebd` | same |
| `contact_levels.csv` | `7e8aeb4dca7915461e65a9b3a6fa0123713082a2abd894833954d7a8c75b81a7` | same |

The converters in this repository write the current version. The formal runs of the contact-information tests, the reference probe, the contact-geometry test with its distance grid, and the pipeline integration used the earlier version. The scripts for those analyses check digests, or counts tied to a digest. The L–R table is the same file for Tintori and for every Cole–Yanai stage.

### Limitations

- Three C pairs (embryos r2, r7 and r8) are removed because their order cannot be decided. Stage 1 can still assign another cell to `Ca`; `run_tintori16.py` prints a table of such cases.
- The MS/C order rests on one gene. The higher cell must have at least 25 RPKM and at least ten times (lower + 1). These thresholds were set after the data had been seen. In r3, `st353` has the fewest detected genes (1,142) of the 90 usable samples, and its `F19F10.1` value of 0 may be a dropout. These labels are not independent validation.
- `F19F10.1` defines the MS/C labels and is also a feature gene of the submitted configuration, so its MS/C agreement in stage 1 is built in. The revised configuration excludes this gene.
- `log1p` is a choice of this project and does not reproduce the processing of the original paper. `top_k: 50` is an exploratory limit without a significance filter.
- Reference profiles and L–R selection use training embryos only. The labels, and the removal of cells, used each embryo's own expression.

## Cole–Yanai 15-, 28- and 51-cell stages

### Source files (`data/reference/cole_yanai/`, GEO GSE83523 and the supplement of the original paper)

| File | SHA-256 |
|---|---|
| `GSE83523_CE_blastomeres_rawcounts.txt.gz` | `86c8c102c0e24ad84c2e8393218edd6caf6825ee8461238507dc61758cebc201` |
| `GSE83523_family.soft.gz` | `799a33a0732700cb1a6ce2d4ac1d5307d13742ec070dd35746bdbb6c746da984` |
| `Cell state assignments.xlsx` | `b2e8a7887cafcaa7b20fb7dc6d27f2deb5aab7d258a212ba521b65ed21614078` |
| `Inferred cell states.docx` | `488940547bcde695333cd0b41bf628620b9ad54852448c85d07f56880c3520df` |
| `Characteristics of the dataset.docx` | `8fe42173e3db2f3e9cc42ab07c3d2be38bd6440c60f544bd787bfe324bbbf41f` |

### Conversion

`python examples/c_elegans/convert_cole_yanai.py` writes `data/reference/derived_cole_yanai/stage{15,28,51}/`.

1. The stage is `Intended Stage` in Table S1. GSM and sample names are checked against the SOFT file, and embryo IDs of Table S5 against the 38 embryos of Table S1.
2. For each cell, the transcript total of Table S5 is divided by the column sum of the raw counts. If any cell falls outside [0.95, 1.06], the whole embryo is removed. This removes 4c3, 4c5, 7c1, 8c1 and 8c2 (25 cells out of range, 26 cells removed).
3. State names of Table S5 are matched to Table S4 with `x` as a wildcard. Four fixed name corrections are allowed, and each name must match exactly one row. The one accepted difference in cell number is row 20, `MSa MSp` (12 in Table S4, 6 in Table S5).
4. Genes are mapped as for Tintori. Library size uses all source rows. Values are `log1p(CPM)`.
5. In the CShaper sheets, Sheet4 gives contact 1, absence from all four gives 0, and pairs found only in Sheets 1–3 are left out.

| Stage | Embryos | Cells | Fine labels | Group labels | Genes | L–R rows (earlier / current) |
|---:|---:|---:|---:|---:|---:|---:|
| 15 | 5 | 59 | 28 | 31 | 20,109 | 280 / 281 |
| 28 | 6 | 132 | 57 | 75 | 20,109 | 280 / 281 |
| 51 | 5 | 204 | 101 | 103 | 20,109 | 280 / 281 |

### Limitations

- Table S5 is an annotated subset of the collected cells.
- At the 51-cell stage, `Cap`, `MSapp` and `MSppp` are missing from the CShaper tables, so their pairs are left out.
- Expression units differ from Tintori, so scores are not compared across datasets.
- Cell identities were annotated by the original authors from expression clusters and known markers, not by lineage tracing.

## CShaper frame-level contacts

Fifty-two files from the public `Segmentation Results/` folder of Cao et al. (2020), linked from doi:10.6084/m9.figshare.12839315 and downloaded on 2026-10-29, are placed in `data/reference/cshaper/` and checked against `SHA256SUMS` there (digest of that list: `b1976d6cebc287cf612cba4cba4d9d862acc2fef666a1fd5a3b292ff538e2251`).

`python examples/c_elegans/convert_cshaper_frames.py` writes `data/reference/derived_cshaper_frames/{tintori16,stage15,stage28,stage51}/`. Frame `f` of a contact table is matched to row `f - 1` of the surface-area table. A contact counts if `48.0 * s >= min(S_i, S_j)` in two consecutive frames. Embryo votes need at least nine observations and a strict majority; ties and smaller samples are left out. The two manual contact overrides are not applied.

## *Ciona* (E-MTAB-6117)

Place the HiSeq and MiSeq count tables, the SDRF and the IDF in `data/reference/ciona_ilsley2020/`. `python examples/ciona/convert_ilsley2020.py` writes `data/reference/derived_ciona/`. The expected digests of all source and derived files are in `INPUT_SHA256` in `examples/ciona/constraint_check.py`.

## Published L–R list

`armingol2022/Celegans-Curated-LR-pairs.xlsx` is S1 Table of Armingol et al. 2022 (doi:10.1371/journal.pcbi.1010715.s002, CC BY 4.0), saved under this name. It is used only to flag rows of Data S1. SHA-256: `ba9e5bc0c8538804d587a70d96736be79e2da8a4d24b21a53f029e650e907084`.
