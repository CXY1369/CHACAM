# Analysis specifications

These files are scientific extracts of the internal documents that fixed each analysis. They keep the scientific rules and leave out implementation instructions and drafting records. The original files are not published; their SHA-256 digests are listed here and inside each extract. Commit identifiers inside the extracts refer to the unpublished development history.

Each analysis script checks the digest of its extract before it reads data, and stops if the file is missing or changed. The manifest field `specification_extract_sha256` therefore records the **extract**. Manifests of the archived formal runs record the digest of the **original** document instead, under keys such as `specification_sha256`, `plan_sha256` or `description_sha256`.

| Extract | Analysis script | Original document: SHA-256 |
|---|---|---|
| [stage1_benchmark.md](stage1_benchmark.md) | `examples/c_elegans/stage1_benchmark.py`, `run_m10_pipeline.py` | v3.1: `d1868b74518c235f9abe93936803e992ded1e8c5fe1fb08dd35e0c145da11404`<br>v3: `8af8874dc7af0ffe1315ce41107f2f324b8e3f68552aba54a4eec65f6fe17879` |
| [composition_constraint_celegans.md](composition_constraint_celegans.md) | `examples/c_elegans/constraint_benchmark.py` | `f404a99445fd73b871ff7a670c680f6df5d9af750d822392232619150ecd002a`<br>amendment 1: `1043f36e2f31ceeff655f72795f6512e8a5807420178243b0657724e573adfae` |
| [composition_constraint_ciona.md](composition_constraint_ciona.md) | `examples/ciona/constraint_check.py` | `03c187b65ecf7a054f658cd2b245801cbc80357de6bae21329d3289eb6fce0fe`<br>amendment 1: `7e2a71d4bdd58f1880520eab0df626cd5b08be1b609bd6bfb9f9cdce7f9ba10b`<br>amendment 2: `877a96b93f2e2bedad0cf4f98237332b2cb4291064a893d9176f80c43b190e01` |
| [contact_information_tests.md](contact_information_tests.md) | `examples/c_elegans/lr_contact_information.py`, `lr_contact_information_frames.py` | `5cd057ef8932a654338960d59f2a77d4be81552718fe1837c17ce10f0290dd85` |
| [reference_probe.md](reference_probe.md) | `examples/c_elegans/reference_probe.py` | v4: `18c047094cfc60d56a40624fa7e25f96f59b98fd2402ed7f6efcbc14145a96bd`<br>primary run: `38aec4f18abb528aaa995a6b1462f638e480720cbe655a0cb182882f7198070a`<br>v3: `f04667903c3607d8d481bfaf619bfa6c891af5cf45dc6d41d3ac51825a2524bd` |
| [contact_geometry_test.md](contact_geometry_test.md) | `examples/c_elegans/contact_cci.py`, `contact_cci_sensitivity.py` | `7608791e48584d826d9d6cf44bb5e5146eddad0a27291e89ba461b3077f5cbb3` |
| [masked_pair_benchmark.md](masked_pair_benchmark.md) | `examples/c_elegans/pseudo_ambiguity.py` (no check) | Retrospective reconstruction. The run recorded no digest; archived copy: `2541b92237607b01a876ffda9ac0de557353b3a5c9112e12e4072d6895aaaa45` |

Further documents are listed by digest only. They have no extract of their own, and the scripts check the extract of the parent analysis.

| Document | Parent extract | SHA-256 |
|---|---|---|
| Frame-level contact information | contact information | `723374cc705d89a9d0b552588a8455396a29d59d0fd973e4a8ce5fc264bce791` |
| Reference probe, calibration note 1 | reference probe | `ab4ecfe8b4edfda46808468c0585a36903c6916de3b8944e3f3ac057d31e614e` |
| Reference probe, calibration note 2 | reference probe | `c9dec7d15234bed7ec02c147289585938fec25942ebd9a964307ebe341fd61fc` |
| Reference probe, calibration note 3 | reference probe | `e0fbfd4f49e771d9318beeb36b4a0e703f649dcfb35d3d654a862e007445600f` |
| Contact geometry, distance-kernel grid (post hoc) | contact geometry | `c9ac31d2670a067ee0e323db75a37fee5032f7478821aaec4596f434c7fbd64f` |
| Pipeline integration of the revised stage 1 | stage-1 benchmark | `4468074789ca771187d138bc58cd15f18b8784eb61db2e8ff2b6a7befe0e6603` |
