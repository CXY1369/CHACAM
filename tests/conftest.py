"""Skip the few tests that need reference data or archived results not kept in the repository."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DERIVED = "data/reference/derived/cells.csv"
FRAMES = "data/reference/derived_cshaper_frames/tintori16/contacts.csv"
CSHAPER = "data/reference/cshaper/SHA256SUMS"
REQUIRED_LOCAL_FILES = {
    "test_candidate_layers_deduplicate_preserve_roles_and_have_expected_real_sizes": [DERIVED],
    "test_sister_direction_group_is_exact_and_uses_node_local_letters": [DERIVED],
    "test_manifest_records_extract_commit_dirty_and_input_hashes": [FRAMES],
    "test_real_stage_loading_uses_new_contacts_and_registered_scales": [DERIVED, FRAMES],
    "test_output_includes_m7_comparison_table": ["runs/lr_contact_information/summary.csv"],
    "test_survey_counts": [DERIVED, FRAMES],
    "test_primary_counts_survey_units": [
        DERIVED, FRAMES, "runs/reference_probe/survey/02_sister_triples.csv"
    ],
    "test_flip_maps_form_group": [DERIVED, FRAMES],
    "test_m8_comparison_is_copied_without_recomputation": [
        "runs/lr_contact_information_frames/sister_triples.csv"
    ],
    "test_stage_specs_route_outputs_by_output_root": [DERIVED],
    "test_specific_embryo_effective_contacts_are_locked": [CSHAPER],
    "test_registered_frame_directory_is_not_rewritten": [CSHAPER],
    "test_real_data_matches_registered_scale_and_sheet4": [CSHAPER],
    "test_real_data_invariants_are_locked": [CSHAPER],
    "test_m17_synthetic_scanvi_worker": [".venv-scvi/bin/python"],
}


def pytest_collection_modifyitems(items):
    for item in items:
        missing = [
            path for path in REQUIRED_LOCAL_FILES.get(item.originalname, []) if not (ROOT / path).exists()
        ]
        if missing:
            item.add_marker(pytest.mark.skip(reason="needs local files: " + ", ".join(missing)))
