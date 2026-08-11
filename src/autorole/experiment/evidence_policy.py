from __future__ import annotations

import re


SCHEMA_ID = "autorole.evidence-registry.v1"
REGISTRY_ID = "autorole_key_evidence"
EVIDENCE_ID = re.compile(r"^AR-EV-[0-9]{4}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
TOKEN = re.compile(r"^[a-z0-9][a-z0-9_]+$")
MAX_PATH_LENGTH = 240
MAX_LIST_ITEMS = 32
MAX_RECORDS = 256
MAX_JSON_BYTES = 256 * 1024
MAX_TRACKED_ARTIFACT_BYTES = 256 * 1024
REQUIRED_DENIALS = {
    "artifact_availability_guaranteed",
    "paper_eligibility_inferred_from_local_presence",
    "source_report_snapshot_bound",
}
ALLOW_CLAIMS = {
    "additive_scalar_selector_v1_valid_negative",
    "checkpoint_bound_linked_resource_metadata",
    "evidence_governance",
    "invalid_marker_preflight_observation_retained",
    "provisional_reward_shaping_diagnostic",
    "static_anchored_additive_residual_v2_valid_negative",
    "target_aware_task_information_upper_bound",
}
DENY_CLAIMS = {
    "absolute_energy_claim",
    "all_local_selectors_impossible",
    "all_pair_interaction_selectors_impossible",
    "artifact_availability_guaranteed",
    "board_runtime_inferred",
    "calibrated_energy",
    "decentralized_selector_realizability",
    "energy_measurement",
    "paper_eligibility_inferred_from_local_presence",
    "radio_energy",
    "role_learning_or_ctde",
    "source_report_snapshot_bound",
    "task_quality_inferred",
    "wiring_fault_proven",
}
STATUS_TRANSITIONS = {
    "provisional": {"valid", "negative", "invalid"},
    "valid": {"invalid"},
    "negative": {"invalid"},
    "invalid": set(),
}
RETENTION_STATES = {
    "tracked",
    "local_ignored",
    "external_archive",
    "deleted_with_tombstone",
    "deleted_after_diagnosis",
    "metadata_only",
}
RECOVERABILITY_STATES = {
    "fresh_clone",
    "local_only",
    "external_required",
    "not_recoverable",
}
LOCAL_STATES = {"present_hash_verified", "missing", "hash_mismatch", "not_checked"}
SENSITIVE_PATH_PARTS = {"checkpoints", "data", "datasets", "private", "raw", "sealed"}
SENSITIVE_TRACKED_SUFFIXES = {
    ".arrow",
    ".bin",
    ".ckpt",
    ".h5",
    ".hdf5",
    ".npy",
    ".npz",
    ".parquet",
    ".pt",
    ".pth",
}
CANONICAL_SCHEMA_SHA256 = "d8090b5131876253fbd6a24fa78d675da63939b697f79b122add51d47bf0b808"
CANONICAL_SEED_RECORD_SHA256 = {
    "AR-EV-0001": "2054a1849e8360be22f84f8e9a6da70313b4ce0b9cda379d8233f60c88f973a1",
    "AR-EV-0002": "ee87b6ad86ce0f7372b7173990ba434212762b916830378eae41386863faedba",
    "AR-EV-0003": "ea37b0a64e29bf26f5de9aad52dcc16db1684095ce6a7ad2b134e60185d5b77e",
    "AR-EV-0004": "57f8247abb4d1b313cefd17c6c63ed1fb9fb249adf9cf285cba469f0ceaaf8c6",
    "AR-EV-0005": "db5fc628e6d6f271dc361cc178c80424dff0bbc842f8cdd93dabf2dc5bf1ac1b",
    "AR-EV-0006": "857646adb79b0dd1c7a7218360e4b6711dafa8f1419c17ec57bd167d2c842b07",
}
