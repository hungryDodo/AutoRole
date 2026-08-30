"""Data-free, fail-closed N1 Indoor/Intel raw-to-prepared-v2 design contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
from pathlib import Path
import struct
import unicodedata
from typing import Any

import numpy as np

from autorole.data.n1_anchor_manifests import (
    INTEL_COORDINATE_ARRAY_SHA256,
    INTEL_COORDINATES,
    INTEL_EDGE_ROSTER_SHA256,
    INTEL_NODE_IDS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = (
    PROJECT_ROOT
    / "evidence/archive/configs/experiments/n1_indoor_intel_prepared_v2_contract.json"
)
EXPECTED_CONFIG_RAW_SHA256 = "2ad8da1599bdf76f0f21ad502425ddb93a113a1989bb72914c85a7c8d93c2bf3"
EXPECTED_CONFIG_SEMANTIC_SHA256 = "003afabaa0601e7c66bcf9b49840722aee987fb8488a719ccf9eb51a41a19ec0"
EXPECTED_ANCHOR_SHA256 = (
    "f7301f24655fc609701e829dd129ec8dfd66124e67f66664cb5d058b9b161661",
    "762d5bd8679da1905ac0b5504c280c6d266e0a04f82f685e732aca830b28da89",
)
_HEX = frozenset("0123456789abcdef")
_ROSTERS = (
    (("Indoor Fire Dataset with Distributed Multi-Sensor/indoor_fire_detection_multisensornodes_dataset.csv", "091db2c5754f432ce71bdaecb95aa4f55ab805085b5c2b73083a112320614e06"),),
    (("data.txt.gz", "d99288c8f406ca6604d359ceaa0d8adfffa79e7095061a1e27dc4399f48c7225"), ("data.txt", "21d156880db48eb140390beffc18b017282777cdc41e30e665072544ecf0913e"), ("mote_locs.txt", "3865c0263110c24c40e3377690cecaa552e0575cf56cdb9f5f8bd17130b6bf04"), ("connectivity.txt", "267a2bf3fcfb911df7e6746a9aee38bfbdd124caa566e05d2466d8a11666a6d8")),
)
DATA_ACCESS_SENTINEL = "no_dataset_paths_or_raw_values_are_opened_by_this_design_validator"


def _canonical(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _exact(value: object, keys: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != keys:
        actual = set(value) if isinstance(value, Mapping) else set()
        raise ValueError(f"{label} keys mismatch; missing={sorted(keys - actual)} extra={sorted(actual - keys)}")
    return value


def _integer(value: object, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be a non-boolean integer >= {minimum}")
    return value


def _sha(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or set(value) - _HEX:
        raise ValueError(f"{label} must be lowercase SHA-256")
    return value


def _duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def split_payload(contract_id: str, seed: int, group_id: str) -> bytes:
    """Return the exact pre-outcome split-hash byte payload; no data is opened."""

    if not isinstance(contract_id, str) or not isinstance(group_id, str):
        raise ValueError("split identifiers must be text")
    _integer(seed, "split seed", 1)
    canonical_group = unicodedata.normalize("NFC", group_id)
    if canonical_group != group_id or "\x00" in group_id:
        raise ValueError("group ID must already be NFC and cannot contain NUL")
    return contract_id.encode("utf-8") + b"\0" + struct.pack("<Q", seed) + b"\0" + canonical_group.encode("utf-8")


def split_bucket(contract_id: str, seed: int, group_id: str) -> int:
    """Derive an exact [0, 19] bucket from the first eight SHA-256 bytes."""

    return int.from_bytes(sha256(split_payload(contract_id, seed, group_id)).digest()[:8], "little") % 20


def build_indoor_virtual_edges(node_ids: tuple[str, ...]) -> list[list[int]]:
    """Independently recompute the frozen undirected Indoor virtual graph."""

    if len(node_ids) < 2 or tuple(sorted(node_ids)) != node_ids or len(set(node_ids)) != len(node_ids):
        raise ValueError("Indoor source node roster must be unique lexicographically sorted")
    order = np.random.default_rng(20260812).permutation(len(node_ids)).tolist()
    return sorted([sorted((order[index], order[index + 1])) for index in range(len(order) - 1)])


def build_intel_coordinate_k4_edges() -> list[list[int]]:
    """Recompute the accepted official-coordinate directed k=4 edge roster."""

    points = np.asarray(INTEL_COORDINATES, dtype=np.float32)
    if points.shape != (54, 2) or sha256(points.tobytes()).hexdigest() != INTEL_COORDINATE_ARRAY_SHA256:
        raise ValueError("official Intel coordinate roster changed")
    edges: list[tuple[int, int]] = []
    exact = points.astype(np.float64)
    for destination in range(54):
        ranked = sorted((float(np.square(exact[source] - exact[destination]).sum()), source) for source in range(54) if source != destination)
        edges.extend((source, destination) for _, source in ranked[:4])
    result = [list(edge) for edge in sorted(edges)]
    if len(result) != 216 or _canonical({"edges": result}) != INTEL_EDGE_ROSTER_SHA256:
        raise ValueError("Intel coordinate k4 roster changed")
    return result


def validate_intel_canonical_epoch_rows(
    rows: Sequence[tuple[int, int, int]],
) -> dict[str, Any]:
    """Validate canonical metadata rows after epoch aggregation, without values.

    Each row is ``(epoch, utc_timestamp_microseconds, mote_id)``.  Multiple motes
    in one epoch are legal, but share one timestamp and appear in increasing mote
    order.  Only transitions between distinct aggregated epochs drive time gaps,
    segments, 512-epoch blocks, resets, and tail removal.
    """

    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        raise ValueError("Intel canonical epoch rows must be a non-empty sequence")
    distinct_epochs = 0
    segment_lengths: list[int] = []
    current_segment = 0
    previous_epoch: int | None = None
    previous_timestamp: int | None = None
    previous_mote: int | None = None
    for index, row in enumerate(rows):
        if not isinstance(row, tuple) or len(row) != 3:
            raise ValueError("Intel canonical epoch row must be a three-tuple")
        epoch = _integer(row[0], f"Intel epoch row {index}")
        timestamp = _integer(row[1], f"Intel UTC microseconds row {index}")
        mote = _integer(row[2], f"Intel mote row {index}", 1)
        if mote > 54:
            raise ValueError("Intel mote must be in official 1--54 roster")
        if epoch == previous_epoch:
            if timestamp != previous_timestamp:
                raise ValueError("all rows of one Intel epoch must have identical UTC timestamp")
            if previous_mote is not None and mote <= previous_mote:
                raise ValueError("motes within one Intel epoch must be unique ascending")
        else:
            if previous_epoch is not None:
                if epoch <= previous_epoch:
                    raise ValueError("aggregated Intel distinct epochs must be strictly increasing")
                if previous_timestamp is None or timestamp <= previous_timestamp:
                    raise ValueError("aggregated Intel epoch timestamps must be strictly increasing")
                if timestamp - previous_timestamp > 900_000_000:
                    segment_lengths.append(current_segment)
                    current_segment = 0
            distinct_epochs += 1
            current_segment += 1
            previous_epoch = epoch
            previous_timestamp = timestamp
            previous_mote = None
        previous_mote = mote
    segment_lengths.append(current_segment)
    complete_blocks = sum(length // 512 for length in segment_lengths)
    dropped_tail = sum(length % 512 for length in segment_lengths)
    return {
        "canonical_row_count": len(rows),
        "distinct_epoch_count": distinct_epochs,
        "segment_lengths": segment_lengths,
        "complete_block_count": complete_blocks,
        "retained_distinct_epoch_count": complete_blocks * 512,
        "dropped_tail_distinct_epoch_count": dropped_tail,
    }


def _roster(value: object, expected: tuple[tuple[str, str], ...], label: str) -> None:
    if not isinstance(value, list) or value != [{"relative_path": path, "sha256": digest} for path, digest in expected]:
        raise ValueError(f"{label} raw roster changed")
    for item in value:
        row = _exact(item, frozenset({"relative_path", "sha256"}), f"{label} raw roster item")
        path = row["relative_path"]
        if not isinstance(path, str) or not path or Path(path).is_absolute() or ".." in Path(path).parts:
            raise ValueError(f"{label} raw roster path unsafe")
        _sha(row["sha256"], f"{label} raw file hash")


def _no_outcome_leak(value: object, label: str) -> None:
    encoded = json.dumps(value, sort_keys=True).casefold()
    if "scenario_label" in encoded or "progress_label" in encoded or "outcome_or_progress_filter\": \"forbidden" not in encoded:
        raise ValueError(f"{label} may not use scenario/progress/outcome information for grouping or filtering")


def _validate_shared(value: object) -> None:
    item = _exact(value, frozenset({"source_walk", "prepared_artifact_policy", "split_hash", "split_seed", "split_buckets", "test_policy", "fold_local_normalization", "output"}), "shared rules")
    split = _exact(item["split_hash"], frozenset({"group_id_normalization", "text_encoding", "payload", "digest", "digest_slice", "digest_integer", "bucket_modulus"}), "split hash")
    buckets = _exact(item["split_buckets"], frozenset({"train", "val", "test"}), "split buckets")
    normal = _exact(item["fold_local_normalization"], frozenset({"fit_scope", "center", "denominator", "q7_target_abs", "quantile"}), "normalization")
    output = _exact(item["output"], frozenset({"schema", "path", "writes"}), "output")
    for name, expected in (("train", (0, 13)), ("val", (14, 16)), ("test", (17, 19))):
        pair = buckets[name]
        if not isinstance(pair, list) or len(pair) != 2 or tuple(_integer(x, f"{name} bucket") for x in pair) != expected:
            raise ValueError("split bucket bounds changed")
    if item["source_walk"] != "canonical_configured_raw_root_regular_files_only_nofollow_no_symlinks" or item["prepared_artifact_policy"] != "new_prepared_v2_only_never_read_or_rewrite_legacy_prepared_artifacts" or _integer(item["split_seed"], "split seed", 1) != 20260812 or split != {"group_id_normalization":"unicode_nfc","text_encoding":"utf-8","payload":"contract_id_utf8||0x00||split_seed_uint64_little_endian||0x00||group_id_nfc_utf8","digest":"sha256","digest_slice":"bytes_0_through_7","digest_integer":"unsigned_little_endian","bucket_modulus":20} or item["test_policy"] != "membership_only_sealed_no_values_or_labels_read_for_design_or_selection" or normal != {"fit_scope":"train_groups_only_observed_values_only","center":"per_channel_median","denominator":"max(train_p99_9_abs_deviation_from_center_div_0_95,1e-6)","q7_target_abs":0.95,"quantile":99.9} or output != {"schema":"pending_approved_prepare_child","path":"pending_approved_prepare_child","writes":"forbidden"}:
        raise ValueError("shared contract policy changed")


def _validate_indoor(anchor: Mapping[str, Any]) -> None:
    _exact(anchor, frozenset({"dataset_id","raw_root_name","raw_files","source_format","row_filter","prospective_group_reset","tensor","windows","graph","prepared_v2"}), "Indoor anchor")
    source = _exact(anchor["source_format"], frozenset({"encoding","delimiter","header","header_line_bytes_sha256","required_columns","timestamp_column","timestamp_format","acquisition_column","node_column","node_rule","channels","label_column","cadence_seconds","cadence_tolerance_seconds"}), "Indoor source")
    filt = _exact(anchor["row_filter"], frozenset({"retain","outcome_or_progress_filter","duplicate_time_node","aggregate"}), "Indoor filter")
    groups = _exact(anchor["prospective_group_reset"], frozenset({"claim","group_id","start","reset","ordering","out_of_order_timestamp","labels"}), "Indoor groups")
    tensor = _exact(anchor["tensor"], frozenset({"node_roster","cell","missing_cell","observed_cell","missing_node_at_timestamp","cross_node_acquisition_consistency"}), "Indoor tensor")
    windows = _exact(anchor["windows"], frozenset({"length_steps","stride_steps","validity","cross_group_or_reset"}), "Indoor windows")
    graph = _exact(anchor["graph"], frozenset({"semantics","seed","construction","directed","edge_order","edge_roster_sha256","dynamic_neighbors"}), "Indoor graph")
    prepared = _exact(anchor["prepared_v2"], frozenset({"relative_root","status"}), "Indoor prepared")
    _roster(anchor["raw_files"], _ROSTERS[0], "Indoor")
    _no_outcome_leak({"filter": filt, "groups": groups}, "Indoor")
    if anchor["dataset_id"] != "indoor_fire" or anchor["raw_root_name"] != "indoor_fire" or source != {"encoding":"utf-8-sig","delimiter":",","header":True,"header_line_bytes_sha256":"e1115c1b80f708458f7b415b1ff27be9a60bfcef5ec38f1fea5cdab7a79450af","required_columns":["Unnamed: 0","Sensor_ID","CO_Room","H2_Room","PM05_Room","PM10_Room","VOC_Room_RAW","experiment_number","fire_label"],"timestamp_column":"Unnamed: 0","timestamp_format":"rfc3339_utc_parse_required","acquisition_column":"experiment_number","node_column":"Sensor_ID","node_rule":"nonempty_source_native_sensor_id_lexicographic_ascending_no_virtual_copies","channels":["CO_Room","H2_Room","PM05_Room","PM10_Room","VOC_Room_RAW"],"label_column":"fire_label","cadence_seconds":10,"cadence_tolerance_seconds":0} or filt != {"retain":"only_rows_with_parseable_timestamp_nonempty_acquisition_nonempty_sensor_id_and_finite_all_five_channels","outcome_or_progress_filter":"forbidden","duplicate_time_node":"reject_prepare_child","aggregate":"forbidden"} or groups != {"claim":"prospective_raw_file_acquisition_timestamp_policy_not_recovered_official_experiment_truth","group_id":"raw_relative_path_nfc||0x1f||acquisition_id_nfc||0x1f||segment_ordinal_decimal","start":"first_retained_row_or_change_in_acquisition_id_or_timestamp_gap_greater_than_10_seconds","reset":"every_group_start","ordering":"strict_ascending_utc_timestamp_then_lexicographic_sensor_id","out_of_order_timestamp":"reject_prepare_child","labels":"attached_only_after_group_split"} or tensor != {"node_roster":"all_retained_native_node_ids_lexicographic_once_per_source_file","cell":"one_row_per_timestamp_node","missing_cell":"float32_zero_and_uint8_mask_zero","observed_cell":"float32_raw_channel_values_and_uint8_mask_one","missing_node_at_timestamp":"allowed_masked","cross_node_acquisition_consistency":"reject_prepare_child_if_same_timestamp_has_more_than_one_acquisition_id"} or windows != {"length_steps":32,"stride_steps":8,"validity":"all_32_aligned_timestamps_exactly_10_seconds_apart_and_inside_one_group_and_reset","cross_group_or_reset":"forbidden"} or graph != {"semantics":"seeded_static_virtual_policy_graph_not_physical_or_native_geometry","seed":20260812,"construction":"numpy_pcg64_lexicographic_native_node_permutation_hamiltonian_path","directed":False,"edge_order":"canonical_min_node_index_then_max_node_index","edge_roster_sha256":"pending_node_roster_approved_prepare_child","dynamic_neighbors":False} or prepared != {"relative_root":"processed/official_v2/indoor_fire_n1","status":"pending_approved_prepare_child"} or type(source["header"]) is not bool or type(graph["directed"]) is not bool or type(graph["dynamic_neighbors"]) is not bool or _integer(source["cadence_seconds"], "Indoor cadence", 1) != 10 or _integer(source["cadence_tolerance_seconds"], "Indoor tolerance") != 0 or _integer(windows["length_steps"], "Indoor length", 1) != 32 or _integer(windows["stride_steps"], "Indoor stride", 1) != 8 or _integer(graph["seed"], "Indoor graph seed", 1) != 20260812:
        raise ValueError("Indoor contract semantics changed")


def _validate_intel(anchor: Mapping[str, Any]) -> None:
    _exact(anchor, frozenset({"dataset_id","raw_root_name","raw_files","source_format","row_filter","prospective_group_reset","tensor","windows","graph","streaming","prepared_v2"}), "Intel anchor")
    source = _exact(anchor["source_format"], frozenset({"data_file","encoding","delimiter","header","header_line_bytes_sha256","record_column_count","required_columns","timestamp_columns","timestamp_format","epoch_column","node_column","node_rule","channels","cadence","maximum_forward_gap_seconds"}), "Intel source")
    filt = _exact(anchor["row_filter"], frozenset({"retain","outcome_or_progress_filter","duplicate_epoch_node","epoch_aggregation","connectivity"}), "Intel filter")
    groups = _exact(anchor["prospective_group_reset"], frozenset({"claim","group_id","epoch_aggregation","epoch_timestamp","epoch_node_order","distinct_epoch_order","distinct_timestamp_order","segment_start","block","tail","reset","same_epoch_multiple_motes","raw_row_order"}), "Intel groups")
    tensor = _exact(anchor["tensor"], frozenset({"node_roster","cell","missing_cell","observed_cell","missing_node_at_epoch","same_timestamp_multiple_motes"}), "Intel tensor")
    windows = _exact(anchor["windows"], frozenset({"length_steps","stride_steps","validity","cross_group_or_reset"}), "Intel windows")
    graph = _exact(anchor["graph"], frozenset({"semantics","coordinate_file","coordinate_file_schema","coordinate_source_sha256","node_roster","coordinate_array_float32_sha256","mode","distance","tie_break","edge_order","edge_count","edge_roster_sha256","dynamic_neighbors"}), "Intel graph")
    streaming = _exact(anchor["streaming"], frozenset({"reader","normalization","windowing","maximum_resident_payload_bytes","temporary_spools","full_tensor_materialization"}), "Intel streaming")
    prepared = _exact(anchor["prepared_v2"], frozenset({"relative_root","status"}), "Intel prepared")
    _roster(anchor["raw_files"], _ROSTERS[1], "Intel")
    _no_outcome_leak({"filter": filt, "groups": groups}, "Intel")
    if anchor["dataset_id"] != "intel_lab" or anchor["raw_root_name"] != "intel_lab_data" or source != {"data_file":"data.txt","encoding":"utf-8","delimiter":"whitespace","header":False,"header_line_bytes_sha256":None,"record_column_count":8,"required_columns":["date","time","epoch","moteid","temperature","humidity","light","voltage"],"timestamp_columns":["date","time"],"timestamp_format":"%Y-%m-%d %H:%M:%S.%f","epoch_column":"epoch","node_column":"moteid","node_rule":"integer_source_native_mote_id_exactly_1_through_54_ascending","channels":["temperature","humidity","light","voltage"],"cadence":"irregular_no_resampling_or_interpolation","maximum_forward_gap_seconds":900} or filt != {"retain":"only_parseable_timestamp_integer_epoch_coordinate_roster_mote_and_finite_all_four_channels","outcome_or_progress_filter":"forbidden","duplicate_epoch_node":"reject_prepare_child","epoch_aggregation":"required_metadata_grouping_no_numeric_channel_aggregation","connectivity":"source_bound_but_not_used_for_coordinate_k4_policy_graph"} or groups != {"claim":"prospective_raw_epoch_timestamp_policy_not_recovered_official_session_truth","group_id":"data.txt||0x1f||segment_ordinal_decimal||0x1f||block_ordinal_decimal","epoch_aggregation":"group_rows_by_integer_epoch_before_any_temporal_rule","epoch_timestamp":"all_rows_of_one_epoch_must_have_identical_parsed_utc_timestamp_else_reject","epoch_node_order":"integer_moteid_ascending_within_each_aggregated_epoch","distinct_epoch_order":"aggregated_integer_epochs_must_be_strictly_increasing_else_reject","distinct_timestamp_order":"aggregated_epoch_utc_timestamps_must_be_strictly_increasing_else_reject","segment_start":"first_aggregated_distinct_epoch_or_adjacent_aggregated_epoch_utc_gap_greater_than_900_seconds","block":"512_strictly_increasing_distinct_aggregated_epochs_within_each_segment","tail":"drop_incomplete_distinct_epoch_block_per_segment","reset":"every_complete_512_distinct_epoch_block_start","same_epoch_multiple_motes":"allowed","raw_row_order":"ignored_except_rows_are_canonicalized_by_integer_moteid_within_epoch"} or tensor != {"node_roster":"integer_1_through_54_ascending_from_official_coordinate_roster","cell":"one_row_per_aggregated_epoch_node","missing_cell":"float32_zero_and_uint8_mask_zero","observed_cell":"float32_raw_channel_values_and_uint8_mask_one","missing_node_at_epoch":"allowed_masked","same_timestamp_multiple_motes":"allowed_after_identical_timestamp_check"} or windows != {"length_steps":64,"stride_steps":16,"validity":"all_64_distinct_aggregated_epochs_strictly_increasing_with_adjacent_aggregated_timestamp_gap_at_most_900_seconds_and_inside_one_complete_512_epoch_block","cross_group_or_reset":"forbidden"} or graph != {"semantics":"static_coordinate_derived_policy_graph_not_physical_radio","coordinate_file":"mote_locs.txt","coordinate_file_schema":"54_lines_nodeid_int_x_float_y_float_no_header","coordinate_source_sha256":"3865c0263110c24c40e3377690cecaa552e0575cf56cdb9f5f8bd17130b6bf04","node_roster":"integer_1_through_54","coordinate_array_float32_sha256":"d911b8d8a7302b76f56b6831446cc2409c14af49f8d21849a72d00d8f4714919","mode":"directed_coordinate_k4","distance":"squared_euclidean_float64","tie_break":"distance_then_source_node_id","edge_order":"source_then_destination","edge_count":216,"edge_roster_sha256":"a719bc1f2928f026dfe264dff022df3aba4496ca09c7f989977efbf8cf8a1669","dynamic_neighbors":False} or streaming != {"reader":"bounded_line_iterator_with_nofollow_source_identity_check","normalization":"three_pass_train_only_external_merge_sort_per_channel","windowing":"64_step_ring_buffer_per_group","maximum_resident_payload_bytes":67108864,"temporary_spools":"approved_prepare_child_only_hash_bound_and_delete_after_manifest_seal","full_tensor_materialization":"forbidden"} or prepared != {"relative_root":"processed/official_v2/intel_lab_n1","status":"pending_approved_prepare_child"} or type(source["header"]) is not bool or type(graph["dynamic_neighbors"]) is not bool or _integer(source["record_column_count"], "Intel columns", 1) != 8 or _integer(source["maximum_forward_gap_seconds"], "Intel gap", 1) != 900 or _integer(windows["length_steps"], "Intel length", 1) != 64 or _integer(windows["stride_steps"], "Intel stride", 1) != 16 or _integer(graph["edge_count"], "Intel edges", 1) != 216 or _integer(streaming["maximum_resident_payload_bytes"], "Intel memory", 1) != 67108864:
        raise ValueError("Intel contract semantics changed")


def validate_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    record = _exact(value, frozenset({"schema","schema_version","contract_id","status","execution","shared_rules","anchors","claims"}), "prepared-v2 contract")
    execution = _exact(record["execution"], frozenset({"mode","execute_authorized","ready_to_execute","raw_value_access","output_root"}), "execution")
    if record["schema"] != "autorole.n1.indoor-intel-prepared-v2.contract" or _integer(record["schema_version"], "schema version", 1) != 1 or record["contract_id"] != "autorole_n1_indoor_intel_prepared_v2_contract_v1" or record["status"] != "frozen_design_not_executed" or execution != {"mode":"design_only_header_hash_config_validation","execute_authorized":False,"ready_to_execute":False,"raw_value_access":"forbidden_pending_approved_prepare_child","output_root":None}:
        raise ValueError("contract identity or execution authority changed")
    _validate_shared(record["shared_rules"])
    anchors = record["anchors"]
    if not isinstance(anchors, list) or len(anchors) != 2 or not all(isinstance(x, Mapping) for x in anchors):
        raise ValueError("exact two anchors required")
    _validate_indoor(anchors[0]); _validate_intel(anchors[1])
    if tuple(_canonical(x) for x in anchors) != EXPECTED_ANCHOR_SHA256:
        raise ValueError("independent anchor semantic pins changed")
    claims = _exact(record["claims"], frozenset({"allowlist","denylist"}), "claims")
    if claims != {"allowlist":["design_only_raw_to_prepared_v2_contract"],"denylist":["raw_values_accessed","legacy_prepared_artifact_read","prepared_artifact_written","test_values_accessed","training_executed","transfer_result","physical_radio_topology","dynamic_neighbors"]} or _canonical(record) != EXPECTED_CONFIG_SEMANTIC_SHA256:
        raise ValueError("claim or canonical semantic pin changed")
    return json.loads(json.dumps(record))


def load_contract(path: Path = CONFIG_PATH) -> dict[str, Any]:
    candidate = Path(path)
    if candidate.is_symlink() or candidate.resolve() != CONFIG_PATH.resolve():
        raise ValueError("contract must use canonical non-symlink config path")
    try:
        raw = candidate.read_bytes(); value = json.loads(raw.decode("utf-8"), object_pairs_hook=_duplicates)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("contract config must be strict readable JSON") from error
    if sha256(raw).hexdigest() != EXPECTED_CONFIG_RAW_SHA256 or not isinstance(value, Mapping):
        raise ValueError("contract raw config identity changed")
    return validate_contract(value)


def build_contract() -> dict[str, Any]:
    return load_contract()


__all__ = [
    "CONFIG_PATH", "DATA_ACCESS_SENTINEL", "build_contract", "build_indoor_virtual_edges",
    "build_intel_coordinate_k4_edges", "load_contract", "split_bucket", "split_payload",
    "validate_contract", "validate_intel_canonical_epoch_rows",
]
