from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pytest

from autorole.experiment.persistent_signed_spatial_sketch_contract import (
    EXPECTED_CASE_BASES,
    FROZEN_DESIGN_SHA256,
    PRIMITIVE_OR_MAC_AXES,
    SEED_FIELDS,
    load_spatial_sketch_contract,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/persistent_signed_step_end_spatial_sketch_train_v1.json"


def _document() -> dict[str, object]:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def _write(tmp_path: Path, document: dict[str, object], name: str = "config.json") -> Path:
    target = tmp_path / name
    target.write_text(json.dumps(document), encoding="utf-8")
    return target


def test_authorized_tune_contract_freezes_rosters_candidates_cuts_and_cost_layers() -> None:
    contract = load_spatial_sketch_contract(CONFIG)
    document = _document()
    expected_canonical = json.dumps(
        document, sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    assert contract.config_sha256 == hashlib.sha256(
        expected_canonical.encode("utf-8")
    ).hexdigest()
    normalized = json.loads(expected_canonical)
    normalized["execution"].update({
        "tune_screen_review_status": "pending_independent_review",
        "tune_screen_authorized": False,
        "admission_review_status": "pending_independent_review",
        "admission_authorized": False,
    })
    assert hashlib.sha256(json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest() == FROZEN_DESIGN_SHA256
    assert len(contract.fit_cases) == 2
    assert len(contract.tune_cases) == 2
    assert len(contract.admission_cases) == 6
    seeds = [
        getattr(case, field)
        for case in contract.fit_cases + contract.tune_cases + contract.admission_cases
        for field in SEED_FIELDS
    ]
    assert EXPECTED_CASE_BASES == (821, 822, 873, 824, 825, 826, 827, 828, 831, 830)
    assert seeds == [
        base * 1000 + domain
        for base in EXPECTED_CASE_BASES
        for domain in range(1, 9)
    ]
    assert len(seeds) == len(set(seeds)) == 80
    assert [row.component_count for row in contract.direct_candidates] == [4, 6, 8]
    assert [row.wire_payload_bytes for row in contract.direct_candidates] == [20, 24, 28]
    assert all("no_truth_fit" in row.geometry_basis for row in contract.direct_candidates[1:])
    assert contract.protocol.mailbox_delay_steps == 1
    assert contract.protocol.maximum_packets_per_nonroot_per_step == 1
    assert contract.protocol.listen_window_us == 95_000
    assert contract.protocol.sink_decoder_logical_compute_units == 4
    assert contract.resource_cost.rich_compute_units == 4
    execution = contract.execution
    assert execution.tune_screen_actual_authorized
    assert not execution.admission_actual_authorized
    assert execution.tune_output_path != execution.admission_output_path
    assert contract.direct_screen.cadence_steps == 8
    assert contract.direct_screen.matched_direct_delta_q7 == 12
    assert contract.direct_screen.legal_current_delta_q7 == 31
    assert contract.document["execution"]["fresh_cases"] == []
    assert contract.document["candidate_selection"]["minimum_relative_mse_gain"] == 0.15
    assert "do_not_use" in contract.document["candidate_selection"]["direct_work_latency_and_availability"]
    assert tuple(contract.document["accounting_contract"]["primitive_or_mac_axes"]) == PRIMITIVE_OR_MAC_AXES
    aggregation_rule = contract.document["accounting_contract"]["aggregation_rule"]
    assert "shared_relay_logical_payload_byte_hops_is_zero" in aggregation_rule
    assert "no_supplementary_aggregation_metric_may_be_added_to_or_substitute" in aggregation_rule
    assert contract.document["admission_gate"]["maximum_relative_mse_regression_vs_selected_direct"] == 0.05
    assert contract.document["admission_gate"]["minimum_aggregate_transport_byte_reduction_vs_selected_direct"] == 0.15
    contract.require_tune_screen_authority()
    with pytest.raises(RuntimeError, match="retained direct tune-screen PASS"):
        contract.require_admission_authority(retained_tune_screen_passed=False)


def test_two_review_authorities_are_independent_and_atomic(tmp_path: Path) -> None:
    tune_document = _document()
    tune_execution = tune_document["execution"]
    tune_execution["tune_screen_review_status"] = "go"
    tune_execution["tune_screen_authorized"] = True
    tune = load_spatial_sketch_contract(_write(tmp_path, tune_document, "tune.json"))
    tune.require_tune_screen_authority()
    with pytest.raises(RuntimeError, match="separate independent admission GO"):
        tune.require_admission_authority(retained_tune_screen_passed=True)

    admission_document = json.loads(json.dumps(tune_document))
    admission_execution = admission_document["execution"]
    admission_execution["admission_review_status"] = "go"
    admission_execution["admission_authorized"] = True
    admission = load_spatial_sketch_contract(_write(tmp_path, admission_document, "admission.json"))
    admission.require_tune_screen_authority()
    admission.require_admission_authority(retained_tune_screen_passed=True)

    for status, authority in (("go", False), ("pending_independent_review", True)):
        bad = _document()
        bad["execution"]["tune_screen_review_status"] = status
        bad["execution"]["tune_screen_authorized"] = authority
        with pytest.raises(ValueError, match="atomically"):
            load_spatial_sketch_contract(_write(tmp_path, bad, f"bad-{status}.json"))

    admission_first = _document()
    admission_first["execution"]["tune_screen_review_status"] = "pending_independent_review"
    admission_first["execution"]["tune_screen_authorized"] = False
    admission_first["execution"]["admission_review_status"] = "go"
    admission_first["execution"]["admission_authorized"] = True
    with pytest.raises(ValueError, match="before the tune screen"):
        load_spatial_sketch_contract(_write(tmp_path, admission_first, "admission-first.json"))


@pytest.mark.parametrize(
    ("section", "key", "replacement"),
    [
        ("protocol", "mailbox_delay_steps", 0),
        ("protocol", "listen_window_us", 100_000),
        ("protocol", "sink_decoder_compute_tier", "tiny"),
        ("direct_candidates", 0, None),
        ("candidate_selection", "minimum_relative_mse_gain", 0.14),
        ("causal_contract", "same_cut_controls", "reuse_old_scores"),
        ("resource_cost", "rich_compute_units", 5),
        ("direct_screen_protocol", "matched_direct_delta_q7", 13),
        ("admission_gate", "minimum_aggregate_transport_byte_reduction_vs_selected_direct", 0.0),
    ],
)
def test_scientific_mutations_fail_closed(
    tmp_path: Path, section: str, key: str | int, replacement: object,
) -> None:
    document = _document()
    if section == "direct_candidates":
        document[section].pop(int(key))
    else:
        document[section][key] = replacement
    with pytest.raises(ValueError):
        load_spatial_sketch_contract(_write(tmp_path, document))


def test_seed_overlap_and_duplicate_json_keys_fail_closed(tmp_path: Path) -> None:
    overlap = _document()
    overlap["tune_cases"][0]["event_seed"] = overlap["fit_cases"][0]["event_seed"]
    with pytest.raises(ValueError, match="globally disjoint"):
        load_spatial_sketch_contract(_write(tmp_path, overlap, "overlap.json"))

    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schema":"first","schema":"second"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_spatial_sketch_contract(duplicate)


def test_tune_and_admission_outputs_cannot_alias(tmp_path: Path) -> None:
    document = _document()
    document["execution"]["admission_output_path"] = document["execution"]["tune_output_path"]
    with pytest.raises(ValueError, match="distinct"):
        load_spatial_sketch_contract(_write(tmp_path, document, "alias.json"))
