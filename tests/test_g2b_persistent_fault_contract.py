from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys

import pytest

import autorole.experiment.g2b_persistent_fault_contract as contract_module
from autorole.experiment.g2b_persistent_fault_contract import (
    CONTRACT_PATH,
    EXPECTED_CONTRACT_SHA256,
    EXPECTED_SEMANTIC_SHA256,
    EXACT_MAPPING_KEYS,
    derive_stream_seed,
    load_g2b_contract,
    reference_motion_step,
    validate_g2b_contract,
)


def _contract() -> dict:
    return load_g2b_contract(CONTRACT_PATH)["contract"]


def _mapping_at(contract: dict, path: str) -> dict:
    value = contract
    for token in path.split(".")[1:]:
        if token.endswith("[]"):
            value = value[token[:-2]][0]
        else:
            value = value[token]
    return value


def test_canonical_contract_is_frozen_design_only() -> None:
    report = load_g2b_contract(CONTRACT_PATH)

    assert report["contract_sha256"] == EXPECTED_CONTRACT_SHA256
    assert report["semantic_sha256"] == EXPECTED_SEMANTIC_SHA256
    assert report["execute_authorized"] is False
    assert report["ready_to_execute"] is False
    assert report["node_ids"] == [0, 1, 2, 3, 4]
    assert report["allowed_hops"] == [0, 1, 2, 3]
    assert report["formal_seeds"] == [7, 13, 23, 31, 47]
    assert report["s3_access"] == "forbidden"
    assert report["s4_access"] == "forbidden"


def test_dry_cli_is_read_only_and_has_no_execute_flag(tmp_path: Path) -> None:
    script = Path("scripts/validate_g2b_persistent_fault_contract.py")
    repo = Path.cwd()
    before_status = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z"],
        cwd=repo,
        check=True,
        capture_output=True,
    ).stdout
    completed = subprocess.run(
        [sys.executable, str(script), "--contract", str(CONTRACT_PATH)],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert completed.returncode == 0, completed.stderr
    assert '"execute_authorized": false' in completed.stdout
    assert '"ready_to_execute": false' in completed.stdout
    after_status = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z"],
        cwd=repo,
        check=True,
        capture_output=True,
    ).stdout
    assert after_status == before_status
    assert set(tmp_path.iterdir()) == set()

    rejected = subprocess.run(
        [sys.executable, str(script), "--execute"],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert rejected.returncode == 2
    assert "unrecognized arguments: --execute" in rejected.stderr
    assert subprocess.run(
        ["git", "status", "--porcelain=v1", "-z"],
        cwd=repo,
        check=True,
        capture_output=True,
    ).stdout == before_status


def test_copy_raw_change_duplicate_key_and_yaml_alias_fail_closed(tmp_path: Path) -> None:
    copied = tmp_path / CONTRACT_PATH.name
    copied.write_bytes(CONTRACT_PATH.read_bytes())
    with pytest.raises(ValueError, match="canonical contract path"):
        load_g2b_contract(copied)

    changed = tmp_path / "changed.yaml"
    changed.write_text(
        CONTRACT_PATH.read_text(encoding="utf-8").replace(
            "execute_authorized: false", "execute_authorized: true", 1
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256"):
        load_g2b_contract(
            changed, require_canonical_path=False, require_expected_sha=True
        )

    duplicate = tmp_path / "duplicate.yaml"
    duplicate.write_text("schema: one\nschema: two\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate YAML key"):
        load_g2b_contract(
            duplicate, require_canonical_path=False, require_expected_sha=False
        )

    alias = tmp_path / "alias.yaml"
    alias.write_text("schema: &x one\ncopy: *x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="aliases are forbidden"):
        load_g2b_contract(alias, require_canonical_path=False, require_expected_sha=False)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda c: c["execution"].update(execute_authorized=True), "execute_authorized"),
        (lambda c: c["topology"].update(policy_graph_mutable=True), "static"),
        (
            lambda c: c["topology"].update(neighbor_reselection_on_fault=True),
            "neighbor",
        ),
        (lambda c: c["routing"].update(allowed_hops=[0, 1]), "hop"),
        (lambda c: c["routing"].update(blind_hop_penalty=0.1), "blind hop"),
        (
            lambda c: c["routing"].update(path_rule="actor_selects_any_path"),
            "path rule",
        ),
        (
            lambda c: c["observability"]["actor_forbidden_inputs"].remove(
                "global_fault_label"
            ),
            "forbidden actor",
        ),
        (
            lambda c: c["observability"]["actor_inputs"].append("current_ack"),
            "actor inputs",
        ),
        (
            lambda c: c["observability"]["critic_forbidden_inputs"].remove(
                "global_fault_label"
            ),
            "critic",
        ),
        (
            lambda c: c["headroom_preflight"].update(
                candidate="fault_label_oracle"
            ),
            "headroom",
        ),
        (
            lambda c: c["cost_model"].update(
                charged_components=["tx_byte_hop", "latency_us"]
            ),
            "charged components",
        ),
        (
            lambda c: c["schedules"].update(
                matched_across_all_methods_and_baselines=False
            ),
            "matched schedules",
        ),
        (
            lambda c: c["faults"].update(
                matched_fault_schedule_hash_required=False
            ),
            "fault schedule hash",
        ),
        (
            lambda c: c["headroom_preflight"].update(
                same_scenes_faults_graph_paths_and_budget=False
            ),
            "headroom matched",
        ),
        (
            lambda c: c["cost_model"].update(
                latency_is_end_to_end_decision_latency=False
            ),
            "latency",
        ),
        (
            lambda c: c["headroom_preflight"].update(pass_rule="any_conjunct"),
            "headroom pass rule",
        ),
        (
            lambda c: c["gates"].update(pass_rule="any_conjunct"),
            "formal pass rule",
        ),
        (lambda c: c["schedules"].update(formal_seeds=[7]), "formal seeds"),
        (
            lambda c: c["workload"]["sealed_namespaces"].remove("S4"),
            "S3/S4",
        ),
        (
            lambda c: c["stop_kill"]["kill_if"].remove(
                "headroom_preflight_fails_any_conjunct"
            ),
            "headroom kill",
        ),
        (
            lambda c: c["claims"]["allowlist"].append("learned_recovery_result"),
            "claim",
        ),
    ],
)
def test_semantic_attacks_fail_closed(mutation, message: str) -> None:
    contract = deepcopy(_contract())
    mutation(contract)
    with pytest.raises(ValueError, match=message):
        validate_g2b_contract(contract)


@pytest.mark.parametrize("schema_path", sorted(EXACT_MAPPING_KEYS))
def test_every_nested_mapping_rejects_unknown_and_missing_keys(
    schema_path: str,
) -> None:
    contract = _contract()
    mapping = _mapping_at(contract, schema_path)

    extra = deepcopy(contract)
    _mapping_at(extra, schema_path)["unexpected"] = True
    with pytest.raises(ValueError, match="unexpected keys"):
        validate_g2b_contract(extra)

    missing = deepcopy(contract)
    target = _mapping_at(missing, schema_path)
    target.pop(next(iter(mapping)))
    with pytest.raises(ValueError, match="unexpected keys"):
        validate_g2b_contract(missing)


def test_headroom_is_actor_legal_and_not_an_oracle() -> None:
    contract = _contract()
    headroom = contract["headroom_preflight"]
    assert headroom["candidate"] == "causal_ack_mask_ewma"
    assert headroom["uses_only_actor_inputs"] is True
    assert headroom["uses_fault_labels"] is False
    assert headroom["uses_future_ack"] is False
    assert headroom["uses_oracle_schedule"] is False
    assert headroom["same_scenes_faults_graph_paths_and_budget"] is True
    assert headroom["pass_rule"] == "all_conjuncts"


def test_costs_charge_realized_multihop_without_hop_count_penalty() -> None:
    contract = _contract()
    routing = contract["routing"]
    cost = contract["cost_model"]
    assert routing["allowed_hops"] == [0, 1, 2, 3]
    assert routing["blind_hop_penalty"] is None
    assert cost["charged_components"] == [
        "tx_byte_hop",
        "rx_byte_hop",
        "listen_time_us",
        "retry_attempt",
        "decision_latency_us",
        "compute_cycles",
        "sense_operation",
        "role_switch_l1",
    ]
    assert cost["tx_counts_every_attempt_header_and_payload"] is True
    assert cost["rx_counts_delivered_bytes_per_receiver"] is True
    assert cost["retry_is_diagnostic_not_duplicate_energy"] is True


def test_topology_is_fixed_even_when_faults_make_links_unavailable() -> None:
    contract = _contract()
    topology = contract["topology"]
    assert topology["mode"] == "one_preregistered_static_policy_graph"
    assert topology["graph_semantics"] == "deployment_assumption_not_physical_evidence"
    assert topology["policy_graph_mutable"] is False
    assert topology["neighbor_reselection_on_fault"] is False
    assert topology["registered_edges_remain_during_fault"] is True
    assert topology["node_ids"] == [0, 1, 2, 3, 4]
    assert topology["edges"] == [[0, 1], [1, 2], [2, 4], [1, 3], [3, 4]]
    assert topology["edge_direction"] == "bidirectional"
    assert topology["same_graph_all_methods_seeds_and_budgets"] is True


def test_actor_actions_and_critic_inputs_are_exactly_frozen() -> None:
    contract = _contract()
    assert contract["methods"]["action_heads"] == [
        "sense",
        "query",
        "respond",
        "relay",
        "fuse",
        "role",
    ]
    assert contract["observability"]["critic_inputs"] == [
        "all_nodes_local_sensor_value",
        "all_nodes_local_sensor_mask",
        "all_nodes_local_recurrent_state",
        "all_nodes_prior_received_messages",
        "all_nodes_prior_message_age",
        "all_nodes_prior_local_tx_outcome",
        "all_nodes_delayed_ack_t_minus_1_or_older",
        "all_nodes_local_clock_phase",
        "all_nodes_own_previous_executed_action",
        "fixed_graph_and_neighbor_ids",
        "past_realized_cost_budget_state",
    ]


def test_canonical_path_table_is_concrete_hash_bound_and_covers_h0_to_h3() -> None:
    routing = _contract()["routing"]
    assert routing["path_rule"] == "fixed_allowlist_actor_controls_query_respond_relay_only"
    assert routing["path_table"] == [
        {"path_id": "p4", "source": 4, "destination": 4, "hops": 0, "nodes": [4]},
        {"path_id": "p24", "source": 2, "destination": 4, "hops": 1, "nodes": [2, 4]},
        {"path_id": "p34", "source": 3, "destination": 4, "hops": 1, "nodes": [3, 4]},
        {"path_id": "p124", "source": 1, "destination": 4, "hops": 2, "nodes": [1, 2, 4]},
        {"path_id": "p134", "source": 1, "destination": 4, "hops": 2, "nodes": [1, 3, 4]},
        {"path_id": "p0124", "source": 0, "destination": 4, "hops": 3, "nodes": [0, 1, 2, 4]},
        {"path_id": "p0134", "source": 0, "destination": 4, "hops": 3, "nodes": [0, 1, 3, 4]},
    ]
    assert len(routing["path_table_sha256"]) == 64


def test_generator_and_fault_severity_are_numerically_complete() -> None:
    contract = _contract()
    generator = contract["workload"]["generator"]
    assert generator == {
        "rng": "numpy_pcg64dxsm",
        "dtype": "float64",
        "seed_payload_formula": "utf8_contract_id_then_00_then_uint64le_formal_seed_then_uint64le_episode_id_then_00_then_ascii_stream_name",
        "seed_digest_rule": "sha256_payload_first_8_bytes_as_uint64_little_endian",
        "seed_phase_domains": [
            "preflight=seeds_101_103_107_episode_ids_0_through_31",
            "formal=seeds_7_13_23_31_47_episode_ids_0_through_639",
        ],
        "stream_names": ["scene", "noise", "mask", "fault", "link", "policy"],
        "stream_draw_index_order": [
            "scene=initial_x_initial_y_initial_heading_then_heading_innovation_by_step",
            "noise=node_then_step_then_channel",
            "mask=node_then_step",
            "fault=class_then_target",
            "link=canonical_edge_then_path_table_then_frame_then_retry_attempt",
            "policy=node_then_step",
        ],
        "episode_seed_rule": "keyed_per_stream_no_shared_episode_rng_state",
        "stream_partition": "scene_noise_mask_fault_link_policy_disjoint_named_streams",
        "coordinate_bounds": [0.0, 1.0],
        "node_positions": [[0.10, 0.50], [0.30, 0.50], [0.65, 0.80], [0.65, 0.20], [0.90, 0.50]],
        "initial_position_distribution": "uniform_xy",
        "initial_heading_distribution": "uniform_minus_pi_to_pi",
        "speed_units_per_step": 0.0125,
        "heading_ar_coefficient": 0.95,
        "heading_noise_std_rad": 0.05,
        "heading_update_equation": "theta_raw=0.95_times_previous_theta_plus_0.05_times_scene_heading_innovation",
        "heading_wrap_interval": "minus_pi_inclusive_pi_exclusive",
        "motion_update_order": "heading_raw_then_wrap_then_propose_xy_then_reflect_x_then_reflect_y_then_heading_from_reflected_velocity",
        "boundary_rule": "specular_reflection",
        "reflection_rule": "triangle_wave_period_2_repeated_overshoot_x_before_y_corner_flips_both_velocity_components",
        "event_amplitude": 1.0,
        "range_floor": 0.05,
        "range_decay_exponent": 2.0,
        "range_signal_equation": "event_amplitude_divided_by_range_floor_plus_distance_power_exponent",
        "bearing_equation": "atan2_source_minus_node_wrapped_minus_pi_to_pi",
        "noise_distribution": "independent_zero_mean_gaussian",
        "range_noise_std": 0.02,
        "bearing_noise_std_rad": 0.017453292519943295,
        "background_mask_probability": 0.02,
        "mask_draw_rule": "independent_bernoulli_per_node_and_step",
        "observation_clip": [-4.0, 4.0],
    }
    faults = contract["faults"]
    assert faults["sensor_dropout_probability"] == 1.0
    assert faults["healthy_link_delivery_probability"] == 0.98
    assert faults["impaired_link_delivery_probability"] == 0.20
    assert faults["delivery_trials_independent_by_attempt"] is True
    assert faults["maximum_retries_per_frame"] == 2
    assert faults["ack_delay_steps"] == 1
    assert faults["fault_target_rng_stream"] == "fault"


def test_keyed_seed_and_motion_reference_known_vectors() -> None:
    assert derive_stream_seed(
        "g2b_actor_observable_persistent_fault_v1", "formal", 7, 0, "scene"
    ) == 963651982669901639
    assert derive_stream_seed(
        "g2b_actor_observable_persistent_fault_v1", "formal", 47, 639, "link"
    ) == 6768104837055797321
    assert derive_stream_seed(
        "g2b_actor_observable_persistent_fault_v1", "preflight", 101, 0, "fault"
    ) == 7104157782716136941
    assert reference_motion_step(0.5, 0.5, 0.0, 0.0) == pytest.approx(
        (0.5125, 0.5, 0.0), abs=1e-15
    )
    assert reference_motion_step(0.995, 0.5, 0.0, 0.0) == pytest.approx(
        (0.9925, 0.5, -3.141592653589793), abs=1e-15
    )


@pytest.mark.parametrize(
    "args",
    [
        ("g2b_actor_observable_persistent_fault_v1", "formal", 101, 0, "scene"),
        ("g2b_actor_observable_persistent_fault_v1", "preflight", 7, 0, "scene"),
        ("g2b_actor_observable_persistent_fault_v1", "formal", 999, 0, "scene"),
        ("g2b_actor_observable_persistent_fault_v1", "preflight", 101, -1, "scene"),
        ("g2b_actor_observable_persistent_fault_v1", "preflight", 101, 32, "scene"),
        ("g2b_actor_observable_persistent_fault_v1", "formal", 7, -1, "scene"),
        ("g2b_actor_observable_persistent_fault_v1", "formal", 7, 640, "scene"),
        ("g2b_actor_observable_persistent_fault_v1", "unknown", 7, 0, "scene"),
    ],
)
def test_keyed_seed_rejects_unregistered_phase_seed_and_episode(args) -> None:
    with pytest.raises(ValueError, match="phase, seed, or episode_id"):
        derive_stream_seed(*args)


def test_vague_or_resigned_rng_contract_is_rejected(monkeypatch) -> None:
    base = _contract()
    attacks = [
        ("episode_seed_rule", "episode_rng"),
        ("seed_payload_formula", "hash_some_identifiers"),
        (
            "stream_draw_index_order",
            [
                "scene=step",
                "noise=step_then_node_then_channel",
                "mask=step_then_node",
                "fault=target_then_class",
                "link=retry_attempt_then_frame",
                "policy=step_then_node",
            ],
        ),
    ]
    for key, value in attacks:
        changed = deepcopy(base)
        changed["workload"]["generator"][key] = value
        monkeypatch.setattr(
            contract_module,
            "EXPECTED_SEMANTIC_SHA256",
            contract_module._canonical_sha(changed),
        )
        with pytest.raises(ValueError, match="generator, event, or noise"):
            validate_g2b_contract(changed)


def test_resigned_semantic_mutations_still_fail_explicit_checks(monkeypatch) -> None:
    attacks = [
        (lambda c: c["methods"].update(action_heads=["sense", "route_path"]), "action heads"),
        (lambda c: c["observability"].update(critic_inputs=[]), "critic inputs"),
        (lambda c: c["topology"].update(edge_direction="directed"), "edge direction"),
        (
            lambda c: c["topology"].update(
                same_graph_all_methods_seeds_and_budgets=False
            ),
            "same graph",
        ),
        (lambda c: c["routing"].update(path_rule="mutable"), "path rule"),
        (
            lambda c: c["routing"]["path_table"][0].update(nodes=[0]),
            "canonical h0..h3 path table",
        ),
        (lambda c: c["execution"].update(forbidden_entrypoints=[]), "forbidden entrypoints"),
        (
            lambda c: c["faults"].update(matched_fault_schedule_hash_required=False),
            "matched fault schedule hash",
        ),
        (
            lambda c: c["headroom_preflight"].update(
                same_scenes_faults_graph_paths_and_budget=False
            ),
            "headroom matched",
        ),
        (
            lambda c: c["cost_model"].update(
                latency_is_end_to_end_decision_latency=False
            ),
            "latency",
        ),
        (
            lambda c: c["gates"].update(pass_rule="any_conjunct"),
            "formal pass rule",
        ),
        (
            lambda c: c["workload"].update(event_process="outcome_tuned"),
            "workload frozen section",
        ),
        (
            lambda c: c["workload"]["generator"].update(speed_units_per_step=0.5),
            "generator, event, or noise",
        ),
        (
            lambda c: c["faults"].update(impaired_link_delivery_probability=0.9),
            "fault severity or link probabilities",
        ),
        (
            lambda c: c["headroom_preflight"].update(ewma_alpha=0.9),
            "headroom/preflight frozen section",
        ),
        (
            lambda c: c["methods"]["action_head_semantics"].append("route=forbidden"),
            "methods frozen section",
        ),
        (
            lambda c: c["baselines"]["required"].pop(),
            "baseline definitions",
        ),
        (
            lambda c: c["schedules"].update(training_episode_ids="range_0_999"),
            "schedules frozen section",
        ),
        (
            lambda c: c["stop_kill"].update(stop_after="until_pass"),
            "stop/kill frozen section",
        ),
        (lambda c: c["claims"].update(denylist=[]), "claim denylist"),
    ]
    base = _contract()
    for mutate, message in attacks:
        changed = deepcopy(base)
        mutate(changed)
        monkeypatch.setattr(
            contract_module,
            "EXPECTED_SEMANTIC_SHA256",
            contract_module._canonical_sha(changed),
        )
        with pytest.raises(ValueError, match=message):
            validate_g2b_contract(changed)
