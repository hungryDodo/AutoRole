import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_task_reporting import local_task_states, reporting_replay


def replay(states, *, budget=1, policy="transition", data=None, ack=None, **kwargs):
    data = np.zeros(states.shape, dtype=bool) if data is None else data
    ack = np.zeros(states.shape, dtype=bool) if ack is None else ack
    return reporting_replay(states, budget=budget, policy=policy, data_erased=data, ack_erased=ack, **kwargs)


def test_local_flags_are_causal_and_require_18_observations():
    raw = np.tile([16., 10.], (26, 1))
    raw[:7, 0] = np.nan
    flags = local_task_states(raw)
    assert flags.dtype == np.uint8
    assert np.all(flags[:23] == 0)
    assert flags[23].tolist() == [0, 1]
    assert flags[24].tolist() == [1 + 1, 1]
    changed = raw.copy()
    changed[25] = [0., 100.]
    assert np.array_equal(local_task_states(changed)[:25], flags[:25])


def test_periodic_hand_recount_delivery_ack_and_cost():
    states = np.tile(np.array([2, 2, 0], dtype=np.uint8), (4, 1))
    data, ack = np.zeros(states.shape, dtype=bool), np.zeros(states.shape, dtype=bool)
    data[2, 2], ack[1, 1] = True, True
    result = replay(states, policy="periodic", data=data, ack=ack)
    assert result["send_masks"] == [[True, False, False], [False, True, False],
                                    [False, False, True], [True, False, False]]
    assert result["delivered_masks"][1] == [False, True, False]
    assert result["ack_masks"][1] == [False, False, False]
    assert result["alarm"] == [False, True, True, True]
    expected = {
        "local_sensing_attempts": 12, "local_state_updates": 12,
        "data_tx_attempts": 4, "data_rx_successes": 3, "data_tx_bytes": 64,
        "data_rx_bytes": 48, "ack_tx_attempts": 3, "ack_rx_successes": 2,
        "ack_tx_bytes": 33, "ack_rx_bytes": 22, "source_ack_listen_slots": 4,
        "sink_data_listen_slots": 4,
    }
    assert all(result["cost"][key] == value for key, value in expected.items())
    assert result["cost"]["data_losses"] == 1
    assert result["cost"]["ack_losses"] == 1
    assert result["cost"]["ack_timeouts"] == 2
    assert result["cost"]["data_tx_payload_bytes"] == 32
    assert result["cost"]["ack_tx_header_bytes"] == 24
    assert result["cost"]["relay_transmissions"] == 0
    assert result["sequence_numbers"][3][0] == 1
    assert result["wire"]["data_frame_bytes"] == 16
    assert result["wire"]["ack_frame_bytes"] == 11


def test_ack_loss_retries_even_when_receiver_has_data():
    states = np.full((6, 2), 2, dtype=np.uint8)
    ack = np.zeros(states.shape, dtype=bool)
    ack[0, 0] = True
    received = replay(states, ack=ack)
    data = np.zeros(states.shape, dtype=bool)
    data[0, 0] = True
    lost = replay(states, data=data)
    assert received["cache_states"][0][0] == 2
    assert lost["cache_states"][0][0] == 0
    assert received["send_masks"][2][0] and lost["send_masks"][2][0]
    assert not received["send_masks"][4][0]
    assert received["sequence_numbers"][2][0] == 1


def test_pending_ack_forces_current_state_after_aba_with_or_without_delivery():
    states = np.ones((6, 2), dtype=np.uint8)
    states[2, 0] = 2
    ack_lost = np.zeros(states.shape, dtype=bool)
    ack_lost[2, 0] = True
    data_lost = np.zeros(states.shape, dtype=bool)
    data_lost[2, 0] = True
    received = replay(states, ack=ack_lost)
    lost = replay(states, data=data_lost)
    assert received["cache_states"][2][0] == 2
    assert lost["cache_states"][2][0] == 1
    assert received["send_masks"][4][0] and lost["send_masks"][4][0]
    assert received["cache_states"][4][0] == lost["cache_states"][4][0] == 1


def test_expiry_before_delivery_and_heartbeat():
    states = np.full((7, 2), 2, dtype=np.uint8)
    changed_only = replay(states, budget=2)
    heartbeat = replay(states, budget=2, policy="transition_heartbeat")
    assert changed_only["receiver_ages"][5] == [5, 5]
    assert changed_only["receiver_ages"][6] == [-1, -1]
    assert not changed_only["alarm"][6]
    assert heartbeat["send_masks"][6] == [True, True]
    assert heartbeat["receiver_ages"][6] == [0, 0]
    assert heartbeat["alarm"][6]


def test_own_schedule_and_prefix_do_not_depend_on_other_or_future_states():
    states = np.ones((12, 3), dtype=np.uint8)
    baseline = replay(states, policy="transition_heartbeat")
    other = states.copy()
    other[:, 1:] = 2
    altered = replay(other, policy="transition_heartbeat")
    assert [row[0] for row in baseline["send_masks"]] == [row[0] for row in altered["send_masks"]]
    future = states.copy()
    future[5:] = 2
    later = replay(future, policy="transition_heartbeat")
    for key in ("send_masks", "delivered_masks", "ack_masks", "cache_states", "receiver_ages", "alarm"):
        assert baseline[key][:5] == later[key][:5]


def test_erasure_at_current_slot_is_unknown_when_send_is_chosen():
    states = np.full((6, 2), 2, dtype=np.uint8)
    plain = replay(states)
    for name in ("data", "ack"):
        tape = np.zeros(states.shape, dtype=bool)
        tape[0, 0] = True
        result = replay(states, **{name: tape})
        assert result["send_masks"][0] == plain["send_masks"][0]
        assert result["send_masks"][2][0]


@pytest.mark.parametrize("change", ["dtype", "flag", "empty", "nodes", "clock", "budget_zero",
                                   "budget_large", "budget_bool", "policy", "data_shape",
                                   "ack_dtype", "heartbeat", "expiry"])
def test_invalid_reporting_inputs(change):
    states = np.zeros((3, 2), dtype=np.uint8)
    kwargs = dict(budget=1, policy="periodic", data_erased=np.zeros((3, 2), bool),
                  ack_erased=np.zeros((3, 2), bool))
    if change == "dtype": states = states.astype(int)
    if change == "flag": states[0, 0] = 3
    if change == "empty": states = states[:0]
    if change == "nodes": states = np.zeros((3, 1), dtype=np.uint8)
    if change == "clock": states = np.broadcast_to(np.zeros((1, 2), dtype=np.uint8), (2**32 + 1, 2))
    if change == "budget_zero": kwargs["budget"] = 0
    if change == "budget_large": kwargs["budget"] = 3
    if change == "budget_bool": kwargs["budget"] = True
    if change == "policy": kwargs["policy"] = "other"
    if change == "data_shape": kwargs["data_erased"] = np.zeros((3, 1), bool)
    if change == "ack_dtype": kwargs["ack_erased"] = np.zeros((3, 2), int)
    if change == "heartbeat": kwargs["heartbeat"] = 0
    if change == "expiry": kwargs["expiry"] = 0
    with pytest.raises(ValueError):
        reporting_replay(states, **kwargs)


@pytest.mark.parametrize("raw", [np.array([[float("inf")]]), np.array([[1j]]), np.empty((0, 2))])
def test_invalid_local_values(raw):
    with pytest.raises(ValueError):
        local_task_states(raw)


def _trace(values):
    from datetime import datetime, timedelta
    from types import SimpleNamespace

    return SimpleNamespace(values=values, observed=np.isfinite(values), node_ids=tuple(range(values.shape[1])),
                           timestamps_gmt=tuple(datetime(2022, 1, 1) + timedelta(hours=i) for i in range(len(values))))


def test_local_flags_match_who_truth_at_threshold_and_missingness():
    from autorole.data.epa_aqs_pm25_event_profile import who_rolling_label

    values = np.full((30, 3), 15.)
    values[:6, 0] = np.nan
    values[:, 1] = np.nextafter(15., 0.)
    values[:, 2] = np.nextafter(15., np.inf)
    trace = _trace(values)
    truth = who_rolling_label(trace, threshold=15., window=24, minimum_observed=18, minimum_nodes=2)
    flags = local_task_states(values)
    assert np.array_equal(flags != 0, truth.node_valid)
    assert np.array_equal(flags == 2, truth.node_valid & (truth.severity >= 1.))


def test_evaluation_paired_seeds_cold_truth_and_costs():
    from autorole.data.epa_aqs_pm25_task_reporting import evaluate_reporting

    values = np.full((40, 2), 20.)
    result = evaluate_reporting(_trace(values), _trace(values), budget=2, seeds=(4, 5),
                                erasure_probabilities=(0., .2))
    for phase in result["phases"].values():
        assert len(phase["rows"]) == 12 and len(phase["comparisons"]) == 8
        assert phase["truth_valid"][:24] == [False] * 24
        assert phase["no_message"]["fn"] == 16
        assert phase["no_message"]["data_tx_bytes"] == 0
        assert phase["no_message"]["local_sensing_attempts"] == 80
        assert phase["all_report_ideal_unmatched_budget"]["fn"] == 0
        zero = [r for r in phase["rows"] if r["policy"] == "periodic" and r["erasure_probability"] == 0.]
        assert zero[0]["send_masks"] == zero[1]["send_masks"]
        assert zero[0]["delivered_masks"] == zero[1]["delivered_masks"]
        assert zero[0]["fn"] == zero[0]["fp"] == 0
        assert zero[0]["episodes"]["left_censored_segments"] == 1
        assert all(row["cache_states"][0] == [0, 0] for row in phase["rows"])
        assert all(row["cost"]["sink_data_listen_slots"] == 80 for row in phase["rows"])


@pytest.mark.parametrize("probabilities", [(-.1,), (1.1,), (float("nan"),), (0., 0.)])
def test_evaluation_rejects_invalid_probabilities(probabilities):
    from autorole.data.epa_aqs_pm25_task_reporting import evaluate_reporting

    trace = _trace(np.full((30, 2), 15.))
    with pytest.raises(ValueError):
        evaluate_reporting(trace, trace, budget=2, erasure_probabilities=probabilities)
