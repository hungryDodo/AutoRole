"""Frozen controlled gate for causal local link-reliability routing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.kaist_dropout_model import (
    fit_q7_bid_calibration,
    fit_ridge,
    macro_rmse,
    predict_ridge,
    quantize_bid_q7,
)
from autorole.train.switched_reliability_model import (
    ReliabilityEpisode,
    ReliabilityGeneratorConfig,
    bidder_feature,
    episode_trace_sha256,
    generate_reliability_split,
    local_feature,
    reporter_nodes,
    reporter_pairs,
)
from autorole.train.switched_reliability_reporting import budget_report, scientific_flags


PASS_ACTION = "allow_indoor_fire_gate_after_q7_bidder_parity"
FAIL_ACTION = "stop_synthetic_route_and_diagnose_generator_or_bidder"


@dataclass(frozen=True)
class SwitchedReliabilityConfig:
    generator: ReliabilityGeneratorConfig = field(default_factory=ReliabilityGeneratorConfig)
    train_episode_ids: tuple[int, ...] = tuple(range(32))
    validation_episode_ids: tuple[int, ...] = tuple(range(64, 80))
    reserved_test_episode_ids: tuple[int, ...] = tuple(range(80, 96))
    ack_history_steps: int = 16
    ewma_alpha: float = 0.25
    decoder_ridge: float = 0.001
    local_ridge: float = 0.001
    bidder_ridge: float = 0.001
    single_ack_auroc_max: float = 0.65
    causal_ewma_auroc_min: float = 0.75
    hidden_over_reference_min: float = 0.15
    ewma_over_reference_min: float = 0.10
    learned_over_reference_min: float = 0.08
    learned_ewma_margin: float = 0.02
    validation_wins_min: int = 12
    switch_gain_min: float = 0.10
    shuffle_retained_gain_max: float = 0.50
    clock_gain_max: float = 0.02
    occupancy_spread_max: float = 0.05

    def validate(self) -> None:
        if self != type(self)():
            raise ValueError("switched-reliability config must match frozen v1")
        self.generator.validate()


def _target_one_hot(target: int) -> np.ndarray:
    values = np.zeros(5, dtype=np.float64)
    values[int(target)] = 1.0
    return values


def _decoder_feature(
    episode: ReliabilityEpisode, step: int, pair: tuple[int, int]
) -> np.ndarray:
    target = episode.local.target_node
    candidates = reporter_nodes(target)
    slots = {node: index for index, node in enumerate(candidates)}
    payload = np.zeros((5, 3), dtype=np.float64)
    selected = np.zeros(5, dtype=np.float64)
    delivered = np.zeros(5, dtype=np.float64)
    for node in pair:
        selected[node] = 1.0
        slot = slots[node]
        if episode.private.payload_success[step, slot]:
            delivered[node] = 1.0
            payload[node] = episode.local.sensor[step, slot]
    history = episode.private.target_observation[32:64]
    target_one_hot = _target_one_hot(target)
    interaction = np.outer(target_one_hot, payload.reshape(-1))
    return np.concatenate(
        (
            history.reshape(-1),
            payload.reshape(-1),
            selected,
            delivered,
            target_one_hot,
            interaction.reshape(-1),
            [(step - 64 + 1) / 64.0],
        )
    )


def _decoder_rows(episodes: tuple[ReliabilityEpisode, ...]):
    design, target = [], []
    for episode in episodes:
        for step in range(64, 128):
            for pair in reporter_pairs(episode.local.target_node):
                design.append(_decoder_feature(episode, step, pair))
                target.append(episode.private.target_truth[step])
    return np.asarray(design), np.asarray(target)


def _rank_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=bool)
    x = np.asarray(scores, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and x[order[stop]] == x[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    positives = int(np.count_nonzero(y))
    negatives = len(y) - positives
    if not positives or not negatives:
        raise ValueError("reliability AUROC needs both hidden states")
    return float((ranks[y].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def _observability_audit(
    episodes: tuple[ReliabilityEpisode, ...], config: SwitchedReliabilityConfig
) -> dict[str, float]:
    labels, single, ewma_scores = [], [], []
    initial = float(
        np.mean([episode.local.heartbeat_success.mean() for episode in episodes])
    )
    for episode in episodes:
        state = np.full(4, initial, dtype=np.float64)
        for step in range(128):
            if step >= 64:
                labels.extend(episode.private.hidden_good[step].tolist())
                single.extend(episode.local.heartbeat_success[step - 1].astype(float).tolist())
                ewma_scores.extend(state.tolist())
            state = (1.0 - config.ewma_alpha) * state + config.ewma_alpha * episode.local.heartbeat_success[step]
    return {
        "single_prior_ack_auroc": _rank_auc(np.asarray(labels), np.asarray(single)),
        "causal_ewma_auroc": _rank_auc(np.asarray(labels), np.asarray(ewma_scores)),
        "train_ack_initialization": initial,
    }


def _occupancy_spreads(episodes: tuple[ReliabilityEpisode, ...]) -> dict[str, object]:
    good = np.zeros(5, dtype=np.int64)
    eligible = np.zeros(5, dtype=np.int64)
    conditional_good = np.zeros((5, 5), dtype=np.int64)
    conditional_eligible = np.zeros((5, 5), dtype=np.int64)
    for episode in episodes:
        candidates = reporter_nodes(episode.local.target_node)
        for slot, node in enumerate(candidates):
            good[node] += int(np.count_nonzero(episode.private.hidden_good[64:128, slot]))
            eligible[node] += 64
            conditional_good[episode.local.target_node, node] += int(
                np.count_nonzero(episode.private.hidden_good[64:128, slot])
            )
            conditional_eligible[episode.local.target_node, node] += 64
    observed = eligible > 0
    fractions = good[observed] / eligible[observed]
    conditional = {}
    for target in range(5):
        available = conditional_eligible[target] > 0
        values = conditional_good[target, available] / conditional_eligible[target, available]
        conditional[str(target)] = float(values.max() - values.min())
    return {
        "global": float(fractions.max() - fractions.min()),
        "by_target": conditional,
        "max_target_conditional": max(conditional.values()),
    }


def _fit_models(train: tuple[ReliabilityEpisode, ...], config: SwitchedReliabilityConfig):
    local_x, local_y, bidder_x, bidder_y = [], [], [], []
    for episode in train:
        for step in range(64, 128):
            local_x.append(local_feature(episode, step))
            local_y.append(episode.private.target_truth[step])
            for slot in range(4):
                bidder_x.append(bidder_feature(episode, step, slot, config.ack_history_steps))
                probability = episode.private.delivery_probability[step, slot]
                bidder_y.append(np.log(probability / (1.0 - probability)))
    decoder_x, decoder_y = _decoder_rows(train)
    local = fit_ridge(np.asarray(local_x), np.asarray(local_y), config.local_ridge)
    bidder = fit_ridge(np.asarray(bidder_x), np.asarray(bidder_y), config.bidder_ridge)
    decoder = fit_ridge(decoder_x, decoder_y, config.decoder_ridge)
    calibration = fit_q7_bid_calibration(predict_ridge(np.asarray(bidder_x), bidder))
    return local, bidder, decoder, calibration


def _fit_train_controls(
    train: tuple[ReliabilityEpisode, ...], config: SwitchedReliabilityConfig
):
    pair_error = {(target, pair): 0.0 for target in range(5) for pair in reporter_pairs(target)}
    clock_error = {
        (target, age, pair): 0.0
        for target in range(5)
        for age in range(64)
        for pair in reporter_pairs(target)
    }
    for fold in range(5):
        fit = tuple(ep for ep in train if (ep.episode_id // 5) % 5 != fold)
        held = tuple(ep for ep in train if (ep.episode_id // 5) % 5 == fold)
        decoder = fit_ridge(*_decoder_rows(fit), config.decoder_ridge)
        for episode in held:
            target = episode.local.target_node
            for step in range(64, 128):
                truth = episode.private.target_truth[step]
                for pair in reporter_pairs(target):
                    prediction = predict_ridge(_decoder_feature(episode, step, pair), decoder)[0]
                    error = float(np.sum(np.square(prediction - truth)))
                    pair_error[(target, pair)] += error
                    clock_error[(target, step - 64, pair)] += error
    static = {
        target: min(reporter_pairs(target), key=lambda pair: (pair_error[(target, pair)], pair))
        for target in range(5)
    }
    clock = {
        (target, age): min(
            reporter_pairs(target), key=lambda pair: (clock_error[(target, age, pair)], pair)
        )
        for target in range(5)
        for age in range(64)
    }
    return static, clock


def _top_pair(candidates: tuple[int, ...], scores: np.ndarray) -> tuple[int, int]:
    ranked = sorted(zip(candidates, np.asarray(scores).tolist()), key=lambda row: (-row[1], row[0]))
    return tuple(sorted(node for node, _ in ranked[:2]))


def _prediction(
    episode: ReliabilityEpisode,
    step: int,
    pair: tuple[int, int],
    decoder: np.ndarray,
) -> np.ndarray:
    return predict_ridge(_decoder_feature(episode, step, pair), decoder)[0]


def _evaluate(
    episodes: tuple[ReliabilityEpisode, ...],
    config: SwitchedReliabilityConfig,
    local: np.ndarray,
    bidder: np.ndarray,
    decoder: np.ndarray,
    calibration: dict[str, float],
    ack_initialization: float,
    static: dict[int, tuple[int, int]],
    clock: dict[tuple[int, int], tuple[int, int]],
):
    arms = ("local", "train_static", "round_robin", "causal_ewma", "learned", "state_shuffle", "clock_only", "hidden_oracle")
    targets, predictions = [], {arm: [] for arm in arms}
    episode_rows = []
    schedules = {arm: [] for arm in arms if arm != "local"}
    delivery_traces = {arm: [] for arm in arms if arm != "local"}
    by_target = {}
    for episode in episodes:
        by_target.setdefault(episode.local.target_node, []).append(episode)
    shuffle_source = {}
    for rows in by_target.values():
        for index, episode in enumerate(rows):
            shuffle_source[episode.episode_id] = rows[(index + 1) % len(rows)]
    switch_rows = []
    learned_q7_tie_steps = 0
    for episode in episodes:
        start_index = len(targets)
        state = np.full(4, ack_initialization, dtype=np.float64)
        candidates = reporter_nodes(episode.local.target_node)
        for step in range(128):
            if step >= 64:
                age = step - 64
                truth = episode.private.target_truth[step]
                targets.append(truth)
                predictions["local"].append(predict_ridge(local_feature(episode, step), local)[0])
                learned_scores = predict_ridge(
                    np.stack([bidder_feature(episode, step, slot, 16) for slot in range(4)]), bidder
                )
                learned_scores = quantize_bid_q7(learned_scores, calibration)
                learned_q7_tie_steps += int(len(set(learned_scores.tolist())) < 4)
                source = shuffle_source[episode.episode_id]
                shuffle_scores = predict_ridge(
                    np.stack([bidder_feature(source, step, slot, 16) for slot in range(4)]), bidder
                )
                shuffle_scores = quantize_bid_q7(shuffle_scores, calibration)
                pairs = {
                    "train_static": static[episode.local.target_node],
                    "round_robin": reporter_pairs(episode.local.target_node)[(episode.episode_id + age // 8) % 6],
                    "causal_ewma": _top_pair(candidates, state),
                    "learned": _top_pair(candidates, learned_scores),
                    "state_shuffle": _top_pair(candidates, shuffle_scores),
                    "clock_only": clock[(episode.local.target_node, age)],
                    "hidden_oracle": tuple(sorted(node for slot, node in enumerate(candidates) if episode.private.hidden_good[step, slot])),
                }
                for arm, pair in pairs.items():
                    predictions[arm].append(_prediction(episode, step, pair, decoder))
                    delivery = tuple(
                        int(episode.private.payload_success[step, candidates.index(node)])
                        for node in pair
                    )
                    schedules[arm].append(
                        (episode.episode_id, age, episode.local.target_node, *pair)
                    )
                    delivery_traces[arm].append(
                        (episode.episode_id, age, episode.local.target_node, *pair, *delivery)
                    )
            state = (1.0 - config.ewma_alpha) * state + config.ewma_alpha * episode.local.heartbeat_success[step]
        stop_index = len(targets)
        episode_rows.append((episode.episode_id, start_index, stop_index))
        for switch in episode.private.switch_indices:
            offset = start_index + switch - 64
            switch_rows.extend(range(offset, offset + 8))
    target_array = np.asarray(targets)
    arrays = {arm: np.asarray(rows) for arm, rows in predictions.items()}
    metrics = {arm: macro_rmse(target_array, rows) for arm, rows in arrays.items()}
    per_episode = []
    for episode_id, start, stop in episode_rows:
        per_episode.append(
            {
                "episode_id": episode_id,
                **{
                    arm: macro_rmse(target_array[start:stop], rows[start:stop])["macro_rmse"]
                    for arm, rows in arrays.items()
                },
            }
        )
    switch_index = np.asarray(switch_rows, dtype=np.int64)
    switch_window_metrics = {
        arm: macro_rmse(target_array[switch_index], rows[switch_index])
        for arm, rows in arrays.items()
    }
    delivery = {
        arm: {
            "attempted": 2 * len(rows),
            "delivered": sum(sum(row[-2:]) for row in rows),
            "zero_delivery_steps": sum(sum(row[-2:]) == 0 for row in rows),
            "one_delivery_steps": sum(sum(row[-2:]) == 1 for row in rows),
            "two_delivery_steps": sum(sum(row[-2:]) == 2 for row in rows),
        }
        for arm, rows in delivery_traces.items()
    }
    diagnostics = {
        "learned_q7_tie_steps": int(learned_q7_tie_steps),
        "switch_windows": int(len(switch_rows) // 8),
        "delivery_counts": delivery,
        "delivery_trace_sha256": {
            arm: canonical_sha256(rows) for arm, rows in delivery_traces.items()
        },
    }
    return metrics, per_episode, switch_window_metrics, schedules, diagnostics


def run_switched_reliability_gate(config: SwitchedReliabilityConfig) -> dict:
    config.validate()
    train = generate_reliability_split(config.generator, "train", config.train_episode_ids)
    audit = _observability_audit(train, config)
    train_occupancy = _occupancy_spreads(train)
    audit_passed = (
        audit["single_prior_ack_auroc"] <= config.single_ack_auroc_max
        and audit["causal_ewma_auroc"] >= config.causal_ewma_auroc_min
        and train_occupancy["max_target_conditional"] <= config.occupancy_spread_max
    )
    if not audit_passed:
        return {
            "schema": "autorole.switched-reliability-result.unbound.v1",
            "evidence_scope": "in_memory_unbound",
            "config": asdict(config),
            "train_observability": {**audit, "occupancy_spread": train_occupancy},
            "validation_generated": False,
            "passed": False,
            "unbound_outcome": "invalid_generator",
        }
    local, bidder, decoder, calibration = _fit_models(train, config)
    static, clock = _fit_train_controls(train, config)
    validation = generate_reliability_split(
        config.generator, "validation", config.validation_episode_ids
    )
    validation_occupancy = _occupancy_spreads(validation)
    metrics, episodes, switch_window_metrics, schedules, diagnostics = _evaluate(
        validation,
        config,
        local,
        bidder,
        decoder,
        calibration,
        audit["train_ack_initialization"],
        static,
        clock,
    )
    values = {arm: float(row["macro_rmse"]) for arm, row in metrics.items()}
    reference_arm = min(("local", "train_static", "round_robin"), key=lambda arm: (values[arm], arm))
    reference = values[reference_arm]
    gain = {arm: (reference - value) / reference for arm, value in values.items()}
    switch_reference = min(
        ("local", "train_static", "round_robin"),
        key=lambda arm: (switch_window_metrics[arm]["macro_rmse"], arm),
    )
    switch_base = float(switch_window_metrics[switch_reference]["macro_rmse"])
    switch_window_gain = {
        arm: (switch_base - float(row["macro_rmse"])) / switch_base
        for arm, row in switch_window_metrics.items()
    }
    wins = sum(
        row["learned"] < min(row["local"], row["train_static"], row["round_robin"])
        for row in episodes
    )
    learned_gain = gain["learned"]
    retained = gain["state_shuffle"] / learned_gain if learned_gain > 0 else None
    checks = {
        "train_observability": audit_passed,
        "validation_occupancy": validation_occupancy["max_target_conditional"]
        <= config.occupancy_spread_max,
        "hidden_headroom": gain["hidden_oracle"] >= config.hidden_over_reference_min,
        "causal_ewma": gain["causal_ewma"] >= config.ewma_over_reference_min,
        "ewma_switch_window_task_gain": switch_window_gain["causal_ewma"]
        >= config.switch_gain_min,
        "learned_gain": learned_gain >= config.learned_over_reference_min,
        "learned_vs_ewma": values["learned"] <= (1.0 + config.learned_ewma_margin) * values["causal_ewma"],
        "learned_episode_wins": wins >= config.validation_wins_min,
        "learned_switch_window_task_gain": switch_window_gain["learned"]
        >= config.switch_gain_min,
        "state_attribution": retained is not None
        and retained <= config.shuffle_retained_gain_max,
        "clock_shortcut": gain["clock_only"] <= config.clock_gain_max,
    }
    passed = all(checks.values())
    return {
        "schema": "autorole.switched-reliability-result.unbound.v1",
        "evidence_scope": "in_memory_unbound",
        "config": asdict(config),
        "train_observability": {**audit, "occupancy_spread": train_occupancy},
        "validation_generated": True,
        "validation_occupancy_spread": validation_occupancy,
        "metrics": metrics,
        "switch_window_metrics": switch_window_metrics,
        "episode_metrics": episodes,
        "reference_arm": reference_arm,
        "switch_reference_arm": switch_reference,
        "relative_gains": gain,
        "switch_window_relative_gains": switch_window_gain,
        "learned_episode_wins": int(wins),
        "shuffle_retained_gain_fraction": retained,
        "trace_sha256": {
            "train": canonical_sha256(
                [episode_trace_sha256(episode) for episode in train]
            ),
            "validation": canonical_sha256(
                [episode_trace_sha256(episode) for episode in validation]
            ),
        },
        "static_pairs_by_target": {str(key): list(value) for key, value in static.items()},
        "bid_calibration": calibration,
        "schedule_sha256": {arm: canonical_sha256(rows) for arm, rows in schedules.items()},
        "delivery_trace_sha256": diagnostics["delivery_trace_sha256"],
        "schedule_steps": {arm: len(rows) for arm, rows in schedules.items()},
        "selection_diagnostics": diagnostics,
        "budget": budget_report(),
        "scientific_flags": scientific_flags(),
        "gate_checks": checks,
        "passed": passed,
        "unbound_outcome": "pass" if passed else "fail",
    }


__all__ = [
    "FAIL_ACTION",
    "PASS_ACTION",
    "SwitchedReliabilityConfig",
    "run_switched_reliability_gate",
]
