from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from autorole.hardware.runtime_profile import RuntimeProfileCapture
from autorole.hardware.runtime_shape_benchmark import (
    SHAPES,
    summarize_shape_occupancy_matrix,
)


MESSAGE_OPERATOR = "one_layer_relu_mean_sum"


def summarize_operator_transfer_matrix(
    captures: Mapping[str, Mapping[int, Mapping[int, RuntimeProfileCapture]]],
    resources: Mapping[str, Mapping[int, Mapping[int, Mapping[str, int]]]],
) -> dict[str, Any]:
    matrix = summarize_shape_occupancy_matrix(
        captures,
        resources,
        expected_operator=MESSAGE_OPERATOR,
    )
    occupancy_one_safe: list[bool] = []
    middle_nonregression: list[bool] = []
    occupancy_six_material: list[bool] = []
    for spec in SHAPES:
        rows = matrix["shapes"][spec.label]["occupancies"]
        occupancy_one = rows["1"]["batch2_over_batch1"]
        occupancy_one_safe.append(
            occupancy_one["median_cycle_ratio"] <= 1.01
            and occupancy_one["p95_cycle_ratio"] <= 1.01
        )
        for occupancy in (2, 4):
            middle = rows[str(occupancy)]["batch2_over_batch1"]
            middle_nonregression.append(
                middle["median_cycle_ratio"] <= 1.0
                and middle["p95_cycle_ratio"] <= 1.0
            )
        occupancy_six = rows["6"]["batch2_over_batch1"]
        occupancy_six_material.append(
            occupancy_six["median_cycle_ratio"] <= 0.95
            and occupancy_six["p95_cycle_ratio"] <= 0.95
        )

    gates = {
        "one_layer_operator_bound_in_every_cell": (
            matrix["message_operator"] == MESSAGE_OPERATOR
        ),
        "exact_output_in_every_cell": matrix["gates"]["exact_output_in_every_cell"],
        "occupancy1_median_and_p95_regression_below_1_percent_all_shapes": all(
            occupancy_one_safe
        ),
        "occupancy2_and_4_median_and_p95_nonregression_all_shapes": all(
            middle_nonregression
        ),
        "occupancy6_median_and_p95_gain_at_least_5_percent_two_of_three_shapes": (
            sum(occupancy_six_material) >= 2
        ),
        "static_ram_delta_at_most_1024_bytes_every_cell": matrix["gates"][
            "static_ram_delta_at_most_1024_bytes_every_cell"
        ],
        "flash_delta_at_most_5120_bytes_every_cell": matrix["gates"][
            "flash_delta_at_most_5120_bytes_every_cell"
        ],
        "every_profiled_step_under_20_ms": matrix["gates"][
            "every_profiled_step_under_20_ms"
        ],
    }
    return {
        "matrix": matrix,
        "occupancy6_material_shape_count": sum(occupancy_six_material),
        "gates": gates,
        "primary_gate_passed": all(gates.values()),
    }


__all__ = ["MESSAGE_OPERATOR", "summarize_operator_transfer_matrix"]
