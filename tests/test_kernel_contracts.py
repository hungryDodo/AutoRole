from __future__ import annotations

import pytest

from autorole.hardware.compute_graph import DeployGraph, OpSpec, TensorSpec
from autorole.hardware.kernel_contracts import (
    AliasPolicy,
    evaluate_output_alias,
    kernel_alias_contract,
)


def _alias_graph(
    kernel_id: str,
    *,
    input_shape: tuple[int, ...] = (8,),
    output_shape: tuple[int, ...] = (8,),
    input_dtype: str = "int8",
    output_dtype: str = "int8",
    later_input_use: bool = False,
    attrs: dict[str, int | str | bool] | None = None,
) -> DeployGraph:
    ops = [
        OpSpec("produce", "source", outputs=("input",)),
        OpSpec(
            "candidate",
            "candidate",
            inputs=("input",),
            outputs=("output",),
            kernel_id=kernel_id,
            attrs=attrs or {},
        ),
    ]
    if later_input_use:
        ops.append(OpSpec("later_consumer", "sink", inputs=("input",)))
    return DeployGraph(
        tensors=(
            TensorSpec("input", input_shape, dtype=input_dtype),
            TensorSpec("output", output_shape, dtype=output_dtype),
        ),
        ops=tuple(ops),
        graph_outputs=("output",),
    )


@pytest.mark.parametrize(
    "kernel_id",
    ["dense_q7", "scalar_q7", "direct_smlad_q7", "cmsis_nn_s8_tiled"],
)
def test_dense_kernels_never_allow_input_output_alias(kernel_id: str) -> None:
    decision = evaluate_output_alias(_alias_graph(kernel_id), 1, "input", "output")

    assert decision.allowed is False
    assert decision.policy is AliasPolicy.NEVER


def test_saturating_pointwise_allows_safe_last_consumer_alias() -> None:
    decision = evaluate_output_alias(
        _alias_graph("saturating_add_q7"), 1, "input", "output"
    )

    assert decision.allowed is True
    assert decision.policy is AliasPolicy.POINTWISE_LAST_USE


@pytest.mark.parametrize(
    ("changes", "reason_fragment"),
    [
        ({"later_input_use": True}, "last consumer"),
        ({"output_shape": (4,)}, "shape"),
        ({"output_dtype": "int32"}, "dtype"),
    ],
)
def test_saturating_pointwise_rejects_unsafe_alias_context(
    changes: dict[str, object], reason_fragment: str
) -> None:
    decision = evaluate_output_alias(
        _alias_graph("saturating_add_q7", **changes),  # type: ignore[arg-type]
        1,
        "input",
        "output",
    )

    assert decision.allowed is False
    assert reason_fragment in decision.reason


def test_saturating_pointwise_rejects_a_live_input_view() -> None:
    decision = evaluate_output_alias(
        _alias_graph("saturating_add_q7"),
        1,
        "input",
        "output",
        live_input_views=("input_slice",),
    )

    assert decision.allowed is False
    assert "live view" in decision.reason


@pytest.mark.parametrize(
    "kernel_id", ["conv1d_q7", "depthwise_conv1d_q7", "recurrent_q7"]
)
def test_conv_depthwise_and_recurrent_default_to_no_alias(kernel_id: str) -> None:
    contract = kernel_alias_contract(kernel_id)
    decision = evaluate_output_alias(_alias_graph(kernel_id), 1, "input", "output")

    assert contract.known is True
    assert contract.policy is AliasPolicy.NEVER
    assert decision.allowed is False


def test_unknown_kernel_fails_closed_and_ignores_candidate_inplace_attr() -> None:
    graph = _alias_graph("nas_claimed_magic", attrs={"inplace": True})

    contract = kernel_alias_contract("nas_claimed_magic")
    decision = evaluate_output_alias(graph, 1, "input", "output")

    assert contract.known is False
    assert contract.policy is AliasPolicy.NEVER
    assert decision.allowed is False
    assert "unknown kernel" in decision.reason
