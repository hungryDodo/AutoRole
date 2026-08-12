"""Executable N0 shared-core contract.

SPEC
----
The exact frozen 3-family x 4-tier N0 roster must construct real fp32 PyTorch
modules whose trainable parameters equal the registry's closed-form shared-core
count.  The counted boundary includes sensor/message/recurrent and shared
role/action outputs; raw adapters, normalization, and dataset task heads stay
outside it.  A step consumes masked local features, prior mailbox messages,
unique prior sender IDs, and explicit recurrent state, then emits a message
plus role/action logits.

Forbidden behavior: accepting an arbitrary shape or ``exact_g`` as an N0 roster
member, reading a dataset, changing the registry, using same/future mailbox
values, leaking masked values, or making set aggregation depend on neighbor
slot order.  Exact-G is exposed only through a separately labelled adapter over
the existing ``AutoRoleCell``.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import MappingProxyType

import pytest
import torch
from torch import nn

import autorole.models.n0_candidates as n0_candidates
from autorole.experiment.multistage_n0_structure_registry import EXACT_N0_ROSTER
from autorole.models.n0_candidates import (
    EXACT_G_CONTROL_SHAPE,
    ExactGControlAdapter,
    N0CandidateSpec,
    N0CoreState,
    N0StepOutput,
    build_exact_g_control,
    build_n0_candidate,
    n0_candidate_specs,
    shared_parameter_count,
)
from autorole.utils.config import load_config


EXPECTED_COUNTS = dict(
    gru_mlp_micro=8019, gru_mlp_small=47547, gru_mlp_base=119067, gru_mlp_large=224259,
    tcn_gru_micro=9203, tcn_gru_small=44307, tcn_gru_base=119907, tcn_gru_large=233723,
    set_message_gru_micro=6059, set_message_gru_small=39163,
    set_message_gru_base=116003, set_message_gru_large=233547,
)


def _inputs(model, *, slots: int = 3):
    batch, nodes = 2, 3
    sensor = torch.randn(batch, nodes, model.hidden_dim)
    sensor_mask = torch.ones_like(sensor, dtype=torch.bool)
    mailbox = torch.randn(batch, nodes, slots, model.message_dim)
    message_mask = torch.ones(batch, nodes, slots, dtype=torch.bool)
    sender_ids = torch.arange(slots, dtype=torch.int64).view(1, 1, slots)
    sender_ids = sender_ids.expand(batch, nodes, slots).clone()
    state = model.reset_state(batch, nodes, device=sensor.device, dtype=sensor.dtype)
    return sensor, sensor_mask, mailbox, message_mask, sender_ids, state


def test_factory_matches_exact_frozen_roster_and_parameter_boundary() -> None:
    specs = n0_candidate_specs()

    assert {
        f"{family}_{tier}": count
        for family, tier, _shape, count in EXACT_N0_ROSTER
    } == EXPECTED_COUNTS
    assert tuple(specs) == tuple(EXPECTED_COUNTS)
    assert all(isinstance(spec, N0CandidateSpec) for spec in specs.values())
    for candidate_id, expected_count in EXPECTED_COUNTS.items():
        model = build_n0_candidate(candidate_id)
        assert model.candidate_id == candidate_id
        assert model.is_n0_roster_member is True
        assert shared_parameter_count(model) == expected_count
        assert sum(parameter.numel() for parameter in model.parameters()) == expected_count

        # Dataset adapters and task heads are intentionally caller-owned and
        # cannot be smuggled into the registry's shared-core count.
        raw_adapter = nn.Linear(3, model.hidden_dim)
        dataset_task_head = nn.Linear(model.hidden_dim, 2)
        composed_count = sum(
            parameter.numel()
            for module in (raw_adapter, model, dataset_task_head)
            for parameter in module.parameters()
        )
        assert composed_count > expected_count
        assert shared_parameter_count(model) == expected_count


def test_factory_is_data_and_config_io_free(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden_read(*_args, **_kwargs):
        raise AssertionError("N0 executable factory must not read files or datasets")

    monkeypatch.setattr(Path, "read_bytes", forbidden_read)
    monkeypatch.setattr(Path, "read_text", forbidden_read)
    assert [
        shared_parameter_count(build_n0_candidate(candidate_id))
        for candidate_id in EXPECTED_COUNTS
    ] == list(EXPECTED_COUNTS.values())


def test_factory_rejects_self_consistent_spec_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drift = N0CandidateSpec(
        candidate_id="gru_mlp_micro",
        family="gru_mlp",
        tier="micro",
        hidden_dim=33,
        message_dim=8,
        kernel_size=None,
        exact_shared_parameter_count=8500,
    )
    replaced = dict(n0_candidate_specs())
    replaced[drift.candidate_id] = drift
    monkeypatch.setattr(
        n0_candidates, "_N0_SPECS", MappingProxyType(replaced)
    )

    with pytest.raises(RuntimeError, match="independent exact roster"):
        build_n0_candidate(drift.candidate_id)


def test_direct_construction_reset_dtype_and_numerical_boundary() -> None:
    bad_specs = (
        N0CandidateSpec("gru_mlp_h33", "gru_mlp", "micro", 33, 8, None, 8500),
        N0CandidateSpec("gru_mlp_micro", "unknown", "micro", 32, 8, None, 8019),
    )
    for spec in bad_specs:
        with pytest.raises(ValueError, match="exact N0 roster spec"):
            n0_candidates.GruMlpCore(spec)
    model = build_n0_candidate("gru_mlp_micro")
    for dtype in (True, torch.int64):
        with pytest.raises(ValueError, match="state dtype"):
            model.reset_state(1, 1, dtype=dtype)
    sensor, mask, mailbox, mailbox_mask, ids, state = _inputs(model)
    limit = n0_candidates.N0_SAFE_INPUT_ABS_MAX
    for sign in (-1, 1):
        output, next_state = model(
            torch.full_like(sensor, sign * limit), mask, state, mailbox, mailbox_mask, ids
        )
        assert all(torch.isfinite(item).all() for item in (output.message, next_state.hidden))
        with pytest.raises(ValueError, match="safe magnitude"):
            model(torch.full_like(sensor, sign * (limit + 1)), mask, state, mailbox, mailbox_mask, ids)
    with torch.no_grad():
        model.role_head.weight.fill_(torch.inf)
    with pytest.raises(RuntimeError, match="non-finite N0 output/state"):
        model(sensor, mask, state, mailbox, mailbox_mask, ids)


@pytest.mark.parametrize("candidate_id", tuple(EXPECTED_COUNTS))
def test_forward_state_message_semantics_and_fp32_backward(candidate_id: str) -> None:
    torch.manual_seed(41)
    model = build_n0_candidate(candidate_id)
    sensor, sensor_mask, mailbox, message_mask, sender_ids, state = _inputs(model)

    output, next_state = model(
        sensor, sensor_mask, state, mailbox, message_mask, sender_ids
    )

    assert isinstance(output, N0StepOutput)
    assert output.message.shape == (*sensor.shape[:-1], model.message_dim)
    assert output.role_logits.shape == (*sensor.shape[:-1], 5)
    assert output.action_logits.shape == (*sensor.shape[:-1], 6)
    assert next_state.hidden.shape == sensor.shape
    assert all(
        tensor.dtype == torch.float32
        for tensor in (
            output.message,
            output.role_logits,
            output.action_logits,
            next_state.hidden,
        )
    )
    loss = (
        output.message.square().mean()
        + output.role_logits.square().mean()
        + output.action_logits.square().mean()
        + next_state.hidden.square().mean()
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


@pytest.mark.parametrize("candidate_id", tuple(EXPECTED_COUNTS))
def test_masks_hide_values_and_zero_mailbox_is_well_defined(candidate_id: str) -> None:
    torch.manual_seed(47)
    model = build_n0_candidate(candidate_id).eval()
    sensor, sensor_mask, mailbox, message_mask, sender_ids, state = _inputs(model)
    sensor_mask[..., 0] = False
    message_mask[..., -1] = False
    sender_ids[..., -1] = -1

    poisoned_sensor = sensor.clone()
    poisoned_sensor[..., 0] = torch.nan
    cleaned_sensor = sensor.clone()
    cleaned_sensor[..., 0] = 0
    poisoned_mailbox = mailbox.clone()
    poisoned_mailbox[..., -1, :] = torch.inf
    cleaned_mailbox = mailbox.clone()
    cleaned_mailbox[..., -1, :] = 0

    poisoned, poisoned_state = model(
        poisoned_sensor,
        sensor_mask,
        state,
        poisoned_mailbox,
        message_mask,
        sender_ids,
    )
    cleaned, cleaned_state = model(
        cleaned_sensor,
        sensor_mask,
        state,
        cleaned_mailbox,
        message_mask,
        sender_ids,
    )
    for left, right in (
        (poisoned.message, cleaned.message),
        (poisoned.role_logits, cleaned.role_logits),
        (poisoned.action_logits, cleaned.action_logits),
        (poisoned_state.hidden, cleaned_state.hidden),
    ):
        torch.testing.assert_close(left, right)

    zero_mask = torch.zeros_like(message_mask)
    zero_ids = torch.full_like(sender_ids, -1)
    arbitrary, arbitrary_state = model(
        sensor, sensor_mask, state, poisoned_mailbox, zero_mask, zero_ids
    )
    zeros, zeros_state = model(
        sensor,
        sensor_mask,
        state,
        torch.zeros_like(mailbox),
        zero_mask,
        zero_ids,
    )
    torch.testing.assert_close(arbitrary.message, zeros.message)
    torch.testing.assert_close(arbitrary_state.hidden, zeros_state.hidden)


@pytest.mark.parametrize(
    "candidate_id",
    tuple(candidate_id for candidate_id in EXPECTED_COUNTS if candidate_id.startswith("set_message_gru_")),
)
def test_set_message_family_is_neighbor_permutation_invariant(candidate_id: str) -> None:
    torch.manual_seed(53)
    model = build_n0_candidate(candidate_id).eval()
    sensor, sensor_mask, mailbox, message_mask, sender_ids, state = _inputs(
        model, slots=5
    )
    message_mask[..., 1] = False
    sender_ids[..., 1] = -1
    permutation = torch.tensor([3, 0, 4, 1, 2])

    original, original_state = model(
        sensor, sensor_mask, state, mailbox, message_mask, sender_ids
    )
    permuted, permuted_state = model(
        sensor,
        sensor_mask,
        state,
        mailbox.index_select(-2, permutation),
        message_mask.index_select(-1, permutation),
        sender_ids.index_select(-1, permutation),
    )
    torch.testing.assert_close(permuted.message, original.message, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(permuted.role_logits, original.role_logits, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(permuted.action_logits, original.action_logits, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(permuted_state.hidden, original_state.hidden, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("candidate_id", tuple(EXPECTED_COUNTS))
def test_reset_is_zero_deterministic_and_accepts_empty_mailbox(candidate_id: str) -> None:
    torch.manual_seed(59)
    model = build_n0_candidate(candidate_id).eval()
    sensor, sensor_mask, _mailbox, _message_mask, sender_ids, state = _inputs(
        model, slots=0
    )
    empty_mailbox = sensor.new_zeros((*sensor.shape[:-1], 0, model.message_dim))
    empty_mask = torch.zeros((*sensor.shape[:-1], 0), dtype=torch.bool)

    assert torch.count_nonzero(state.hidden) == 0
    if model.family == "tcn_gru":
        assert state.temporal is not None
        assert torch.count_nonzero(state.temporal) == 0
    else:
        assert state.temporal is None

    first, first_state = model(
        sensor, sensor_mask, state, empty_mailbox, empty_mask, sender_ids
    )
    repeat_state = model.reset_state(2, 3, device=sensor.device, dtype=sensor.dtype)
    repeat, repeat_next = model(
        sensor,
        sensor_mask,
        repeat_state,
        empty_mailbox,
        empty_mask,
        sender_ids,
    )
    torch.testing.assert_close(first.message, repeat.message)
    torch.testing.assert_close(first_state.hidden, repeat_next.hidden)
    assert torch.isfinite(first_state.hidden).all()


def test_tcn_is_causal_at_the_step_interface() -> None:
    torch.manual_seed(61)
    model = build_n0_candidate("tcn_gru_micro").eval()
    state = model.reset_state(1, 1)
    sensor_t0 = torch.randn(1, 1, model.hidden_dim)
    mask = torch.ones_like(sensor_t0, dtype=torch.bool)
    mailbox = torch.zeros(1, 1, 0, model.message_dim)
    message_mask = torch.zeros(1, 1, 0, dtype=torch.bool)
    sender_ids = torch.zeros(1, 1, 0, dtype=torch.int64)

    first, first_state = model(
        sensor_t0, mask, state, mailbox, message_mask, sender_ids
    )
    # A different future sample is never part of the t0 call.  It may alter t1,
    # but it cannot retroactively alter the already produced t0 output/state.
    future = torch.full_like(sensor_t0, n0_candidates.N0_SAFE_INPUT_ABS_MAX)
    model(future, mask, first_state, mailbox, message_mask, sender_ids)
    replay, replay_state = model(
        sensor_t0, mask, state, mailbox, message_mask, sender_ids
    )
    torch.testing.assert_close(first.message, replay.message)
    torch.testing.assert_close(first_state.hidden, replay_state.hidden)


def _nondegenerate_signature(model) -> torch.Tensor:
    """Run three deterministic steps from explicitly nonzero recurrent state."""

    batch, nodes, slots = 2, 2, 4
    sensor = torch.linspace(
        -0.83, 0.91, batch * nodes * model.hidden_dim
    ).reshape(batch, nodes, model.hidden_dim)
    mailbox = torch.linspace(
        -0.77, 0.89, batch * nodes * slots * model.message_dim
    ).reshape(batch, nodes, slots, model.message_dim)
    sensor_mask = torch.ones_like(sensor, dtype=torch.bool)
    mailbox_mask = torch.ones(batch, nodes, slots, dtype=torch.bool)
    sender_ids = torch.tensor([[[2, 5, 7, 11], [3, 13, 17, 19]]])
    sender_ids = sender_ids.expand(batch, -1, -1)
    reset = model.reset_state(batch, nodes)
    hidden = torch.linspace(-0.41, 0.67, reset.hidden.numel()).reshape_as(
        reset.hidden
    )
    temporal = (
        None
        if reset.temporal is None
        else torch.linspace(-0.37, 0.59, reset.temporal.numel()).reshape_as(
            reset.temporal
        )
    )
    state = N0CoreState(hidden, temporal)
    outputs = None
    for step in range(3):
        outputs, state = model(
            torch.sin(sensor + 0.17 * step),
            sensor_mask,
            state,
            torch.cos(mailbox + 0.23 * step),
            mailbox_mask,
            sender_ids,
        )
    assert outputs is not None
    tensors = [
        outputs.message,
        outputs.role_logits,
        outputs.action_logits,
        state.hidden,
    ]
    if state.temporal is not None:
        tensors.append(state.temporal)
    return torch.cat([tensor.reshape(-1) for tensor in tensors])


@pytest.mark.parametrize("candidate_id", tuple(EXPECTED_COUNTS))
def test_every_parameter_tensor_has_nonzero_gradient_and_perturbation_effect(
    candidate_id: str,
) -> None:
    torch.manual_seed(71)
    model = build_n0_candidate(candidate_id)
    signature = _nondegenerate_signature(model)
    weights = torch.linspace(0.71, 1.29, signature.numel())
    loss = (weights * (signature.square() + 0.13 * signature)).sum()
    loss.backward()

    gradients = {}
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert float(parameter.grad.abs().sum()) > 0.0, name
        gradients[name] = parameter.grad.detach().clone()

    baseline = signature.detach()
    source_state = deepcopy(model.state_dict())
    for name, gradient in gradients.items():
        perturbed = build_n0_candidate(candidate_id)
        perturbed.load_state_dict(source_state)
        parameter = dict(perturbed.named_parameters())[name]
        index = int(torch.argmax(gradient.abs()).item())
        with torch.no_grad():
            parameter.reshape(-1)[index].add_(0.25)
        changed = _nondegenerate_signature(perturbed).detach()
        assert float((changed - baseline).abs().max()) > 1.0e-8, name


@pytest.mark.parametrize(
    "candidate_id",
    tuple(
        candidate_id
        for candidate_id in EXPECTED_COUNTS
        if candidate_id.startswith("set_message_gru_")
    ),
)
def test_set_key_has_no_dead_padded_columns_or_cancelled_bias(
    candidate_id: str,
) -> None:
    torch.manual_seed(73)
    model = build_n0_candidate(candidate_id)
    baseline = _nondegenerate_signature(model)
    baseline.square().sum().backward()
    column_gradient = model.message_key.weight.grad.abs().sum(dim=0)
    assert torch.all(column_gradient > 0)

    generator = torch.Generator().manual_seed(79)
    samples = torch.rand(2 * model.hidden_dim, model.message_dim, generator=generator)
    lifted = model._lift_message(2 * samples - 1).double()
    assert torch.linalg.matrix_rank(lifted) == model.hidden_dim

    for name, index in (("message_key.weight", (0, -1)), ("message_key.bias", (0,))):
        perturbed = build_n0_candidate(candidate_id)
        perturbed.load_state_dict(model.state_dict())
        parameter = dict(perturbed.named_parameters())[name]
        with torch.no_grad():
            parameter[index].add_(1.0)
        changed = _nondegenerate_signature(perturbed).detach()
        assert float((changed - baseline.detach()).abs().max()) > 1.0e-6, name

    for column in range(model.message_dim, model.hidden_dim):
        perturbed = build_n0_candidate(candidate_id)
        perturbed.load_state_dict(model.state_dict())
        weight = perturbed.message_key.weight
        with torch.no_grad():
            weight[0, column % model.message_dim].add_(1.0)
            weight[0, column].sub_(1.0)
        changed = _nondegenerate_signature(perturbed).detach()
        assert float((changed - baseline.detach()).abs().max()) > 1.0e-6, column


def test_strict_types_masks_finiteness_and_temporal_state_validation() -> None:
    model = build_n0_candidate("gru_mlp_micro")
    sensor, sensor_mask, mailbox, message_mask, sender_ids, state = _inputs(model)

    def call(
        *,
        local_sensor=sensor,
        local_mask=sensor_mask,
        local_state=state,
        local_mailbox=mailbox,
        local_mailbox_mask=message_mask,
        local_sender_ids=sender_ids,
    ):
        return model(
            local_sensor,
            local_mask,
            local_state,
            local_mailbox,
            local_mailbox_mask,
            local_sender_ids,
        )

    with pytest.raises(ValueError, match="sensor must be a tensor"):
        call(local_sensor=[[0.0]])
    with pytest.raises(ValueError, match="sensor mask.*bool"):
        call(local_mask=sensor_mask.float())
    with pytest.raises(ValueError, match="mailbox mask.*bool"):
        bad_mask = message_mask.float()
        bad_mask[..., 0] = torch.nan
        call(local_mailbox_mask=bad_mask)
    with pytest.raises(ValueError, match="finite unmasked sensor"):
        bad_sensor = sensor.clone()
        bad_sensor[..., 0] = torch.nan
        call(local_sensor=bad_sensor)
    with pytest.raises(ValueError, match="finite hidden state"):
        bad_hidden = state.hidden.clone()
        bad_hidden[..., 0] = torch.inf
        call(local_state=N0CoreState(bad_hidden, None))
    with pytest.raises(ValueError, match="finite valid mailbox"):
        bad_mailbox = mailbox.clone()
        bad_mailbox[..., 0, 0] = torch.inf
        call(local_mailbox=bad_mailbox)
    with pytest.raises(ValueError, match="non-TCN temporal state"):
        call(local_state=N0CoreState(state.hidden, state.hidden.unsqueeze(-2)))
    with pytest.raises(ValueError, match="sender IDs.*dtype int64"):
        call(local_sender_ids=sender_ids.float())
    with pytest.raises(ValueError, match="sender IDs.*dtype int64"):
        call(local_sender_ids=sender_ids.bool())
    with pytest.raises(ValueError, match="sender IDs.*dtype int64"):
        call(local_sender_ids=sender_ids.to(torch.uint8))
    with pytest.raises(ValueError, match="sender IDs.*shape"):
        call(local_sender_ids=sender_ids[..., :-1])

    tcn = build_n0_candidate("tcn_gru_micro")
    t_sensor, t_mask, t_mailbox, t_message_mask, t_ids, t_state = _inputs(tcn)
    assert t_state.temporal is not None
    for bad_temporal, message in (
        (t_state.temporal.double(), "dtype"),
        (torch.full_like(t_state.temporal, torch.nan), "finite"),
        (t_state.temporal[..., :-1], "shape"),
    ):
        with pytest.raises(ValueError, match=f"TCN temporal state.*{message}"):
            tcn(
                t_sensor,
                t_mask,
                N0CoreState(t_state.hidden, bad_temporal),
                t_mailbox,
                t_message_mask,
                t_ids,
            )


def test_duplicate_valid_sender_ids_are_rejected() -> None:
    model = build_n0_candidate("set_message_gru_micro")
    sensor, sensor_mask, mailbox, message_mask, sender_ids, state = _inputs(model)
    duplicate = sender_ids.clone()
    duplicate[..., 1] = duplicate[..., 0]
    with pytest.raises(ValueError, match="duplicate valid sender IDs"):
        model(sensor, sensor_mask, state, mailbox, message_mask, duplicate)
    message_mask[..., -1] = False
    for invalid in (-77, 999, 255):
        bad = sender_ids.clone()
        bad[..., -1] = invalid
        with pytest.raises(ValueError, match="invalid sender IDs.*-1"):
            model(sensor, sensor_mask, state, mailbox, message_mask, bad)


def test_factory_rejects_non_roster_and_exact_g_is_independent_control() -> None:
    with pytest.raises(KeyError, match="exact frozen N0 roster"):
        build_n0_candidate("exact_g")
    with pytest.raises(KeyError, match="exact frozen N0 roster"):
        build_n0_candidate("gru_mlp_h33")

    cfg = load_config("configs/default.yaml")
    original = deepcopy(cfg)
    control = build_exact_g_control(cfg)

    assert isinstance(control, ExactGControlAdapter)
    assert control.is_n0_roster_member is False
    assert control.control_id == "exact_g_control"
    assert control.shape == EXACT_G_CONTROL_SHAPE
    assert cfg == original
    assert control.cell.hidden_dim == 136
    assert control.cell.message_dim == 12
    assert control.cell.state_depth == 3
    assert control.cell.role_head.out_features == 5
    assert control.cell.task_head.out_features == cfg["model"]["task_dim"]
    assert shared_parameter_count(control.cell) not in set(EXPECTED_COUNTS.values())

    batch, nodes = 1, 2
    sensor = torch.zeros(batch, nodes, cfg["model"]["sensor_dim"])
    sensor_mask = torch.ones_like(sensor)
    hidden = torch.zeros(batch, nodes, control.cell.hidden_dim)
    slots = cfg["hardware"]["max_mailbox_neighbors"]
    mailbox = torch.zeros(batch, nodes, slots, control.cell.message_dim)
    metadata = torch.zeros(batch, nodes, slots, control.cell.meta_dim)
    hidden_next, role, message, task = control.forward_step(
        sensor, sensor_mask, hidden, mailbox, metadata
    )
    assert hidden_next.shape == hidden.shape
    assert role.shape == (batch, nodes, 5)
    assert message.shape == (batch, nodes, 12)
    assert task.shape == (batch, nodes, cfg["model"]["task_dim"])
    assert all(torch.isfinite(item).all() for item in (hidden_next, role, message, task))


def test_invalid_shapes_fail_before_pytorch_math() -> None:
    model = build_n0_candidate("gru_mlp_micro")
    sensor, sensor_mask, mailbox, message_mask, sender_ids, state = _inputs(model)
    with pytest.raises(ValueError, match="sensor mask"):
        model(sensor, sensor_mask[..., :-1], state, mailbox, message_mask, sender_ids)
    with pytest.raises(ValueError, match="mailbox mask"):
        model(sensor, sensor_mask, state, mailbox, message_mask[..., :-1], sender_ids)
    with pytest.raises(ValueError, match="hidden state"):
        bad_state = type(state)(state.hidden[..., :-1], state.temporal)
        model(sensor, sensor_mask, bad_state, mailbox, message_mask, sender_ids)
