"""Executable shared cores for the exact, bounded N0 architecture roster.

The parameter boundary is intentionally narrower than a complete dataset model.
It includes the local sensor projection, mailbox/message path, recurrent state,
outgoing message, and shared role/action outputs.  Raw dataset adapters,
normalization, and dataset task heads are caller-owned and are not registered as
children of these modules.  Consequently ``shared_parameter_count`` is directly
comparable with ``n0_structure_registry_v1``.

All step inputs are local: an already-adapted sensor feature, its mask, prior
recurrent state, and prior-delivered mailbox values plus validity.  No topology,
dataset, training, or file access occurs in this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Final

import torch
from torch import nn
import torch.nn.functional as F

from autorole.experiment.multistage_n0_structure_registry import EXACT_N0_ROSTER
from autorole.models.cell import AutoRoleCell


ROLE_OUTPUT_DIM: Final = 5
ACTION_OUTPUT_DIM: Final = 6
N0_SAFE_INPUT_ABS_MAX: Final = 10_000.0
EXACT_G_CONTROL_SHAPE: Final[Mapping[str, int]] = MappingProxyType(
    {
        "hidden_dim": 136,
        "sensor_embed_dim": 224,
        "msg_embed_dim": 8,
        "message_dim": 12,
        "state_depth": 3,
    }
)


@dataclass(frozen=True)
class N0CandidateSpec:
    candidate_id: str
    family: str
    tier: str
    hidden_dim: int
    message_dim: int
    kernel_size: int | None
    exact_shared_parameter_count: int


@dataclass(frozen=True)
class N0CoreState:
    """Explicit recurrent state; TCN candidates additionally retain causal history."""

    hidden: torch.Tensor
    temporal: torch.Tensor | None = None


@dataclass(frozen=True)
class N0StepOutput:
    """Shared outputs only; a dataset-specific task head consumes ``state.hidden``."""

    message: torch.Tensor
    role_logits: torch.Tensor
    action_logits: torch.Tensor


def _build_specs() -> Mapping[str, N0CandidateSpec]:
    specs: dict[str, N0CandidateSpec] = {}
    for family, tier, shape_items, count in EXACT_N0_ROSTER:
        shape = dict(shape_items)
        candidate_id = f"{family}_{tier}"
        specs[candidate_id] = N0CandidateSpec(
            candidate_id=candidate_id,
            family=family,
            tier=tier,
            hidden_dim=int(shape["hidden_dim"]),
            message_dim=int(shape["message_dim"]),
            kernel_size=(
                None if "kernel_size" not in shape else int(shape["kernel_size"])
            ),
            exact_shared_parameter_count=int(count),
        )
    return MappingProxyType(specs)


_N0_SPECS: Final = _build_specs()


def _spec_from_exact_roster(candidate_id: str) -> N0CandidateSpec:
    """Resolve one spec directly from the independent frozen registry."""

    for family, tier, shape_items, count in EXACT_N0_ROSTER:
        if candidate_id != f"{family}_{tier}":
            continue
        shape = dict(shape_items)
        return N0CandidateSpec(
            candidate_id=candidate_id,
            family=family,
            tier=tier,
            hidden_dim=int(shape["hidden_dim"]),
            message_dim=int(shape["message_dim"]),
            kernel_size=(
                None if "kernel_size" not in shape else int(shape["kernel_size"])
            ),
            exact_shared_parameter_count=int(count),
        )
    raise KeyError(f"{candidate_id!r} is not in the exact frozen N0 roster")


def n0_candidate_specs() -> Mapping[str, N0CandidateSpec]:
    """Return the immutable exact roster in frozen family/tier order."""

    return _N0_SPECS


def shared_parameter_count(module: nn.Module) -> int:
    """Count only parameters registered below ``module``."""

    return sum(parameter.numel() for parameter in module.parameters())


class N0SharedCore(nn.Module):
    """Common one-step local interface for every exact N0 candidate."""

    def __init__(self, spec: N0CandidateSpec) -> None:
        super().__init__()
        if not isinstance(spec, N0CandidateSpec):
            raise ValueError("core requires an exact N0 roster spec")
        try:
            exact_spec = _spec_from_exact_roster(spec.candidate_id)
        except KeyError as error:
            raise ValueError("core requires an exact N0 roster spec") from error
        if spec != exact_spec:
            raise ValueError("core requires an exact N0 roster spec")
        self.spec = spec
        self.candidate_id = spec.candidate_id
        self.family = spec.family
        self.hidden_dim = spec.hidden_dim
        self.message_dim = spec.message_dim
        self.is_n0_roster_member = True

        # h*h+h: the raw-to-h adapter remains outside this shared projection.
        self.sensor_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        # 3*h*(2*h+2): PyTorch GRUCell has input/hidden matrices and two biases.
        self.recurrent = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        # h*5+5 and h*6+6: shared role/action outputs, never a dataset task head.
        self.role_head = nn.Linear(self.hidden_dim, ROLE_OUTPUT_DIM)
        self.action_head = nn.Linear(self.hidden_dim, ACTION_OUTPUT_DIM)

    def reset_state(
        self,
        batch_size: int,
        node_count: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> N0CoreState:
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
            or not isinstance(node_count, int)
            or isinstance(node_count, bool)
            or node_count <= 0
        ):
            raise ValueError("batch size and node count must be positive integers")
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise ValueError("N0 state dtype must be floating point")
        hidden = torch.zeros(
            batch_size,
            node_count,
            self.hidden_dim,
            device=device,
            dtype=dtype,
        )
        return N0CoreState(hidden=hidden, temporal=self._reset_temporal(hidden))

    def _reset_temporal(self, hidden: torch.Tensor) -> torch.Tensor | None:
        del hidden
        return None

    def _validate_inputs(
        self,
        sensor: torch.Tensor,
        sensor_mask: torch.Tensor,
        state: N0CoreState,
        mailbox: torch.Tensor,
        mailbox_mask: torch.Tensor,
        sender_ids: torch.Tensor,
    ) -> None:
        if not isinstance(sensor, torch.Tensor):
            raise ValueError("sensor must be a tensor")
        if sensor.ndim != 3 or sensor.shape[-1] != self.hidden_dim:
            raise ValueError("sensor must have shape [batch, nodes, hidden_dim]")
        if not sensor.dtype.is_floating_point:
            raise ValueError("sensor must be floating point")
        if not isinstance(sensor_mask, torch.Tensor):
            raise ValueError("sensor mask must be a tensor with bool dtype")
        if sensor_mask.dtype is not torch.bool:
            raise ValueError("sensor mask must have bool dtype")
        if sensor_mask.device != sensor.device:
            raise ValueError("sensor mask must be on the sensor device")
        if sensor_mask.ndim != 3 or sensor_mask.shape != sensor.shape:
            raise ValueError("sensor mask must exactly match sensor shape")

        if not isinstance(state, N0CoreState):
            raise ValueError("state must be an N0CoreState")
        if not isinstance(state.hidden, torch.Tensor):
            raise ValueError("hidden state must be a tensor")
        if state.hidden.ndim != 3 or state.hidden.shape != sensor.shape:
            raise ValueError("hidden state must exactly match sensor shape")
        if not state.hidden.dtype.is_floating_point:
            raise ValueError("hidden state must be floating point")
        if state.hidden.device != sensor.device or state.hidden.dtype != sensor.dtype:
            raise ValueError("sensor and hidden state must share device and dtype")

        if not isinstance(mailbox, torch.Tensor):
            raise ValueError("mailbox must be a tensor")
        if mailbox.ndim != 4:
            raise ValueError(
                "mailbox must have shape [batch, nodes, slots, message_dim]"
            )
        expected_mailbox = (*sensor.shape[:-1], mailbox.shape[2], self.message_dim)
        if mailbox.shape != expected_mailbox:
            raise ValueError(
                "mailbox must have shape [batch, nodes, slots, message_dim]"
            )
        if not mailbox.dtype.is_floating_point:
            raise ValueError("mailbox must be floating point")
        if mailbox.device != sensor.device or mailbox.dtype != sensor.dtype:
            raise ValueError("sensor, hidden state, and mailbox must share device and dtype")

        if not isinstance(mailbox_mask, torch.Tensor):
            raise ValueError("mailbox mask must be a tensor with bool dtype")
        if mailbox_mask.dtype is not torch.bool:
            raise ValueError("mailbox mask must have bool dtype")
        if mailbox_mask.device != sensor.device:
            raise ValueError("mailbox mask must be on the sensor device")
        if mailbox_mask.ndim != 3 or mailbox_mask.shape != mailbox.shape[:-1]:
            raise ValueError("mailbox mask must exactly match mailbox slot shape")

        if not isinstance(sender_ids, torch.Tensor):
            raise ValueError("sender IDs must be an integer tensor")
        if sender_ids.dtype is not torch.int64:
            raise ValueError("sender IDs must have exact dtype int64")
        if sender_ids.device != sensor.device:
            raise ValueError("sender IDs must be on the sensor device")
        if sender_ids.ndim != 3 or sender_ids.shape != mailbox.shape[:-1]:
            raise ValueError("sender IDs must exactly match mailbox slot shape")

        if not torch.isfinite(sensor[sensor_mask]).all():
            raise ValueError("finite unmasked sensor values are required")
        if torch.any(sensor[sensor_mask].abs() > N0_SAFE_INPUT_ABS_MAX):
            raise ValueError("unmasked sensor exceeds the safe magnitude bound")
        if not torch.isfinite(state.hidden).all():
            raise ValueError("finite hidden state values are required")
        if torch.any(state.hidden.abs() > N0_SAFE_INPUT_ABS_MAX):
            raise ValueError("hidden state exceeds the safe magnitude bound")
        if not torch.isfinite(mailbox[mailbox_mask]).all():
            raise ValueError("finite valid mailbox values are required")
        if torch.any(mailbox[mailbox_mask].abs() > N0_SAFE_INPUT_ABS_MAX):
            raise ValueError("valid mailbox exceeds the safe magnitude bound")
        self._validate_temporal(state.temporal, sensor)

        if torch.any(sender_ids[mailbox_mask] < 0):
            raise ValueError("valid sender IDs must be nonnegative")
        if torch.any(sender_ids[~mailbox_mask] != -1):
            raise ValueError("invalid sender IDs must use sentinel -1")
        if mailbox.shape[2] > 1:
            valid_pairs = mailbox_mask.unsqueeze(-1) & mailbox_mask.unsqueeze(-2)
            equal_ids = sender_ids.unsqueeze(-1) == sender_ids.unsqueeze(-2)
            duplicates = torch.triu(valid_pairs & equal_ids, diagonal=1)
            if torch.any(duplicates):
                raise ValueError("duplicate valid sender IDs are not allowed")

    def _validate_temporal(
        self, temporal: torch.Tensor | None, sensor: torch.Tensor
    ) -> None:
        del sensor
        if temporal is not None:
            raise ValueError("non-TCN temporal state must be None")

    @staticmethod
    def _masked_sensor(sensor: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return torch.where(mask, sensor, torch.zeros_like(sensor))

    def _masked_mailbox(
        self, mailbox: torch.Tensor, mailbox_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cleaned = torch.where(
            mailbox_mask.unsqueeze(-1), mailbox, torch.zeros_like(mailbox)
        )
        return cleaned, mailbox_mask

    def _mailbox_mean(
        self, mailbox: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        if mailbox.shape[-2] == 0:
            return mailbox.new_zeros((*mailbox.shape[:-2], self.message_dim))
        count = valid.sum(dim=-1, keepdim=True).clamp_min(1).to(mailbox.dtype)
        return mailbox.sum(dim=-2) / count

    def _pad_message(self, message: torch.Tensor) -> torch.Tensor:
        return F.pad(message, (0, self.hidden_dim - self.message_dim))

    def _recurrent_step(
        self, features: torch.Tensor, hidden: torch.Tensor
    ) -> torch.Tensor:
        prefix = features.shape[:-1]
        next_hidden = self.recurrent(
            features.reshape(-1, self.hidden_dim),
            hidden.reshape(-1, self.hidden_dim),
        )
        return next_hidden.reshape(*prefix, self.hidden_dim)

    def _features_and_temporal(
        self,
        sensor_features: torch.Tensor,
        mailbox: torch.Tensor,
        valid: torch.Tensor,
        state: N0CoreState,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del state
        message = self._pad_message(self._mailbox_mean(mailbox, valid))
        return torch.tanh(sensor_features + message), None

    def _outgoing_message(self, hidden: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        sensor: torch.Tensor,
        sensor_mask: torch.Tensor,
        state: N0CoreState,
        mailbox: torch.Tensor,
        mailbox_mask: torch.Tensor,
        sender_ids: torch.Tensor,
    ) -> tuple[N0StepOutput, N0CoreState]:
        self._validate_inputs(
            sensor, sensor_mask, state, mailbox, mailbox_mask, sender_ids
        )
        sensor_clean = self._masked_sensor(sensor, sensor_mask)
        mailbox_clean, valid = self._masked_mailbox(mailbox, mailbox_mask)
        sensor_features = torch.tanh(self.sensor_projection(sensor_clean))
        features, temporal = self._features_and_temporal(
            sensor_features, mailbox_clean, valid, state
        )
        hidden = self._recurrent_step(features, state.hidden)
        output = N0StepOutput(
            message=torch.tanh(self._outgoing_message(hidden)),
            role_logits=self.role_head(hidden),
            action_logits=self.action_head(hidden),
        )
        values = [output.message, output.role_logits, output.action_logits, hidden]
        if temporal is not None:
            values.append(temporal)
        if any(not torch.isfinite(value).all() for value in values):
            raise RuntimeError("non-finite N0 output/state")
        return output, N0CoreState(hidden=hidden, temporal=temporal)


class GruMlpCore(N0SharedCore):
    def __init__(self, spec: N0CandidateSpec) -> None:
        expected_family = "tcn_gru" if type(self) is TcnGruCore else "gru_mlp"
        if spec.family != expected_family:
            raise ValueError("core requires an exact N0 roster spec for its family")
        super().__init__(spec)
        # h*m+m
        self.message_head = nn.Linear(self.hidden_dim, self.message_dim)

    def _outgoing_message(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.message_head(hidden)


class TcnGruCore(GruMlpCore):
    def __init__(self, spec: N0CandidateSpec) -> None:
        if spec.kernel_size != 3:
            raise ValueError("exact N0 TCN candidates require kernel size 3")
        super().__init__(spec)
        # h*3+h, followed by h*h+h.
        self.temporal_depthwise = nn.Conv1d(
            self.hidden_dim,
            self.hidden_dim,
            spec.kernel_size,
            groups=self.hidden_dim,
            bias=True,
        )
        self.temporal_pointwise = nn.Conv1d(
            self.hidden_dim, self.hidden_dim, kernel_size=1, bias=True
        )

    def _reset_temporal(self, hidden: torch.Tensor) -> torch.Tensor:
        assert self.spec.kernel_size is not None
        return hidden.new_zeros(
            *hidden.shape[:-1], self.spec.kernel_size - 1, self.hidden_dim
        )

    def _validate_temporal(
        self, temporal: torch.Tensor | None, sensor: torch.Tensor
    ) -> None:
        if not isinstance(temporal, torch.Tensor):
            raise ValueError("TCN temporal state must be a tensor")
        assert self.spec.kernel_size is not None
        expected = (
            *sensor.shape[:-1],
            self.spec.kernel_size - 1,
            self.hidden_dim,
        )
        if temporal.ndim != 4 or temporal.shape != expected:
            raise ValueError("TCN temporal state has the wrong shape")
        if not temporal.dtype.is_floating_point:
            raise ValueError("TCN temporal state must be floating point")
        if temporal.device != sensor.device:
            raise ValueError("TCN temporal state has the wrong device")
        if temporal.dtype != sensor.dtype:
            raise ValueError("TCN temporal state has the wrong dtype")
        if not torch.isfinite(temporal).all():
            raise ValueError("TCN temporal state must be finite")
        if torch.any(temporal.abs() > N0_SAFE_INPUT_ABS_MAX):
            raise ValueError("TCN temporal state exceeds the safe magnitude bound")

    def _features_and_temporal(
        self,
        sensor_features: torch.Tensor,
        mailbox: torch.Tensor,
        valid: torch.Tensor,
        state: N0CoreState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.spec.kernel_size is not None
        expected = (
            *sensor_features.shape[:-1],
            self.spec.kernel_size - 1,
            self.hidden_dim,
        )
        if state.temporal is None or state.temporal.shape != expected:
            raise ValueError("TCN temporal state has the wrong shape")
        current = torch.tanh(
            sensor_features + self._pad_message(self._mailbox_mean(mailbox, valid))
        )
        window = torch.cat((state.temporal, current.unsqueeze(-2)), dim=-2)
        flattened = window.reshape(-1, self.spec.kernel_size, self.hidden_dim)
        convolved = self.temporal_pointwise(
            self.temporal_depthwise(flattened.transpose(1, 2))
        )
        features = torch.tanh(convolved.squeeze(-1)).reshape_as(current)
        return features, window[..., 1:, :]


class SetMessageGruCore(N0SharedCore):
    def __init__(self, spec: N0CandidateSpec) -> None:
        if spec.family != "set_message_gru":
            raise ValueError("core requires an exact N0 roster spec for its family")
        super().__init__(spec)
        # 3*(h*m+m), followed by (h+2*m)*h+h.
        self.message_query = nn.Linear(self.hidden_dim, self.message_dim)
        self.message_key = nn.Linear(self.hidden_dim, self.message_dim)
        self.message_value = nn.Linear(self.hidden_dim, self.message_dim)
        self.message_fusion = nn.Linear(
            self.hidden_dim + 2 * self.message_dim, self.hidden_dim
        )

    def _lift_message(self, message: torch.Tensor) -> torch.Tensor:
        """Bounded T1..T5 Chebyshev lift: distinct, cheap polynomial columns.

        Each order is evaluated per message channel, so unlike cyclic copying,
        no two lifted columns are the same function over the input domain.
        The maximum frozen roster ratio requires only five recurrence steps.
        """

        x = torch.tanh(message)
        previous, current = torch.ones_like(x), x
        groups = []
        remaining = self.hidden_dim
        while remaining:
            width = min(remaining, self.message_dim)
            groups.append(current[..., :width])
            previous, current = current, 2 * x * current - previous
            remaining -= width
        return torch.cat(groups, dim=-1)

    def _features_and_temporal(
        self,
        sensor_features: torch.Tensor,
        mailbox: torch.Tensor,
        valid: torch.Tensor,
        state: N0CoreState,
    ) -> tuple[torch.Tensor, None]:
        del state
        if mailbox.shape[-2] == 0:
            attended = mailbox.new_zeros((*mailbox.shape[:-2], self.message_dim))
            mean_key = attended
        else:
            expanded = self._lift_message(mailbox)
            query = self.message_query(sensor_features).unsqueeze(-2)
            key = self.message_key(expanded)
            value = self.message_value(expanded)
            scores = (query * key).sum(dim=-1) / math.sqrt(self.message_dim)
            scores = scores.masked_fill(~valid, -torch.inf)
            weights = torch.softmax(scores, dim=-1)
            weights = torch.where(valid, weights, torch.zeros_like(weights))
            weights = torch.nan_to_num(weights)
            attended = (weights.unsqueeze(-1) * value).sum(dim=-2)
            masked_key = torch.where(
                valid.unsqueeze(-1), key, torch.zeros_like(key)
            )
            mean_key = self._mailbox_mean(masked_key, valid)
        combined = torch.cat((sensor_features, attended, mean_key), dim=-1)
        return torch.tanh(self.message_fusion(combined)), None

    def _outgoing_message(self, hidden: torch.Tensor) -> torch.Tensor:
        # Reuse the shared value projection; the closed-form set family has no
        # additional outgoing-message head.
        return self.message_value(hidden)


def build_n0_candidate(candidate_id: str) -> N0SharedCore:
    """Construct one exact roster member; arbitrary shapes are deliberately absent."""

    try:
        spec = _N0_SPECS[candidate_id]
    except KeyError as error:
        raise KeyError(
            f"{candidate_id!r} is not in the exact frozen N0 roster"
        ) from error
    expected = _spec_from_exact_roster(candidate_id)
    if spec != expected:
        raise RuntimeError(
            f"{candidate_id} cached spec differs from independent exact roster"
        )
    builders = {
        "gru_mlp": GruMlpCore,
        "tcn_gru": TcnGruCore,
        "set_message_gru": SetMessageGruCore,
    }
    model = builders[spec.family](spec)
    actual = shared_parameter_count(model)
    if actual != spec.exact_shared_parameter_count:
        raise RuntimeError(
            f"{candidate_id} actual shared parameters {actual} differ from "
            f"frozen count {spec.exact_shared_parameter_count}"
        )
    return model


class ExactGControlAdapter(nn.Module):
    """Separately labelled wrapper for the existing non-N0 Exact-G cell."""

    control_id: Final = "exact_g_control"
    is_n0_roster_member: Final = False

    def __init__(self, cfg: Mapping[str, object]) -> None:
        super().__init__()
        resolved = deepcopy(dict(cfg))
        model = resolved.get("model")
        if not isinstance(model, dict):
            raise ValueError("Exact-G control requires a complete model config")
        model.update(EXACT_G_CONTROL_SHAPE)
        self.cell = AutoRoleCell(resolved)

    @property
    def shape(self) -> Mapping[str, int]:
        return EXACT_G_CONTROL_SHAPE

    def forward_step(self, *args, **kwargs):
        return self.cell.forward_step(*args, **kwargs)


def build_exact_g_control(cfg: Mapping[str, object]) -> ExactGControlAdapter:
    """Build Exact-G without admitting it to ``build_n0_candidate`` or N0 counts."""

    return ExactGControlAdapter(cfg)


__all__ = [
    "ACTION_OUTPUT_DIM",
    "EXACT_G_CONTROL_SHAPE",
    "ExactGControlAdapter",
    "N0CandidateSpec",
    "N0CoreState",
    "N0_SAFE_INPUT_ABS_MAX",
    "N0SharedCore",
    "N0StepOutput",
    "ROLE_OUTPUT_DIM",
    "build_exact_g_control",
    "build_n0_candidate",
    "n0_candidate_specs",
    "shared_parameter_count",
]
