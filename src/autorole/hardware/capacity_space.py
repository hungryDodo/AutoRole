"""Model-shape construction and exact parameter counts for capacity searches."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import random


@dataclass(frozen=True)
class ModelShape:
    hidden_dim: int
    sensor_embed_dim: int
    msg_embed_dim: int
    message_dim: int
    state_depth: int = 2

    @property
    def slug(self) -> str:
        return (
            f"h{self.hidden_dim}_se{self.sensor_embed_dim}_"
            f"me{self.msg_embed_dim}_m{self.message_dim}_d{self.state_depth}"
        )

    def as_dict(self) -> dict[str, int]:
        return {
            "hidden_dim": self.hidden_dim,
            "sensor_embed_dim": self.sensor_embed_dim,
            "msg_embed_dim": self.msg_embed_dim,
            "message_dim": self.message_dim,
            "state_depth": self.state_depth,
        }


def candidate_config(base: dict, width: int) -> dict:
    message_dim = int(base["model"]["message_dim"])
    state_depth = int(base["model"].get("state_depth", 2))
    return candidate_config_shape(
        base, ModelShape(width, width, width, message_dim, state_depth)
    )


def candidate_config_shape(base: dict, shape: ModelShape) -> dict:
    cfg = deepcopy(base)
    cfg["model"].update(shape.as_dict())
    return cfg


def shape_from_config(cfg: dict) -> ModelShape:
    model = cfg["model"]
    return ModelShape(
        int(model["hidden_dim"]),
        int(model.get("sensor_embed_dim", 16)),
        int(model.get("msg_embed_dim", 16)),
        int(model["message_dim"]),
        int(model.get("state_depth", 2)),
    )


def exact_parameter_count(cfg: dict) -> int:
    model = cfg["model"]
    sensor_dim = int(model["sensor_dim"])
    hidden = int(model["hidden_dim"])
    message = int(model["message_dim"])
    task = int(model["task_dim"])
    meta = int(model.get("meta_dim", 4))
    sensor_embed = int(model.get("sensor_embed_dim", 16))
    msg_embed = int(model.get("msg_embed_dim", 16))
    roles = int(model["role_count"])
    state_depth = int(model.get("state_depth", 2))
    if state_depth < 2 or state_depth > 4:
        raise ValueError("model.state_depth must be between 2 and 4")
    state_input = hidden + sensor_embed + 2 * msg_embed + 2
    return (
        sensor_embed * (2 * sensor_dim)
        + sensor_embed
        + sensor_embed * sensor_embed
        + sensor_embed
        + msg_embed * (message + meta)
        + msg_embed
        + msg_embed * msg_embed
        + msg_embed
        + (2 * hidden) * state_input
        + 2 * hidden
        + (state_depth - 2) * ((2 * hidden) * (2 * hidden) + 2 * hidden)
        + hidden * (2 * hidden)
        + hidden
        + roles * hidden
        + roles
        + message * (hidden + roles)
        + message
        + task * hidden
        + task
    )


def generate_multiaxis_shapes(
    base: dict, trials: int, target_params: int, seed: int
) -> tuple[ModelShape, ...]:
    hidden_values = (64, 96, 128, 160, 192, 224, 256, 288, 320, 384, 448, 512)
    embed_values = (16, 32, 64, 96, 128, 160, 192, 256, 320)
    message_values = (4, 8, 12, 16, 24, 32)
    depth_values = (2, 3, 4)
    scored = []
    rng = random.Random(seed)
    for hidden in hidden_values:
        for sensor_embed in embed_values:
            for msg_embed in embed_values:
                for message in message_values:
                    for state_depth in depth_values:
                        shape = ModelShape(
                            hidden, sensor_embed, msg_embed, message, state_depth
                        )
                        parameters = exact_parameter_count(
                            candidate_config_shape(base, shape)
                        )
                        scored.append((abs(parameters - target_params), rng.random(), shape))
    scored.sort(key=lambda row: (row[0], row[1]))
    return tuple(row[2] for row in scored[: int(trials)])


__all__ = [
    "ModelShape",
    "candidate_config",
    "candidate_config_shape",
    "exact_parameter_count",
    "generate_multiaxis_shapes",
    "shape_from_config",
]
