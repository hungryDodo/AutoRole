"""Deterministic train-only fitting for the OPPORTUNITY bilinear selector.

The fit owns no dataset, split, artifact, or file I/O.  It consumes already
cross-fitted privileged residual utilities and actor-legal reporter features.
The frozen protocol uses a supervised spectral initialization followed by a
fixed CPU/float64 Adam budget; it never inspects validation or test outcomes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np

from autorole.train.opportunity_information_model import NODE_COUNT, reporter_pairs
from autorole.train.opportunity_pair_interaction_model import (
    EMBEDDING_DIM,
    LocalEmbeddingModel,
    StaticAnchoredBilinearModel,
    interaction_from_unique_parameters,
)
from autorole.train.opportunity_residual_model import PairBias
from autorole.train.opportunity_selector_model import (
    BID_FEATURE_DIM,
    REPORTER_ID_SLICE,
    TARGET_ID_SLICE,
)


@dataclass(frozen=True)
class BilinearFitProtocol:
    """Exact optimizer contract frozen before OPPORTUNITY S1/S2 access."""

    schema: str = "autorole.opportunity-bilinear-fit-protocol.v1"
    seed: int = 83
    epochs: int = 8
    batch_size: int = 4096
    learning_rate: float = 0.005
    beta1: float = 0.9
    beta2: float = 0.999
    adam_epsilon: float = 1e-8
    embedding_l2: float = 1e-5
    interaction_l2: float = 1e-5
    spectral_interaction_ridge: float = 1e-3
    feature_rms_floor: float = 1e-3
    gradient_clip_norm: float = 10.0


FROZEN_BILINEAR_FIT_PROTOCOL = BilinearFitProtocol()


def fit_protocol_sha256(protocol: BilinearFitProtocol) -> str:
    if not isinstance(protocol, BilinearFitProtocol):
        raise ValueError("bilinear fit protocol has the wrong type")
    payload = json.dumps(
        asdict(protocol), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.ascontiguousarray(values).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class PairInteractionTrainingRows:
    """Actor-legal pair endpoints plus privileged train-only residual utility."""

    left_features: np.ndarray
    right_features: np.ndarray
    target_nodes: np.ndarray
    left_reporters: np.ndarray
    right_reporters: np.ndarray
    residual_utility: np.ndarray
    sample_weights: np.ndarray

    def __post_init__(self) -> None:
        try:
            left = np.asarray(self.left_features, dtype=np.float64)
            right = np.asarray(self.right_features, dtype=np.float64)
            targets = np.asarray(self.target_nodes)
            left_ids = np.asarray(self.left_reporters)
            right_ids = np.asarray(self.right_reporters)
            utility = np.asarray(self.residual_utility, dtype=np.float64)
            weights = np.asarray(self.sample_weights, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError("pair-interaction training rows must be numeric") from error
        count = len(left) if left.ndim else 0
        if (
            count == 0
            or left.shape != (count, BID_FEATURE_DIM)
            or right.shape != left.shape
            or targets.shape != (count,)
            or left_ids.shape != (count,)
            or right_ids.shape != (count,)
            or utility.shape != (count,)
            or weights.shape != (count,)
            or not np.all(np.isfinite(left))
            or not np.all(np.isfinite(right))
            or not np.all(np.isfinite(utility))
            or not np.all(np.isfinite(weights))
            or np.any(weights <= 0)
        ):
            raise ValueError("pair-interaction rows have invalid shapes or values")
        for values, name in (
            (targets, "target nodes"),
            (left_ids, "left reporters"),
            (right_ids, "right reporters"),
        ):
            if (
                not np.issubdtype(values.dtype, np.integer)
                or np.any((values < 0) | (values >= NODE_COUNT))
            ):
                raise ValueError(f"{name} must be integer five-node identities")
        targets = targets.astype(np.int64, copy=False)
        left_ids = left_ids.astype(np.int64, copy=False)
        right_ids = right_ids.astype(np.int64, copy=False)
        if set(targets.tolist()) != set(range(NODE_COUNT)):
            raise ValueError("training rows must cover every target node")
        expected_target = np.eye(NODE_COUNT, dtype=np.float64)[targets]
        if (
            not np.array_equal(left[:, TARGET_ID_SLICE], expected_target)
            or not np.array_equal(right[:, TARGET_ID_SLICE], expected_target)
        ):
            raise ValueError("actor feature target identity disagrees with target nodes")
        expected_left = np.eye(NODE_COUNT, dtype=np.float64)[left_ids]
        expected_right = np.eye(NODE_COUNT, dtype=np.float64)[right_ids]
        if (
            not np.array_equal(left[:, REPORTER_ID_SLICE], expected_left)
            or not np.array_equal(right[:, REPORTER_ID_SLICE], expected_right)
        ):
            raise ValueError("actor feature reporter identity disagrees with reporter nodes")
        for target, lhs, rhs in zip(targets, left_ids, right_ids, strict=True):
            if (int(lhs), int(rhs)) not in reporter_pairs(int(target)):
                raise ValueError("training row is not a canonical reporter pair")
        object.__setattr__(self, "left_features", _readonly(left.astype("<f8")))
        object.__setattr__(self, "right_features", _readonly(right.astype("<f8")))
        object.__setattr__(self, "target_nodes", _readonly(targets.astype("<i8")))
        object.__setattr__(self, "left_reporters", _readonly(left_ids.astype("<i8")))
        object.__setattr__(self, "right_reporters", _readonly(right_ids.astype("<i8")))
        object.__setattr__(self, "residual_utility", _readonly(utility.astype("<f8")))
        object.__setattr__(self, "sample_weights", _readonly(weights.astype("<f8")))


def _matrices(parameters: np.ndarray) -> np.ndarray:
    values = np.asarray(parameters, dtype=np.float64)
    if values.shape != (NODE_COUNT, 3) or not np.all(np.isfinite(values)):
        raise ValueError("bilinear interaction parameters must have shape (5, 3)")
    matrices = np.zeros((NODE_COUNT, EMBEDDING_DIM, EMBEDDING_DIM), dtype=np.float64)
    matrices[:, 0, 0] = values[:, 0]
    matrices[:, 0, 1] = values[:, 1]
    matrices[:, 1, 0] = values[:, 1]
    matrices[:, 1, 1] = values[:, 2]
    return matrices


def _pair_design(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.stack(
        (
            left[:, 0] * right[:, 0],
            left[:, 0] * right[:, 1] + left[:, 1] * right[:, 0],
            left[:, 1] * right[:, 1],
        ),
        axis=1,
    )


def _objective_arrays(
    left: np.ndarray,
    right: np.ndarray,
    targets: np.ndarray,
    utility: np.ndarray,
    sample_weights: np.ndarray,
    embedding_weights: np.ndarray,
    interaction_parameters: np.ndarray,
    embedding_l2: float,
    interaction_l2: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    left_embedding = left @ embedding_weights
    right_embedding = right @ embedding_weights
    design = _pair_design(left_embedding, right_embedding)
    parameters = interaction_parameters[targets]
    prediction = np.sum(design * parameters, axis=1)
    error = prediction - utility
    weight_sum = float(sample_weights.sum())
    scaled_error = 2.0 * sample_weights * error / weight_sum
    loss = float(
        np.dot(sample_weights, np.square(error)) / weight_sum
        + embedding_l2 * np.square(embedding_weights).sum()
        + interaction_l2 * np.square(interaction_parameters).sum()
    )

    grad_parameters = np.zeros_like(interaction_parameters)
    np.add.at(grad_parameters, targets, scaled_error[:, None] * design)
    grad_parameters += 2.0 * interaction_l2 * interaction_parameters

    matrices = _matrices(interaction_parameters)[targets]
    left_factors = np.einsum("nij,nj->ni", matrices, right_embedding)
    right_factors = np.einsum("nij,nj->ni", matrices, left_embedding)
    grad_weights = (
        left.T @ (scaled_error[:, None] * left_factors)
        + right.T @ (scaled_error[:, None] * right_factors)
        + 2.0 * embedding_l2 * embedding_weights
    )
    return loss, grad_weights, grad_parameters


def bilinear_objective_and_gradients(
    rows: PairInteractionTrainingRows,
    embedding_weights: np.ndarray,
    interaction_parameters: np.ndarray,
    *,
    embedding_l2: float,
    interaction_l2: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return the exact weighted objective and analytic gradients."""

    if not isinstance(rows, PairInteractionTrainingRows):
        raise ValueError("rows must be PairInteractionTrainingRows")
    weights = np.asarray(embedding_weights, dtype=np.float64)
    parameters = np.asarray(interaction_parameters, dtype=np.float64)
    penalties = (float(embedding_l2), float(interaction_l2))
    if (
        weights.shape != (BID_FEATURE_DIM, EMBEDDING_DIM)
        or not np.all(np.isfinite(weights))
        or parameters.shape != (NODE_COUNT, 3)
        or not np.all(np.isfinite(parameters))
        or any(not np.isfinite(value) or value < 0 for value in penalties)
    ):
        raise ValueError("bilinear objective parameters are invalid")
    return _objective_arrays(
        rows.left_features,
        rows.right_features,
        rows.target_nodes,
        rows.residual_utility,
        rows.sample_weights,
        weights,
        parameters,
        penalties[0],
        penalties[1],
    )


def _weighted_mse(
    left: np.ndarray,
    right: np.ndarray,
    targets: np.ndarray,
    utility: np.ndarray,
    sample_weights: np.ndarray,
    embedding_weights: np.ndarray,
    interaction_parameters: np.ndarray,
) -> float:
    design = _pair_design(left @ embedding_weights, right @ embedding_weights)
    error = np.sum(design * interaction_parameters[targets], axis=1) - utility
    return float(np.dot(sample_weights, np.square(error)) / sample_weights.sum())


def _canonicalize_columns(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    for column in range(result.shape[1]):
        pivot = int(np.argmax(np.abs(result[:, column])))
        if result[pivot, column] < 0:
            result[:, column] *= -1.0
    return result


def _spectral_initialization(
    left: np.ndarray,
    right: np.ndarray,
    targets: np.ndarray,
    utility: np.ndarray,
    sample_weights: np.ndarray,
    ridge: float,
) -> tuple[np.ndarray, np.ndarray]:
    joint = np.zeros((BID_FEATURE_DIM, BID_FEATURE_DIM), dtype=np.float64)
    for target in range(NODE_COUNT):
        selected = targets == target
        weighted_utility = sample_weights[selected] * utility[selected]
        denominator = float(sample_weights[selected].sum())
        moment = (
            left[selected].T @ (weighted_utility[:, None] * right[selected])
            + right[selected].T @ (weighted_utility[:, None] * left[selected])
        ) / (2.0 * denominator)
        joint += moment @ moment
    if float(np.linalg.norm(joint, ord="fro")) <= np.finfo(np.float64).eps:
        embedding = np.eye(BID_FEATURE_DIM, EMBEDDING_DIM, dtype=np.float64)
    else:
        eigenvalues, eigenvectors = np.linalg.eigh(joint)
        order = np.argsort(eigenvalues, kind="stable")[-EMBEDDING_DIM:][::-1]
        embedding = _canonicalize_columns(eigenvectors[:, order])

    left_embedding = left @ embedding
    right_embedding = right @ embedding
    design = _pair_design(left_embedding, right_embedding)
    parameters = np.zeros((NODE_COUNT, 3), dtype=np.float64)
    for target in range(NODE_COUNT):
        selected = targets == target
        target_design = design[selected]
        weights = sample_weights[selected]
        gram = target_design.T @ (weights[:, None] * target_design)
        cross = target_design.T @ (weights * utility[selected])
        parameters[target] = np.linalg.solve(gram + ridge * np.eye(3), cross)
    return embedding, parameters


@dataclass(frozen=True)
class BilinearFitDiagnostics:
    protocol_sha256: str
    row_count: int
    zero_weighted_mse: float
    spectral_weighted_mse: float
    final_weighted_mse: float
    best_weighted_mse: float
    selected_stage: str
    optimizer_updates: int
    weighted_mse_by_stage: tuple[tuple[str, float], ...]
    feature_rms_sha256: str


@dataclass(frozen=True)
class BilinearFitResult:
    model: StaticAnchoredBilinearModel
    diagnostics: BilinearFitDiagnostics


def _array_sha(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values, dtype="<f8")
    digest = hashlib.sha256(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def fit_static_anchored_bilinear(
    rows: PairInteractionTrainingRows,
    pair_bias: PairBias,
    *,
    protocol: BilinearFitProtocol = FROZEN_BILINEAR_FIT_PROTOCOL,
) -> BilinearFitResult:
    """Fit one frozen shared-embedding selector from train-only utility rows."""

    if not isinstance(rows, PairInteractionTrainingRows):
        raise ValueError("rows must be PairInteractionTrainingRows")
    if not isinstance(pair_bias, PairBias):
        raise ValueError("pair_bias must be PairBias")
    if protocol != FROZEN_BILINEAR_FIT_PROTOCOL:
        raise ValueError("bilinear fit protocol is frozen")

    weights = rows.sample_weights
    denominator = 2.0 * float(weights.sum())
    second_moment = (
        np.sum(weights[:, None] * np.square(rows.left_features), axis=0)
        + np.sum(weights[:, None] * np.square(rows.right_features), axis=0)
    ) / denominator
    feature_rms = np.maximum(
        np.sqrt(second_moment), FROZEN_BILINEAR_FIT_PROTOCOL.feature_rms_floor
    )
    left = rows.left_features / feature_rms
    right = rows.right_features / feature_rms
    embedding, parameters = _spectral_initialization(
        left,
        right,
        rows.target_nodes,
        rows.residual_utility,
        weights,
        FROZEN_BILINEAR_FIT_PROTOCOL.spectral_interaction_ridge,
    )

    zero_mse = float(np.dot(weights, np.square(rows.residual_utility)) / weights.sum())
    spectral_mse = _weighted_mse(
        left, right, rows.target_nodes, rows.residual_utility, weights,
        embedding, parameters,
    )
    best_mse = zero_mse
    best_embedding = np.zeros_like(embedding)
    best_parameters = np.zeros_like(parameters)
    selected_stage = "zero_interaction"
    if spectral_mse < best_mse:
        best_mse = spectral_mse
        best_embedding = embedding.copy()
        best_parameters = parameters.copy()
        selected_stage = "spectral_initialization"

    first_moment_embedding = np.zeros_like(embedding)
    second_moment_embedding = np.zeros_like(embedding)
    first_moment_interaction = np.zeros_like(parameters)
    second_moment_interaction = np.zeros_like(parameters)
    schedule_rng = np.random.default_rng(
        np.random.SeedSequence([FROZEN_BILINEAR_FIT_PROTOCOL.seed, 2])
    )
    updates = 0
    loss_trace: list[tuple[str, float]] = [("spectral_initialization", spectral_mse)]
    protocol_values = FROZEN_BILINEAR_FIT_PROTOCOL
    for epoch in range(1, protocol_values.epochs + 1):
        permutation = schedule_rng.permutation(len(left))
        for start in range(0, len(left), protocol_values.batch_size):
            indices = permutation[start : start + protocol_values.batch_size]
            _, grad_embedding, grad_parameters = _objective_arrays(
                left[indices],
                right[indices],
                rows.target_nodes[indices],
                rows.residual_utility[indices],
                weights[indices],
                embedding,
                parameters,
                protocol_values.embedding_l2,
                protocol_values.interaction_l2,
            )
            gradient_norm = float(
                np.sqrt(
                    np.square(grad_embedding).sum()
                    + np.square(grad_parameters).sum()
                )
            )
            if gradient_norm > protocol_values.gradient_clip_norm:
                scale = protocol_values.gradient_clip_norm / gradient_norm
                grad_embedding *= scale
                grad_parameters *= scale
            updates += 1
            first_moment_embedding = (
                protocol_values.beta1 * first_moment_embedding
                + (1.0 - protocol_values.beta1) * grad_embedding
            )
            second_moment_embedding = (
                protocol_values.beta2 * second_moment_embedding
                + (1.0 - protocol_values.beta2) * np.square(grad_embedding)
            )
            first_moment_interaction = (
                protocol_values.beta1 * first_moment_interaction
                + (1.0 - protocol_values.beta1) * grad_parameters
            )
            second_moment_interaction = (
                protocol_values.beta2 * second_moment_interaction
                + (1.0 - protocol_values.beta2) * np.square(grad_parameters)
            )
            beta1_scale = 1.0 - protocol_values.beta1**updates
            beta2_scale = 1.0 - protocol_values.beta2**updates
            embedding -= protocol_values.learning_rate * (
                first_moment_embedding / beta1_scale
            ) / (
                np.sqrt(second_moment_embedding / beta2_scale)
                + protocol_values.adam_epsilon
            )
            parameters -= protocol_values.learning_rate * (
                first_moment_interaction / beta1_scale
            ) / (
                np.sqrt(second_moment_interaction / beta2_scale)
                + protocol_values.adam_epsilon
            )
        epoch_mse = _weighted_mse(
            left, right, rows.target_nodes, rows.residual_utility, weights,
            embedding, parameters,
        )
        if not np.isfinite(epoch_mse):
            raise ValueError("bilinear optimizer produced a non-finite objective")
        stage = f"adam_epoch_{epoch}"
        loss_trace.append((stage, epoch_mse))
        if epoch_mse < best_mse:
            best_mse = epoch_mse
            best_embedding = embedding.copy()
            best_parameters = parameters.copy()
            selected_stage = stage

    final_mse = loss_trace[-1][1]
    runtime_embedding = best_embedding / feature_rms[:, None]
    model = StaticAnchoredBilinearModel(
        pair_bias=pair_bias,
        embedding_model=LocalEmbeddingModel(runtime_embedding),
        interaction=interaction_from_unique_parameters(best_parameters),
    )
    diagnostics = BilinearFitDiagnostics(
        protocol_sha256=fit_protocol_sha256(protocol_values),
        row_count=len(left),
        zero_weighted_mse=zero_mse,
        spectral_weighted_mse=spectral_mse,
        final_weighted_mse=final_mse,
        best_weighted_mse=best_mse,
        selected_stage=selected_stage,
        optimizer_updates=updates,
        weighted_mse_by_stage=tuple(loss_trace),
        feature_rms_sha256=_array_sha(feature_rms),
    )
    return BilinearFitResult(model=model, diagnostics=diagnostics)


__all__ = [
    "BilinearFitDiagnostics",
    "BilinearFitProtocol",
    "BilinearFitResult",
    "FROZEN_BILINEAR_FIT_PROTOCOL",
    "PairInteractionTrainingRows",
    "bilinear_objective_and_gradients",
    "fit_protocol_sha256",
    "fit_static_anchored_bilinear",
]
