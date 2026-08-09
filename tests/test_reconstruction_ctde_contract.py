from __future__ import annotations

from copy import deepcopy

import pytest

from autorole.models.cell import AutoRoleCell
from autorole.train.reconstruction_ctde_contract import (
    compact_reconstruction_ctde_result,
    validate_reconstruction_ctde_parent,
)
from test_reconstruction_policy import _cfg


def _checkpoint() -> dict:
    cfg = _cfg()
    return {
        "stage": "multitask_qat",
        "seed": 7,
        "data_fingerprint": "a" * 64,
        "deployable_reconstruction_head": True,
        "cfg": cfg,
        "model": AutoRoleCell(cfg).state_dict(),
        "task_weights": {
            "reconstruction": 1.0,
            "forecast": 0.0,
            "aggregation": 0.0,
            "event": 0.0,
        },
    }


def test_reconstruction_ctde_parent_contract_accepts_exact_qat_lineage() -> None:
    checkpoint = _checkpoint()

    cfg, state = validate_reconstruction_ctde_parent(
        checkpoint, processed_fingerprint="a" * 64, seed=7
    )

    assert cfg is checkpoint["cfg"]
    assert state is checkpoint["model"]
    assert compact_reconstruction_ctde_result({"policy": object(), "critic": object(), "x": 1}) == {"x": 1}


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"stage": "multitask_pretrain"}, "multitask_qat"),
        ({"seed": 13}, "run seed"),
        ({"data_fingerprint": "b" * 64}, "fingerprints"),
        ({"deployable_reconstruction_head": False}, "deployable"),
    ],
)
def test_reconstruction_ctde_parent_contract_rejects_incompatible_lineage(
    mutation, message
) -> None:
    checkpoint = deepcopy(_checkpoint())
    checkpoint.update(mutation)

    with pytest.raises(ValueError, match=message):
        validate_reconstruction_ctde_parent(
            checkpoint, processed_fingerprint="a" * 64, seed=7
        )
