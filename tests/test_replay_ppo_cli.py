from __future__ import annotations

import json
import numpy as np
from pathlib import Path
import subprocess
import sys

import torch

from autorole.data.types import save_sensor_graph
from autorole.sim.data_replay import BINARY_BALANCED_SAMPLING_POLICY
from autorole.train.checkpoints import processed_fingerprint, split_fingerprint
from replay_test_support import (
    binary_segment_data as _binary_segment_data,
    replay_config as _config,
    warm_start as _warm_start,
)


ROOT = Path(__file__).resolve().parents[1]


def _checkpoint(tmp_path: Path, stage: str, *, virtual: bool = False) -> tuple[Path, Path]:
    cfg = _config()
    data = _binary_segment_data()
    data.edge_index = np.asarray(
        [[0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]], dtype=np.int64
    )
    data.edge_weight = np.ones(data.edge_index.shape[1], dtype=np.float32)
    data.metadata["graph_provenance"] = "fixture/edges.csv"
    if virtual:
        data.metadata.update(
            coordinate_provenance="seeded_virtual_uniform:seed=23",
            graph_provenance="seeded_virtual:random_connected:seed=23",
            topology_claim="communication_domain_randomization_not_physical_geometry",
        )
    processed = tmp_path / "processed"
    checkpoint = tmp_path / f"{stage}.pt"
    save_sensor_graph(data, processed)
    torch.save(
        {
            "stage": stage,
            "cfg": cfg,
            "model": _warm_start(cfg),
            "data_fingerprint": processed_fingerprint(processed),
            "split_id": split_fingerprint(data.split.train),
        },
        checkpoint,
    )
    return processed, checkpoint


def _run(*arguments: str) -> dict:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts/train/train_replay_ppo.py"), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def test_replay_ppo_cli_dry_run_validates_checkpoint_contract(tmp_path: Path) -> None:
    processed, checkpoint = _checkpoint(tmp_path, "student")
    payload = _run(
        "--processed",
        str(processed),
        "--checkpoint",
        str(checkpoint),
        "--methods",
        "ippo_direct",
        "rmappo_latent",
        "--topology-regime",
        "episode_hybrid",
        "--role-update-mode",
        "periodic",
        "--role-update-interval",
        "3",
        "--signal-holdout-fraction",
        "0.3333333333333333",
        "--signal-holdout-channel",
        "0",
        "--signal-holdout-seed",
        "41",
        "--dry-run",
    )

    assert payload["dry_run"] is True
    assert payload["optimized_action"] == "five_stochastic_resource_gates_only"
    assert payload["replay_sampling_policy"] == BINARY_BALANCED_SAMPLING_POLICY
    assert payload["variants"] == ["ippo_direct", "rmappo_latent_d5"]
    assert payload["replay_topology_spec"]["mode"] == "episode_hybrid"
    assert payload["role_update"]["mode"] == "periodic"
    assert payload["role_update"]["interval"] == 3
    assert payload["signal_holdout"] == {
        "channel": 0,
        "fraction": 1 / 3,
        "seed": 41,
    }
    assert payload["model_selection_metric"].startswith("held_system_auprc")
    assert "only when" in payload["role_update_likelihood_semantics"]
    assert len(payload["physical_topology_hash"]) == 64
    assert payload["training_budget"]["updates"] == 12
    assert payload["training_budget"]["evaluation_split"] == "val"


def test_replay_ppo_experiment_config_is_validated_and_cli_can_override(
    tmp_path: Path,
) -> None:
    processed, checkpoint = _checkpoint(tmp_path, "student")
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(
        json.dumps(
            {
                "schema": "autorole.replay-ppo-experiment",
                "schema_version": 1,
                "arguments": {
                    "processed": str(processed),
                    "checkpoint": str(checkpoint),
                    "methods": ["ippo_direct"],
                    "seeds": [7, 13],
                    "topology_regime": "seeded_virtual",
                    "role_update_mode": "every_step",
                    "device": "cpu",
                },
            }
        ),
        encoding="utf-8",
    )
    payload = _run(
        "--experiment-config",
        str(experiment),
        "--topology-regime",
        "episode_hybrid",
        "--role-update-mode",
        "periodic",
        "--role-update-interval",
        "3",
        "--dry-run",
    )

    assert payload["experiment_config"]["path"] == str(experiment)
    assert len(payload["experiment_config"]["sha256"]) == 64
    assert payload["variants"] == ["ippo_direct"]
    assert payload["seeds"] == [7, 13]
    assert payload["replay_topology_spec"]["mode"] == "episode_hybrid"
    assert payload["role_update"]["mode"] == "periodic"
    assert payload["role_update"]["interval"] == 3


def test_replay_ppo_cli_accepts_supported_supervised_warm_starts(
    tmp_path: Path,
) -> None:
    for stage in ("multitask_pretrain", "neighbor_recovery_finetune"):
        stage_dir = tmp_path / stage
        stage_dir.mkdir()
        processed, checkpoint = _checkpoint(
            stage_dir, stage, virtual=stage == "multitask_pretrain"
        )
        payload = _run(
            "--processed",
            str(processed),
            "--checkpoint",
            str(checkpoint),
            "--methods",
            "rmappo_latent",
            "--topology-regime",
            "seeded_virtual",
            "--dry-run",
        )

        assert payload["checkpoint_stage"] == stage
        assert payload["policy_topology_regime"] == "seeded_virtual"
        assert payload["processed_topology_provenance"]["edge_count"] > 0
        assert payload["paper_eligible"] is False


def test_replay_content_cli_accepts_episode_hybrid_dry_run(tmp_path: Path) -> None:
    processed, checkpoint = _checkpoint(tmp_path, "student")
    destination = tmp_path / "content.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/evaluate/eval_replay_content.py"),
            "--processed",
            str(processed),
            "--checkpoint",
            str(checkpoint),
            "--topology-mode",
            "episode_hybrid",
            "--out",
            str(destination),
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(completed.stdout)
    assert payload["topology"]["mode"] == "episode_hybrid"
    assert payload["intervention"] == "all_on_gates"
    assert payload["held_out_test_consulted"] is False
    assert not destination.exists()


def test_replay_content_cli_keeps_test_split_locked_by_default(tmp_path: Path) -> None:
    processed, checkpoint = _checkpoint(tmp_path, "student")
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/evaluate/eval_replay_content.py"),
            "--processed",
            str(processed),
            "--checkpoint",
            str(checkpoint),
            "--split",
            "test",
            "--out",
            str(tmp_path / "content.json"),
            "--dry-run",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 2
    assert "--allow-test" in completed.stderr
