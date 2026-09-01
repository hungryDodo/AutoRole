"""Frozen December source boundary and structure-only FlockLab preflight."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import stat
from typing import BinaryIO
import zipfile

import yaml

from autorole.data.flocklab_sky_trace import (
    CSV_FIELDS,
    JULY_OCTOBER_COMMON_NODE_IDS,
)


SCHEMA = "autorole.flocklab_kl_ucb_plus_december_confirmation.v1"
TASK_ID = "flocklab_kl_ucb_plus_december_confirmation_v1"
DECEMBER_ARCHIVE_NAME = "2019-12_preprocessed_all.zip"
DECEMBER_ARCHIVE_URL = (
    "https://zenodo.org/api/records/3731498/files/"
    "2019-12_preprocessed_all.zip/content"
)
DECEMBER_ARCHIVE_MD5 = "150a215edaf2909d0707377b37fd40d4"
DECEMBER_ARCHIVE_BYTES = 2_820_597


@dataclass(frozen=True)
class FreshFlockLabConfig:
    task_id: str
    archive_name: str
    archive_url: str
    archive_md5: str
    archive_bytes: int
    required_node_ids: tuple[int, ...]
    cases: int
    min_static_improvement: float
    min_existing_feedback_improvement: float
    min_positive_cases: int
    min_identity_shuffle_improvement: float
    min_schedule_change: float
    require_block_interval_low_above_zero: bool
    require_equal_modeled_work: bool

    def validate(self) -> None:
        if (
            self.task_id,
            self.archive_name,
            self.archive_url,
            self.archive_md5,
            self.archive_bytes,
            self.required_node_ids,
        ) != (
            TASK_ID,
            DECEMBER_ARCHIVE_NAME,
            DECEMBER_ARCHIVE_URL,
            DECEMBER_ARCHIVE_MD5,
            DECEMBER_ARCHIVE_BYTES,
            JULY_OCTOBER_COMMON_NODE_IDS,
        ):
            raise ValueError("fresh FlockLab source identity changed")
        if (
            self.cases,
            self.min_positive_cases,
            self.min_static_improvement,
            self.min_existing_feedback_improvement,
            self.min_identity_shuffle_improvement,
            self.min_schedule_change,
        ) != (6, 4, 0.15, 0.03, 0.10, 0.15):
            raise ValueError("fresh FlockLab confirmation gate changed")
        if not (
            self.require_block_interval_low_above_zero
            and self.require_equal_modeled_work
        ):
            raise ValueError("fresh FlockLab safety checks changed")


def _exact_sections(document: dict[str, object]) -> None:
    expected_recipe = {
        "fit_tests": 74,
        "tune_tests": 74,
        "development_tests": 75,
        "candidate_pool_size": 3,
        "direct_prr_max": 0.5,
        "static_two_hop_prr_min": 0.5,
        "packets_per_source_test": 100,
        "block_ack_link_hops_per_source_test": 2,
        "route_command_link_hops_per_source_test": 2,
    }
    expected_policy = {
        "name": "reset_kl_ucb_plus",
        "reward_range": [0.0, 1.0],
        "initialization": "pull_each_july_fit_ranked_candidate_once",
        "index": "max_q_where_n_bernoulli_kl_empirical_mean_q_le_log_t_over_n",
        "reset": "confirmation_month_starts_with_empty_reward_history",
        "update": "only_the_selected_route_reward_after_the_action",
        "tie_break": "lowest_relay_node_id",
        "primary_source": "https://www.jmlr.org/papers/volume25/21-0916/21-0916.pdf",
    }
    expected_controls = {
        "primary": "july_fit_static",
        "whole_arms": [
            "july_fit_static",
            "july_frozen_round_robin",
            "july_frozen_ema_feedback",
            "reset_kl_ucb_c0",
        ],
        "identity_control": "reset_kl_ucb_plus_shifted_reward_identity",
        "privileged_diagnostics": [
            "month_hindsight_static",
            "current_full_matrix",
            "previous_full_matrix",
        ],
    }
    if document.get("recipe") != expected_recipe:
        raise ValueError("fresh FlockLab July recipe changed")
    if document.get("policy") != expected_policy:
        raise ValueError("fresh FlockLab policy changed")
    if document.get("controls") != expected_controls:
        raise ValueError("fresh FlockLab controls changed")
    boundary = document.get("information_boundary")
    if not isinstance(boundary, dict) or boundary.get("forbidden") != [
        "current_unselected_prr",
        "future_prr",
        "month_label_feature",
        "post_outcome_roster_change",
        "parameter_retuning",
        "later_months",
        "hardware",
        "BLE",
        "energy",
    ]:
        raise ValueError("fresh FlockLab information boundary changed")


def load_fresh_flocklab_config(path: str | Path) -> FreshFlockLabConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError("invalid fresh FlockLab config schema")
    if document.get("task_id") != TASK_ID:
        raise ValueError("invalid fresh FlockLab task identity")
    source = document.get("source")
    evaluation = document.get("evaluation")
    if not isinstance(source, dict) or not isinstance(evaluation, dict):
        raise ValueError("incomplete fresh FlockLab config")
    archive = source.get("archive")
    if not isinstance(archive, dict):
        raise ValueError("missing fresh FlockLab archive identity")
    expected_source_fields = {
        "development_month": "2019-07",
        "confirmation_month": "2019-12",
        "platform": "sky",
        "official_record": "https://zenodo.org/records/3731498",
        "structural_rule": (
            "retain_every_timestamp_with_all_directed_pairs_on_the_prefrozen_24_node_roster"
        ),
        "structure_profile_required_before_scientific_run": True,
        "july_retained_tests": 223,
    }
    if any(source.get(key) != value for key, value in expected_source_fields.items()):
        raise ValueError("fresh FlockLab source boundary changed")
    if evaluation.get("one_scientific_run") is not True or evaluation.get(
        "confirmation_evidence"
    ) is not True or evaluation.get("report_standard_kl_ucb_comparison") is not True:
        raise ValueError("fresh FlockLab execution boundary changed")
    _exact_sections(document)
    config = FreshFlockLabConfig(
        task_id=TASK_ID,
        archive_name=str(archive.get("name")),
        archive_url=str(archive.get("url")),
        archive_md5=str(archive.get("official_md5")),
        archive_bytes=int(archive.get("bytes", -1)),
        required_node_ids=tuple(int(node) for node in source.get("common_node_ids", ())),
        cases=int(evaluation.get("cases", -1)),
        min_static_improvement=float(evaluation.get("min_static_improvement", -1)),
        min_existing_feedback_improvement=float(
            evaluation.get("min_existing_feedback_improvement", -1)
        ),
        min_positive_cases=int(evaluation.get("min_positive_cases", -1)),
        min_identity_shuffle_improvement=float(
            evaluation.get("min_identity_shuffle_improvement", -1)
        ),
        min_schedule_change=float(evaluation.get("min_schedule_change", -1)),
        require_block_interval_low_above_zero=bool(
            evaluation.get("require_block_interval_low_above_zero")
        ),
        require_equal_modeled_work=bool(
            evaluation.get("require_equal_modeled_work")
        ),
    )
    config.validate()
    return config


def _open_verified_archive(path: Path, config: FreshFlockLabConfig) -> tuple[BinaryIO, str]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    stream = os.fdopen(descriptor, "rb")
    metadata = os.fstat(stream.fileno())
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != config.archive_bytes:
        stream.close()
        raise ValueError("fresh FlockLab archive type or size mismatch")
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        sha256.update(chunk)
        md5.update(chunk)
    if md5.hexdigest() != config.archive_md5:
        stream.close()
        raise ValueError("fresh FlockLab official MD5 mismatch")
    stream.seek(0)
    return stream, sha256.hexdigest()


def _required_int(row: dict[str, str | None], field: str, line: int) -> int:
    value = row.get(field)
    if value in (None, ""):
        raise ValueError(f"missing {field} on fresh FlockLab line {line}")
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"invalid {field} on fresh FlockLab line {line}") from error


def profile_fresh_flocklab_structure(
    path: str | Path, config: FreshFlockLabConfig
) -> dict[str, object]:
    """Inspect source integrity and completeness without computing any policy metric."""
    config.validate()
    source, sha256 = _open_verified_archive(Path(path), config)
    month = "2019-12"
    expected_members = {
        f"{month}/",
        f"{month}/{month}_FlockLab_dpp-cc430.csv",
        f"{month}/{month}_FlockLab_sky.csv",
    }
    sky_member = f"{month}/{month}_FlockLab_sky.csv"
    try:
        with source, zipfile.ZipFile(source) as archive:
            members = archive.infolist()
            names = [member.filename for member in members]
            if len(names) != len(set(names)) or set(names) != expected_members:
                raise ValueError("fresh FlockLab archive member roster mismatch")
            for member in members:
                item = PurePosixPath(member.filename)
                mode = member.external_attr >> 16
                if item.is_absolute() or ".." in item.parts or stat.S_ISLNK(mode):
                    raise ValueError(f"unsafe fresh FlockLab member: {member.filename}")
            member_sizes = {member.filename: member.file_size for member in members}
            with archive.open(sky_member) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
                reader = csv.DictReader(text)
                if tuple(reader.fieldnames or ()) != CSV_FIELDS:
                    raise ValueError("fresh FlockLab SKY header mismatch")
                edges_by_test: dict[int, dict[tuple[int, int], tuple[int, str]]] = {}
                all_nodes: set[int] = set()
                blank = partial = duplicates = disagreements = valid = 0
                for line, row in enumerate(reader, start=2):
                    if None in row:
                        raise ValueError(f"extra columns on fresh FlockLab line {line}")
                    test = _required_int(row, "test_number", line)
                    fields = [row.get(key) for key in ("snd_id", "rcv_id", "rcv_total", "rcv_stream")]
                    if all(value in (None, "") for value in fields):
                        blank += 1
                        continue
                    if any(value in (None, "") for value in fields):
                        partial += 1
                        continue
                    bits = str(row["rcv_stream"])
                    if len(bits) < 100:
                        partial += 1
                        continue
                    if len(bits) != 100 or set(bits) - {"0", "1"}:
                        raise ValueError(f"invalid fresh FlockLab stream on line {line}")
                    if tuple(_required_int(row, key, line) for key in ("rf_channel", "tx_power", "payload")) != (26, 0, 8):
                        raise ValueError(f"unexpected fresh FlockLab SKY configuration on line {line}")
                    source_id = _required_int(row, "snd_id", line)
                    receiver_id = _required_int(row, "rcv_id", line)
                    total = _required_int(row, "rcv_total", line)
                    if source_id == receiver_id or not bits.count("1") <= total <= 100:
                        raise ValueError(f"invalid fresh FlockLab edge row {line}")
                    disagreements += int(total != bits.count("1"))
                    edge = (source_id, receiver_id)
                    value = (total, bits)
                    prior = edges_by_test.setdefault(test, {}).setdefault(edge, value)
                    if prior != value:
                        raise ValueError(f"conflicting duplicate fresh FlockLab edge {test}/{edge}")
                    duplicates += int(prior is not value)
                    all_nodes.update(edge)
                    valid += 1
    except Exception:
        if not source.closed:
            source.close()
        raise
    required_edges = {
        (left, right)
        for left in config.required_node_ids
        for right in config.required_node_ids
        if left != right
    }
    retained = sorted(
        test for test, edges in edges_by_test.items() if required_edges <= set(edges)
    )
    dropped = sorted(set(edges_by_test) - set(retained))
    return {
        "schema": "autorole.flocklab_fresh_structure_profile.v1",
        "task_id": config.task_id,
        "month": month,
        "archive_name": config.archive_name,
        "archive_bytes": config.archive_bytes,
        "archive_md5": config.archive_md5,
        "archive_sha256": sha256,
        "member_sizes": member_sizes,
        "sky_member": sky_member,
        "other_member": f"{month}/{month}_FlockLab_dpp-cc430.csv",
        "full_node_ids": sorted(all_nodes),
        "required_node_ids": list(config.required_node_ids),
        "raw_tests": len(edges_by_test),
        "retained_tests": len(retained),
        "dropped_incomplete_test_ids": dropped,
        "valid_csv_rows": valid,
        "blank_rows": blank,
        "partial_rows": partial,
        "duplicate_edge_rows": duplicates,
        "stream_total_disagreement_rows": disagreements,
        "policy_metrics_computed": False,
        "node_or_test_selection_from_outcomes": False,
    }


__all__ = [
    "DECEMBER_ARCHIVE_BYTES",
    "DECEMBER_ARCHIVE_MD5",
    "DECEMBER_ARCHIVE_NAME",
    "DECEMBER_ARCHIVE_URL",
    "FreshFlockLabConfig",
    "load_fresh_flocklab_config",
    "profile_fresh_flocklab_structure",
]
