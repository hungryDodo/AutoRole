from __future__ import annotations

import json
from pathlib import Path

import pytest

import autorole.train.opportunity_pair_interaction_lifecycle as lifecycle
import autorole.train.opportunity_pair_interaction_publication as publication


def test_dry_plan_and_result_writers_are_create_once(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(lifecycle, "ROOT", tmp_path)
    target = "runs/opportunity/_exploratory/dry-plan.json"
    (tmp_path / "runs/opportunity/_exploratory").mkdir(parents=True)
    payload = {"safe": True}
    lifecycle.write_json_create_once(target, payload)
    with pytest.raises(ValueError, match="overwrite"):
        lifecycle.write_json_create_once(target, payload)


def test_publication_uses_held_fd_when_named_temp_is_swapped(
    monkeypatch, tmp_path: Path
) -> None:
    directory = tmp_path / "runs/opportunity/_exploratory"
    directory.mkdir(parents=True)
    outside = tmp_path / "outside.json"
    outside.write_text('{"attacker":true}\n', encoding="utf-8")
    original = publication._link_fd_no_replace

    def swap_then_link(source_fd: int, parent_fd: int, target: str) -> None:
        temporary = next(path for path in directory.iterdir() if ".tmp." in path.name)
        temporary.rename(directory / ".attacker-displaced-original")
        temporary.symlink_to(outside)
        original(source_fd, parent_fd, target)

    monkeypatch.setattr(publication, "_link_fd_no_replace", swap_then_link)
    target = "runs/opportunity/_exploratory/result.json"
    with publication.AnchoredEvidenceFile(tmp_path, target) as evidence:
        evidence.publish_json({"safe": True})
    written = directory / "result.json"
    assert written.is_file() and not written.is_symlink()
    assert json.loads(written.read_text(encoding="utf-8")) == {"safe": True}
    assert outside.read_text(encoding="utf-8") == '{"attacker":true}\n'


def test_publication_rejects_displaced_canonical_parent(tmp_path: Path) -> None:
    canonical = tmp_path / "runs/opportunity/_exploratory"
    canonical.mkdir(parents=True)
    displaced = tmp_path / "displaced-exploratory"
    target = "runs/opportunity/_exploratory/result.json"
    with publication.AnchoredEvidenceFile(tmp_path, target) as evidence:
        canonical.rename(displaced)
        canonical.mkdir()
        with pytest.raises(ValueError, match="canonical parent"):
            evidence.publish_json({"safe": True})
    assert not (canonical / "result.json").exists()
    assert not (displaced / "result.json").exists()


def test_publication_rejects_canonical_parent_symlink(tmp_path: Path) -> None:
    canonical = tmp_path / "runs/opportunity/_exploratory"
    canonical.mkdir(parents=True)
    displaced = tmp_path / "displaced-exploratory"
    target = "runs/opportunity/_exploratory/result.json"
    with publication.AnchoredEvidenceFile(tmp_path, target) as evidence:
        canonical.rename(displaced)
        canonical.symlink_to(displaced, target_is_directory=True)
        with pytest.raises(ValueError, match="pair-interaction"):
            evidence.publish_json({"safe": True})
    assert not (displaced / "result.json").exists()


def test_publication_detects_injected_post_link_parent_displacement_window(
    monkeypatch, tmp_path: Path
) -> None:
    canonical = tmp_path / "runs/opportunity/_exploratory"
    canonical.mkdir(parents=True)
    displaced = tmp_path / "displaced-exploratory"
    target = "runs/opportunity/_exploratory/result.json"
    original = publication._link_fd_no_replace

    def link_then_displace(source_fd: int, parent_fd: int, name: str) -> None:
        original(source_fd, parent_fd, name)
        canonical.rename(displaced)
        canonical.mkdir()

    monkeypatch.setattr(publication, "_link_fd_no_replace", link_then_displace)
    with publication.AnchoredEvidenceFile(tmp_path, target) as evidence:
        with pytest.raises(ValueError, match="canonical parent"):
            evidence.publish_json({"safe": True})
    assert not (canonical / "result.json").exists()
    assert not (displaced / "result.json").exists()


def test_publication_rejects_replaced_intermediate_directory(tmp_path: Path) -> None:
    canonical = tmp_path / "runs/opportunity/_exploratory"
    canonical.mkdir(parents=True)
    opportunity = canonical.parent
    displaced = tmp_path / "displaced-opportunity"
    target = "runs/opportunity/_exploratory/result.json"
    with publication.AnchoredEvidenceFile(tmp_path, target) as evidence:
        opportunity.rename(displaced)
        canonical.mkdir(parents=True)
        with pytest.raises(ValueError, match="canonical parent"):
            evidence.publish_json({"safe": True})
    assert not (canonical / "result.json").exists()
    assert not (displaced / "_exploratory/result.json").exists()
