"""Flash-layout contract construction for capacity searches."""

from __future__ import annotations

from pathlib import Path

from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.hardware.flash_layout import SINGLE_PROFILE, load_layout_manifest
from autorole.utils.provenance import file_evidence


def single_image_flash_contract(
    layout_manifest: str | Path,
    *,
    release_margin_bytes: int,
    acceptance_tool: str | Path,
) -> dict[str, object]:
    """Bind one non-OTA release budget to its manifest and audit tool."""

    margin = int(release_margin_bytes)
    if margin < 0:
        raise ValueError("release margin must be non-negative")
    layout, manifest_evidence = load_layout_manifest(layout_manifest)
    application = layout.single_application
    if margin >= application.size_bytes:
        raise ValueError("release margin leaves no single-image capacity")
    audit_evidence = file_evidence(
        acceptance_tool, purpose="slot_capacity_acceptance_tool"
    )
    identity = {
        "schema": "autorole.flash-layout-contract.v1",
        "profile": SINGLE_PROFILE,
        "layout_id": layout.layout_id,
        "board_target": layout.board_target,
        "layout_manifest_sha256": manifest_evidence["sha256"],
        "audit_tool_sha256": audit_evidence["sha256"],
        "physical_flash": layout.physical_flash.as_dict(),
        "application_region": application.as_dict(),
        "linker_capacity_bytes": layout.physical_flash.size_bytes,
        "release_margin_bytes": margin,
        "release_budget_bytes": application.size_bytes - margin,
        "dual_slot_ota_eligible": False,
    }
    return {
        **identity,
        "contract_sha256": canonical_sha256(identity),
        "layout_manifest": manifest_evidence,
        "acceptance_tool": audit_evidence,
        "acceptance_scope": "link_and_budget_only_no_address_boot_or_runtime",
    }


__all__ = ["single_image_flash_contract"]
