# P0 reproducibility inputs

`environment.json` binds the dependency, toolchain, board-map, and selected-artifact inputs for the
2026-08-23 clean-checkout artifact-closure Gate. It does not claim that a board was inventoried or
used during P0; the board files are identity inputs only.

The complete historical test dependency is distributed separately as
`AutoRole_p0_researchops_evidence_20260823_v2.tar.zst`; its exact size and SHA-256 are bound in
`environment.json`. Keeping this 135 MB artifact outside the source commit avoids placing sealed
results and raw power captures into ordinary Git history. It is extracted only into the ignored
`.researchops/` path of a clean checkout.

The v2 archive excludes the transient
`.researchops/state/tmp-g2e-training-test-20260820/` pytest tree. That directory contained no
retained evidence and included absolute symlinks back to the originating worktree; excluding it
keeps the clean-checkout artifact self-contained. The archive contains only directories and
regular files, with no duplicate, absolute, parent-traversal, symlink, hardlink, or device entry.
The P0 test rechecks the bound archive blob, member count, member types and sole top-level root.
Materialization is permitted only in a fresh checkout whose tracked `.researchops/` overlaps have
already been shown byte-identical; it is not a repair command for a reused evidence tree.

The complete suite additionally needs 27 ignored run/prepared-data inputs. They are distributed as
`AutoRole_p0_suite_support_20260823_v2.tar.zst`; `support_manifest.json` binds every member's path,
SHA-256, size, and mode. Extraction uses `--keep-old-files`, so any collision fails rather than
silently preserving or replacing an existing result. Official raw source files are not copied into
either artifact; `raw_input_manifest.json` binds the 14 files used by the retained read-only tests.
`toolchain_manifest.json` records the exact Python/uv/host-tool identities and the locked Zephyr
and SDK boundary used for this P0 checkout.

The clean-checkout commit and exact command outcomes are recorded by the annotated P0 Git tag.
Environment creation is offline and frozen. The CPU acceptance and selected-metrics commands start
through the hash-bound static BusyBox `env -i` path and admit only the recorded environment
variables; the tests also require the process working directory to be the physical repository root.
The selected-metrics command is read-only. No
non-dry experiment, firmware flash, serial endpoint, BLE radio, J-Link, PPK2, or external sensor is
part of this Gate.
