# Repository cleanup summary

Date: 2026-08-31

Branch: `cleanup/repository-convergence-20260831`

Base: `main@de546e9acfe66f170534535575f4e9522129ac40`

## Scope and safety

This pass performed repository cleanup only. It did not run training, a scientific experiment,
fresh evaluation, a simulator scenario, firmware, hardware, BLE, PPK2, a long-run suite, or paper
work. Nothing was pushed or released, and no remote branch was changed.

The base worktree was clean. The only local branches were `main` and this cleanup branch, and the
repository had one worktree, so there was no merged worktree or temporary branch to remove. No
uncommitted human work was found.

## Size change

Exact tracked-tree measurements:

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Tracked files | 959 | 439 | -520 (-54.2%) |
| Tracked text lines | 313,285 | 82,779 | -230,506 (-73.6%) |
| Tracked bytes | 14,966,865 | 4,307,924 | -10,658,941 (-71.2%) |
| Experiment-index rows | 207 | 206 | -1 governance-only row |
| Experiment-index bytes | 402,214 | 329,447 | -72,767 (-18.1%) |

The working directory, excluding `.git` and the temporary validation environment, is
409,188,746 bytes with 1,152 files. The pre-cleanup footprint is reconstructed at approximately
694,872,411 bytes and 1,728 files from the exact tracked-tree delta plus the removed 84,812,701-byte
review ZIP and 190,212,023 bytes of unindexed artifacts. Directory metadata and old caches make
that pre-cleanup figure approximate; the tracked-tree figures above are exact.

Current main areas:

| Area | Files | Bytes | Reason retained |
|---|---:|---:|---|
| `src/` | 172 | 1,583,411 | Reusable data/model/simulator/export/hardware primitives |
| `scripts/` | 52 | 318,411 | Reusable CLIs grouped by responsibility |
| `tests/` | 116 | 746,602 | Formal unit, integration, hardware-host, and evidence checks |
| `configs/` | 20 | 34,884 | Reusable entry configs and protected hardware profiles |
| `docs/` | 5 | 65,176 | Architecture, evidence, data/license, integer, and PPK2 guidance |
| `firmware/` | 59 | 387,411 | Complete active nRF52840 source and generated assets |

## KEEP

- Kept the current shared-model nRF52840 source, firmware, generated headers/binary, reusable
  simulator/transport/data/export code, and their formal tests.
- Kept all configs referenced by current entry points and tests, including the three provisional
  hardware-energy profiles because they preserve real measurement provenance.
- Kept dataset source/license documentation and `configs/datasets/sources.yaml`; WESAD restrictions
  remain explicit.
- Kept `docs/ppk2.md`, board-farm code, board inventory/relay helpers, and hardware-host tests.
- Kept every valuable positive or negative raw result. The compact index binds 206 rows to 514
  unique raw files totaling 205,342,525 declared bytes; all 514 are present and hash-valid locally.
- Kept ignored dataset/source files. They were not treated as disposable build output.

## MERGE

- Replaced the six-file startup chain with one 56-line `AGENTS.md`; normal work now reads other
  files only when relevant.
- Consolidated current orientation into `README.md`, `docs/architecture.md`, `docs/evidence.md`,
  `docs/datasets.md`, `docs/integer_inference_contract.md`, and `docs/ppk2.md`.
- Reduced evidence governance to the existing `EXPERIMENT_INDEX.jsonl` plus one validator. The
  index keeps historical config paths and SHA-256 values without copying those contracts into the
  active tree.
- Removed embedded `legacy` payloads and contract/validator artifacts from the index while keeping
  every row's raw result bindings and conclusion.
- Grouped 38 root scripts under `data`, `sim`, `train`, `evaluate`, `export`, `hardware`,
  `evidence`, and `maintenance`; renamed three generic training modules by responsibility.
- Defined test layers in `tests/SUITES.md` and Make targets: unit, integration, hardware-host,
  confirmatory, and explicit long-run.

## DELETE

- Deleted `PLAN.md`, `SPEC.md`, the weekly report, the earlier cleanup report, three append-only
  planning files, and seven paper files. Git history remains the historical record.
- Deleted all 179 copied evidence/contract/receipt files. No giant replacement archive was made.
- Deleted 70 superseded configs, including all 56 one-shot experiment configs and the six-file
  parallel evidence registry.
- Deleted 110 closed-route source modules, 56 one-shot scripts, and 84 one-shot tests whose raw
  conclusions are indexed and whose reusable seams remain covered by formal tests.
- Deleted retired fleet, unattended-lab, release-frontier, copied-contract, terminal-registry,
  closed opportunity/N0/N1, and consumed causal-route machinery.
- Removed the obsolete root review ZIP and 55 unindexed local artifacts from the project tree;
  these were moved to the desktop trash for recoverability.
- Removed Python/test caches, an empty planning directory, and empty artifact directories. No
  tracked firmware asset was removed.

## Evidence and synchronization boundary

`EXPERIMENT_INDEX.jsonl` is the only active index. Raw evidence remains in ignored `artifacts/`,
`outputs/`, `runs/`, `data/`, and `.researchops/` stores. `.researchops` is local evidence, not a
plugin. Ordinary Git sync does not transfer those bytes; they need a separate backup before any
future local deletion.

Historical configs and one-shot runners now live only in Git history. The validator permits those
historical paths to be absent while still validating their stored SHA format and any config that
is present. `--require-local` requires and hashes every raw evidence file.

## Validation

All validation was single-threaded where numerical code was involved:

| Check | Result |
|---|---|
| Python compile of `src/` and `scripts/` | PASS |
| Static local-import audit | PASS, 0 missing modules |
| Active script/config/document reference audit | PASS, 0 actionable missing paths |
| Hand-written 600-line limit | PASS, 0 files over limit |
| Index strict local validation | PASS, 206 rows and 514/514 artifacts |
| Core unit tests | PASS, 112 tests |
| Bounded transport/episode integration tests | PASS, 49 tests |
| Index and repository-hygiene tests | PASS, 7 tests |
| Five CLI import/`--help` checks | PASS |
| `git diff --check` | PASS |

Not run: hardware-host suite, full integration suite, broad/long-run suite, training, simulator
execution, firmware build/flash, BLE, PPK2, or any scientific runner.

## Retained human work

No dirty or untracked human work existed at the base snapshot. Restored during review because it
was initially misclassified: board-farm/inventory/relay/smoke-acceptance code and test, three
provisional energy profiles, `docs/ppk2.md`, and the tracked trajectory binary.

## Human decisions still needed

1. Review this branch before merge; no push was performed.
2. Decide where to back up the 514 ignored raw evidence files and local source datasets. Do not
   delete `.researchops`, `runs`, `outputs`, `artifacts`, or `data` merely because Git ignores them.
3. If a later task needs retired code, recover the exact file from Git history rather than
   restoring whole planning/contract archives.

Cleanup is complete at this boundary. Further development requires a new human instruction.
