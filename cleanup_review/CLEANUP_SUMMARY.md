# Repository convergence checkpoint

Updated: 2026-10-19. Branch: `research/p1-data-semantics-20260901`.
The full research Goal remains ACTIVE. Cleanup is a prerequisite, not scientific completion.
This file replaces duplicated cleanup narration; detailed prior checks remain in Git `b0c1501`.

## Whole-project coverage

- Inventoried every regular worktree file outside `.git`, including ignored evidence and the
  installed environment. Did not follow external Skill links into another project.
- Reviewed source/test/config references, firmware build wiring, CLI consumers, documentation,
  the single experiment index and all five local evidence stores. This is structural coverage
  plus targeted semantic review, not a claim to have manually read every historical line.
- The final pass found no further definite unused component or identical project source copy
  over 256 bytes among 1,643 inspected small code/config/document files. Compatibility code,
  executable CLIs and unique regression tests were not deleted merely for looking old.

## Actual removal and consolidation — separate boundaries

| Completed action | Actual scope | Preservation |
|---|---|---|
| Initial cleanup | 971 files: 12 closed UWA source/CLI/config/test files (2,153 lines / 89,823 B), 918 cache files (15,779,350 B), 36 extracted execution-pack files (201,082 B), 5 derived dashboard QA files (1,735,476 B) | Both UWA raw hashes verified; exact configs recoverable in Git; extracted pack matched retained ZIP |
| Follow-up cleanup | 4 closed ChirpBox bounded-rework files (1,061 lines / 43,524 B), 26-line config stanza and one suite mapping | Both negative results retained (100,579 / 24,757 B); exact configs/code reachable at `cf72b75f` / `f9a52bcb`; shared monitoring remains |
| Final convergence | No additional safe file deletion found; removed repeated historical validation narration from startup state and merged this overlapping report | Full Goal, current result, three hypotheses, source boundaries and exact next action retained; history in Git/index |

The 975-file cumulative removal is **not** a new deletion count for this final pass.
Tests were removed only with their inactive implementation, not to turn an active regression green.
README command duplication was already consolidated (171 → 141 lines); old one-off runners
remain recoverable through the single index and Git rather than a new archive tree.

## Current size and evidence

| Metric | Initial cleanup boundary | Final-pass inventory |
|---|---:|---:|
| Regular worktree files, including environment, excluding `.git` | 32,637 before / 31,666 after | 31,692 |
| Worktree logical bytes | about 7.85 GB before / 7.83 GB after | about 7.96 GB |
| Environment bytes | about 5.18 GB | 5,182,727,269 |
| Index records / unique artifact paths | 478 / 844 | 486 / 852 |
| Protected indexed bytes | about 2.47 GB | 2,603,298,226 |
| Retained test files / function definitions | 422 after initial cleanup | 430 / 2,863 |
| Default guide + state | 333 before initial cleanup | 242 lines |

The intervening file/byte increase is retained research code and indexed results, not new clutter.
Final-pass counts include existing untracked packaging work and ignored generated dashboard views.
All 852 artifact paths and declared sizes match. The first 483 index rows are byte-for-byte
unchanged from `b0c1501`; all three later raw hashes match. This was **not** a fresh 2.60 GB rehash.
There are still 90 unindexed support/operational files (969,890 B); unindexed is not disposable.
No new cache/build garbage was found outside the retained environment.

## Fresh final checks

- All 1,291 project Python files compile without execution/bytecode; all 279 YAML/JSON configs
  and current TOML files parse. No new training, preprocessing, native evaluation or hardware run.
- 83 relevant tests and 8 subtests passed in 1.60 s. One full-index rehash test was deliberately
  deselected. The duplicate-ZIP warning is an intentional rejection fixture, not delivery damage.
- Suite mappings cover every retained test exactly once: unit 337, integration 42, hardware-host
  39, confirmatory 3, long-run 9. These are file counts, not collected parametrized case counts.
- Dashboard rebuilt: 14 indexed headline hashes/sizes verified; all 14 renderers, navigation,
  filtering, charts, evidence IDs and standalone assets pass. Corrected “no alarms” to “no alarm
  flips” and “1,152 actions” to “1,152 scoring endpoints”; a failing-then-passing check guards it.
- Current action-value screen, both execution failures and prior positive/negative results remain
  intact. Chronological helper dataflow tests pass; its new native pilot has **not** been run.
- Checks ran serially at nice19/idle I/O, bounded by 25 s / 1 GiB, with one numerical thread.
  Memory PSI avg10 was 0; available RAM exceeded 10 GiB at the final check boundary.

## Preserved work and continuation

The three concrete groups in `HUMAN_REVIEW_QUEUE.csv` remain: four untracked weekly-package
files and their two Makefile mappings; 88 P1 historical support files; two repaired ZIP deliveries.
They were not overwritten, moved, deleted or bundled into our commits. All firmware, measurements,
licenses, source/rights notes, original delivery ZIPs and indexed failures/negatives were preserved.
No plugin/hook/Agent infrastructure, branch, worktree or remote history was cleaned or replaced.

No further deletion is justified by this pass. The repository is a usable leaner continuation
point, not evidence of a successful role mechanism. Next action remains the bounded chronological
out-of-estimator-fit diagnostic in `ACTIVE_RESEARCH_STATE.yaml`; 2024/Detroit stay closed.
