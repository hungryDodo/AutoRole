# Repository cleanup checkpoint

2026-10-20; branch `research/p1-data-semantics-20260901`; starting HEAD `181097f9`.
Scope: refreshed whole-tree structural/reference review, followed by safe code consolidation.
This replaces the previous summary; earlier cleanup details remain in Git, not another archive.

## Actual changes

| Removed duplicate implementation | Consumers consolidated | Existing implementation reused |
|---|---:|---|
| Intel load-aware tree node-ID normalization | 1 module | Already-imported `intel_directed_link._node_id` |
| Intel receiver-delay qualification thresholds | 1 module | Already-imported `intel_dynamic_receiver_teacher_experiment._qualifies` |

- Two duplicate function bodies actually removed across two production files.
  Those files: **825 → 802 lines; 38,457 → 37,265 bytes** (net −23 lines / −1,192 bytes).
- Two existing test files gain identity and boundary regressions; no test is removed or weakened.
  Boolean/blank node IDs remain invalid; NumPy integers and stripped strings stay valid.
  Gain/seed/block thresholds stay inclusive; a zero bootstrap lower bound still fails.
- Both dependencies already existed. No new helper layer, import cycle or dependency is added.
- No algorithm, dataset/config value, split, metric, threshold, model, raw result or dependency changes.
- This summary is updated in place. Previous cleanup commits, including `597dac03`, are not
  counted again. No new report, ledger, archive, Skill or harness is introduced.

## Whole-tree coverage and retention

The no-symlink-following scan covers **3,830 regular files / 495 directories including root**,
about **3.21 GB**, excluding `.git` and `.venv`. File/directory counts remain unchanged.
This is a code/context reduction, **not a bulk disk-space reduction**.

Regular files reviewed structurally by area: src 587; scripts 284; tests 438; configs 291;
firmware 67; docs 7; outputs 1,655; runs 118; artifacts 21; data 5; legacy .researchops 322.
Other root/dashboard/control files are included. Source/test ASTs and entry/import references
were checked, with semantic review of consolidation candidates—not every historical source
line reread or every experiment independently reproduced.

- **527 index records / 2,352 references / 2,033 unique artifacts / 3,033,102,592 bytes** retained.
  All indexed paths exist and sizes match; IDs are unique. This is not a fresh full-store hash audit.
- Index, source register and AGENTS remain byte-identical to starting HEAD. Only existing cleanup
  checkpoint fields in the active state are refreshed; research goal/decision/next action stay intact.
  Guide + active state: **249 lines**; no historical instruction preload or new governance.
- All runs, hardware artifacts, local source files and legacy indexed raw evidence are kept,
  including real negative, failed, closed and superseded results.
- 86 unindexed P1 support/restoration files (965,985 bytes) stay protected by the existing review queue.
  All 11 paid-prefix files are now indexed, including the completed saved-result audit.
- Two legacy runtime config/log files outside the index are infrastructure, not disposable outputs.
  Historical delivery ZIPs remain; their external identity dependencies are not resolved.
- No project cache, nonempty byte-identical tracked file, or safely disposable whole
  experiment/test file was established. Similar names, old dates and negative outcomes are not
  deletion criteria. The identical Room Climate gate bodies stay separate to preserve local
  dependency/monkeypatch behavior until there is a useful shared-interface change.
- Protected pre-existing Makefile edits and four weekly-package repair scripts/tests retain
  their recorded bytes and are excluded from the cleanup commit.
- One worktree, two meaningful local branches, no stash; no disposable branch/worktree identified.
  ResearchOps, hooks, firmware, rights/licenses and the research Goal remain untouched.

## Fresh verification

- **317 relevant tests passed in 6.37 s**, with four expensive evidence-replay checks deselected.
  Coverage includes Intel routing/receiver behavior, provenance, repository hygiene and index checks.
  The two new identity regressions first failed against the duplicate bodies, then passed.
- AST comparison confirms both removed bodies are identical to the existing functions reused.
- Source-free non-writing receiver CLI dry-runs are exercised by the focused tests, without `--actual`.
- **1,303 Python files compile without bytecode; 292 YAML/YML, two JSON and five TOML parse**.
  Protected five-file work and the index remain byte-identical. `git diff --check` passes.
- Single-thread, low-priority checks with 25-second / 1-GiB stage bounds.
  No training, preprocessing, experimental rerun, download, hardware operation or long suite.

Maintenance is complete. Goal remains ACTIVE and scientifically incomplete.
Paid-prefix saved-result audit is complete and its negative result is retained; native sample-clock
and geometry admission remain next. This cleanup performs no source acquisition or experiment.
