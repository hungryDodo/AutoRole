# Repository cleanup checkpoint

2026-10-21; branch `research/p1-data-semantics-20260901`; latest pass starts at `947a8c7a`.
This updates the existing cleanup checkpoint, not a second ledger. The earlier consolidation is
retained in `f1f85d09`. Coverage is all-directory inventory, code duplicate/reference review and
complete indexed artifact-byte verification, not every historical line reread or experiment rerun.

## Actual MERGE / DELETE

- Latest pass removes repeated fixture bodies from nine suites: five Beijing PM2.5 model copies,
  two FlockLab trace/roster/pool copies, and two room-climate measurement copies. Two small shared
  helpers and the existing room-climate helper replace these bodies; the reporting wrapper keeps
  its 96-row default, while timing/content keeps 64. Distinct Beijing traces remain distinct.
  **142 lines removed net**, including helpers; all **76 test-function bodies are AST-unchanged**.
  This is actual implementation consolidation, not deletion of unique regression coverage.
- Earlier `f1f85d09`: five fixture suites consolidated (**87 lines net**) and five FoG-STAR
  committed-input readers delegated to the existing provenance utility (**27 production lines
  net**); nine parametrized contract checks added. Those changes remain, not counted as new work.
- Removed this summary's obsolete handoff that said the training pilot had not run. The active
  state/index already record its completion and recording2 metadata qualification. Research state,
  source registration and pending evidence edits are otherwise left unchanged by this pass.
- No disposable cache/build tree or safe whole-file deletion was established. No archive tree,
  new report series, experiment rerun, or raw-evidence rewrite was introduced.

## Coverage and scale

| Measure | Before latest pass | After latest pass |
|---|---:|---:|
| Regular files | 4,064 | 4,066 |
| Directories, including root | 507 | 507 |
| Logical disk size | ~3.253 GB | ~3.253 GB |
| Tracked test files | 436 | 436 |
| Mandatory guide + active state | 245 lines | 245 lines |

Counts exclude `.git`, virtual environments and symlink targets/external dataset storage. The
two extra files are shared helpers, not new tests/reports. All 589 source files, 287 scripts
(including two protected untracked files), 292 configs, 67 firmware files, seven docs, tests,
root controls, dashboard, project instruction metadata and all five raw stores were inventoried.
No byte-identical tracked whole-file pair >=128 bytes was found; this does not prove every
historical module is live. Indexed runner/config references prevent treating age as obsolescence.

- **544 index rows / 2,575 references / 2,256 unique artifacts / 3,073,916,282 unique bytes**.
  Every indexed artifact passed fresh existence, size, safe-path and streaming SHA-256 checks
  in **3.19s**: zero missing files, conflicting artifact identities, size or hash mismatches.
  Repeated references total 3,089,390,702 bytes; they are not extra physical copies to delete.
  This cleanup pass did not alter index rows, raw results, configs or frozen boundaries.
- Firmware's 67 files, all 21 hardware artifacts, licenses, third-party provenance and research
  infrastructure remain. The external native WAV/partial cache is not disposable repository output.
- **3,117 tracked test-function definitions** remain; the two untracked weekly test files are
  additional protected work. Makefile's exactly-one-suite assignment check passes in this tree.
- Three existing review categories remain in `HUMAN_REVIEW_QUEUE.csv`: four untracked weekly
  package files, 86 historical P1 support/restoration files, and historical delivery ZIP identity.
  Five precheck logs (3,828 bytes) belong to that uncertain P1 material and are not deleted merely
  for having a `.log` suffix. Six root ZIPs remain historical deliveries, not disposable caches.
- One worktree, no stash, no temporary branch to remove. `main` is a retained baseline ancestor,
  not an expendable stage branch. No history rewrite, infrastructure changes or new worktree.

## Fresh validation and limits

- Nine changed fixture suites: **92 passed**, split as26/31/21/14 in1.90/3.71/6.57/14.33s.
  Before/after fixture fingerprints match; repeated calls return independent arrays. Root also
  verified all 76 test bodies and the extracted Beijing/FlockLab fixture bodies by AST comparison.
- Provenance/hygiene: **213 passed in1.79s**; test-suite ownership and startup limits pass.
- **1,315 Python files compile without bytecode; 293 YAML and five TOML files parse**. Production
  dataset modules and scripts are included, not accidentally excluded with root raw `data/`.
- `git diff --check` passes. No new dependency, changed CLI or production behavior.
- Full raw-artifact-byte verification is not a rerun of all historical experiments/configs.
  The earlier monolithic index validator hit its25s cap and is not relabeled PASS here.
- Checks use one numerical process/thread, nice19/idleIO and25s/1GiB stages; no training, new
  preprocessing, hardware experiment, long confirmatory suite or held-out boundary opening.

## Handoff

Post-checkpoint delta rechecked after recording2 completion: all 13 changed files have current
references; no new disposable cache/build directory or safe whole-file deletion was found.
Obsolete running-job/progress duplication was removed from the existing active state; guide plus
state totals **240 lines** after the following research checkpoint. Fresh verification of **549 index rows / 2,427 unique artifacts /
3,084,132,695 bytes** passed every path, size and SHA in **4.84s**. The added evidence is research
progress, not counted as cleanup savings. Root's related checks: **359 passed, four expensive
checks deselected in12.57s**; 1,311 tracked Python files compile, 293 YAML and five TOML parse.

The native task configuration was then reduced **230 → 101 lines** by replacing eight completed
acquisition/recovery plans with nine verified source-result references. All 23 retained top-level
values were equal before refreshing the descriptive completion status; task semantics, frozen
split/labels/budgets and model recipe were not retuned. The prior config is retained at `abf8fe5e`
and its historical hash remains in the single evidence index. No raw source/report was removed.
The subsequent saved-feature fusion diagnostic adds three useful artifacts, not cleanup savings:
the index now has 550 rows / 2,430 unique artifacts. Its 5,940 CSV rows independently replay.
After compaction, **365 related checks passed in12.95s**, four expensive checks were deliberately
not run. The four newly retained rows' **55 artifacts** also pass the production validator,
including restoration of the prior configuration identity from Git after its plans were pruned.

Safe to continue the existing Goal, **not** a claim of scientific completion or closed historical
coverage gaps. Use `ACTIVE_RESEARCH_STATE.yaml` for the live next action instead of duplicating it
here. Recording2 labels have already been inspected for source qualification; do not describe
them as unopened. Goal stays ACTIVE; no replacement Goal, new governance or review ZIP.

Pre-existing research-state/TaskSpec/index/test edits and the human Makefile plus four weekly
package files are preserved. Cleanup changes remain separable from those pending work items.
