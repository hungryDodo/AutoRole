# Repository cleanup checkpoint

2026-10-21; branch `research/p1-data-semantics-20260901`; this pass starts at `5667952c`.
All-directory inventory, source duplicate/reference review and evidence verification, not a claim
that every historical line was reread or every research experiment was reproduced.

## Actual MERGE / DELETE

- Removed five copies of synthetic fixture implementations from the room-climate causal,
  matched-logit and event-code suites and the FoG-STAR robust-pooling and calibrated-fusion suites.
  Two shared test helpers retain the original signatures, defaults and AST-identical bodies;
  all 34 existing test functions remain. Net reduction: **87 fixture/support lines**.
- Replaced five identical FoG-STAR `_committed_bytes` implementations with thin compatibility
  wrappers around the existing provenance module. Root/head bindings, byte comparison, path
  rejection and Git exceptions are unchanged. Net reduction: **27 production lines**.
- Added nine parametrized checks in two test functions for that shared input contract. No unique
  regression test, original result or failed-run evidence was deleted.
- Replaced this stale handoff and compressed the active state's superseded transport-validation
  summaries. Historical details stay in the single index/Git, not another archive or ledger.
- No disposable cache/build tree or safe whole-file deletion was established. Five old precheck
  logs belong to the uncertain historical P1 bundle; their `.log` suffix is not deletion authority.
  Earlier UK-Kalman/topology consolidation and empty-directory removal are not counted again.

## Coverage and scale

| Measure | Before | After |
|---|---:|---:|
| Regular files | 4,040 | 4,042 |
| Directories, including root | 504 | 504 |
| Logical disk size | ~3.232 GB | ~3.232 GB |
| Test files | 437 | 437 |
| Mandatory guide + active state | 244 lines | 233 lines |

Counts exclude `.git`, virtual environments and symlink targets/external dataset storage. The
two extra files are shared helpers, not new tests/reports; implementation size fell rather than
merely moving history into an archive. Source, scripts, tests, configs, firmware, docs, root
controls, dashboard and all five raw stores were included in structural/reference checks.

- **541 index rows / 2,555 references / 2,236 unique artifacts / 3,052,965,326 bytes** retained.
  Every indexed artifact passed fresh existence, size and streaming SHA-256 checks in **1.94s**.
  Duplicate IDs/conflicting artifact identities were also checked. This pass did not alter index
  rows, raw results, configs, frozen boundaries or negative conclusions.
- Firmware's 67 files, all 21 hardware artifacts, licenses, third-party provenance and research
  infrastructure remain. The external native WAV/partial cache is not disposable repository output.
- Current test structure: unit344, integration42, hardware-host39, integrity3, long-run9;
  **3,102 test definitions**, including two added contract tests. Makefile assigns every test once.
- Three existing review categories remain in `HUMAN_REVIEW_QUEUE.csv`: four untracked weekly
  package files, 86 historical P1 support/restoration files, and historical delivery ZIP identity.
  The two other unindexed raw files are active ResearchOps behavior config/log, not scratch output.
- One worktree, no stash, no temporary branch to remove. `main` is a retained baseline ancestor,
  not an expendable stage branch. No remote mutation, history rewrite or new worktree.

## Fresh validation and limits

- Five fixture suites: **34 passed**, split as8/13/13 in9.52/11.63/21.18s. Initial combined run
  reached the25s cap after23 passes; bounded split runs completed without failures.
- Provenance/hygiene: **213 passed in1.78s**; new contract checks first failed before extraction.
  Independent static review confirmed semantic equivalence and no import cycle.
- Evidence-retention checks: **46 passed, four expensive replays deselected, in6.05s**.
- All five modified runner defaults: exit0, ready=true, scientific_run=false, writes_output=false.
- **1,311 Python files compile without bytecode; 293 YAML and five TOML files parse**.
- The monolithic `validate_experiment_index.py --require-local --expect-rows 541` invocation hit
  the25s cap and is **not recorded as PASS**. Separate full artifact-byte verification above
  completed; the bounded retention suite is not claimed to be a fresh all-history/config replay.
- Checks use one numerical process/thread, nice19/idleIO and25s/1GiB stages; no training, new
  preprocessing, hardware experiment, long confirmatory suite or held-out boundary opening.

## Handoff

Safe to continue the existing Goal after these checks, **not** a claim that the research is
scientifically complete or that every historical coverage gap is closed. Native recording1's
source/frontend qualification is now retained; the train-only signal pilot is frozen but has not
run. Recording2/3 outcomes remain unopened. Resume that exact next action, not the old failed
transfer frontier. Goal stays ACTIVE; no replacement Goal, new governance or review ZIP.

Pre-existing research-state/TaskSpec/index/test edits and the human Makefile plus four weekly
package files are preserved. Cleanup changes are separable from those pending work items.
