# Repository cleanup checkpoint

2026-10-20; branch `research/p1-data-semantics-20260901`; current pass starts at `2a3925e2`.
Whole-tree structural/reference review plus targeted semantic consolidation, not a claim that
every historical line was reread or every experiment reproduced. Previous details remain in Git.

## Actual simplification in this pass

- Removed the duplicate `integer_reconstruction._topology` function and its two redundant imports.
  Reuse `reconstruction_evaluation._topology` through an already-existing dependency.
  Production file: **398 → 388 lines; 15,579 → 15,056 bytes**. No new helper layer or dependency.
- Condensed the active state's repeated historical validation prose and evidence-ID list.
  Earlier state: **189 lines / 22,215 bytes**. Current guide + state is about **220 lines**;
  the state is about **13 KB**, down roughly **40%** in bytes. Goal and resource/safety bounds remain.
  Historical facts/raws are still recoverable through the single experiment index and Git.
- Added one lightweight structural regression and one deferred Torch behavioral regression.
  No existing test, unique coverage, raw result, frozen config, metric or split was deleted.
- Retained the just-finished geometry transfer failure in the existing index, not a new report.
  Exact first range and 462,976-byte partial second range stay intact; pose CRC/geometry is unverified.
- Corrected an active-summary arithmetic typo: prior gap/reference artifacts total **2,488,889 bytes**.
  No original result or artifact identity was changed.
- Refreshed the existing derived dashboard so the newest evidence and failed transfer are visible.
  No new dashboard framework, Skill, governance file, archive or parallel ledger.

Previous checkpoint `1b06e095` removed two Intel duplicate helpers (−23 production lines /
−1,192 bytes). Those earlier changes are **not counted again** in this pass.

## Whole-tree coverage and protection

- **3,850 regular files / 497 directories including root**, approximately **3.23 GB**,
  excluding `.git`, `.venv` and symlink targets. Cleanup changes no file/directory count.
  Disk remains evidence-dominated; this is code/context reduction, not a bulk disk-space claim.
- Structural coverage: src587, scripts284, tests438, configs291, firmware67, docs7,
  outputs1675, runs118, artifacts21, data5, legacy .researchops322; root/control/dashboard included.
- **533 index records / 2,372 references / 2,053 unique artifacts / 3,048,239,697 bytes**.
  All paths and sizes checked; earlier532 rows byte-identical. Five recent artifacts freshly hashed.
  This is not a new full-store3GB hash audit. Failed, negative and superseded scientific evidence kept.
- No cache/build tree, safe unreferenced whole source/test file or disposable worktree/branch found.
  One worktree, two meaningful local branches, no stash. Old age/negative score is not a delete rule.
- Existing small `HUMAN_REVIEW_QUEUE.csv` remains authoritative for protected uncertain work:
  86 unindexed P1 support/restoration files (965,985B), historical delivery ZIP identities,
  four pre-existing weekly-package scripts/tests. No mass move to an archive.
- Pre-existing Makefile edits and those four files remain byte-identical and outside this change.
  Hardware captures, firmware, licenses, third-party provenance and ResearchOps/hooks unchanged.
- Active state and source register are current summaries. Historical raw/config contents were not edited.

## Fresh checks and limits

- **364 relevant tests passed in8.51s; four expensive replays deselected**.
  Includes topology, provenance, repository hygiene, native-clock replay and new partial-transfer guard.
- Original and canonical topology helper ASTs are identical; **11 isolated differential cases** match
  using actual NumPy/graph code: weighted edges, invalid inputs, degree refusal and config fallbacks.
  The lightweight consolidation guard rejects the original duplicate structure.
- **Torch integration could not collect** under the existing1GiB cap:
  `libtorch_cpu.so: failed to map segment from shared object`. Zero such tests ran; not reported PASS.
  No resource-cap increase. Isolated checks are not a full Torch integration substitute.
- **1,303 Python files compile without bytecode; all tracked292YAML,2JSON,5TOML parse**.
  New/recent raw SHA validation:3rows/5artifacts/4,543,552B pass, historical config accessible.
- Dashboard:533records/2053artifacts/0missing;35headline hashes and14pages/4charts/nav/filter checks pass.
  Generated HTML is a derived local view, not a live simulator or browser-visual verification.
- `git diff --check`, protected-five-file hashes, unchanged Goal and old-index-prefix checks pass.
- Single numeric thread, nice19/idleIO, <=25s/1GiB stages; no training, preprocessing,
  scientific rerun, download, hardware operation or long suite launched for this cleanup.

Maintenance complete. Goal remains ACTIVE and scientifically incomplete.
Next: resume native geometry from the missing byte frontier3197016470, not by repeating retained
bytes; geometry and a frozen native TaskSpec must precede audio/model work.
