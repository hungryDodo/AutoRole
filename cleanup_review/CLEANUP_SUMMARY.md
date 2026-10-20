# Repository cleanup checkpoint

Updated: 2026-10-19. Branch: `research/p1-data-semantics-20260901`.
Scope: owner-requested whole-project cleanup before further research. The existing Goal remains
ACTIVE; this maintenance pass does not change research state, run experiments or claim completion.
Earlier detailed cleanup checks remain in Git `b0c1501` / `38271d8` / `b1689f8`, not another report tree.

## Coverage and decisions

Re-inventoried every regular worktree file outside `.git`, including ignored evidence and the
environment, without following external Skill links. Two bounded read-only checks covered
source/test consumers and document/config/evidence retention; root verified actionable changes.
Reviewed the complete experiment index and all five evidence stores. This is structural coverage
with targeted semantic review, not a claim to have manually read every code line or raw result row.

| This pass | Actual action and boundary |
|---|---|
| MERGE / DELETE | Three further entrypoints share the existing fail-closed Git-state reader: UK-AIR event-value, UK-AIR context-transfer and indoor active-role development. UK-AIR event-value also reuses the identical exclusive JSON writer. Four copied implementations removed; entrypoints and scientific computation remain |
| Size | These three production scripts: 344 → 311 lines; 12,806 → 11,533 B. Six parametrized regression cases were added, so total repository LOC/bytes are not claimed to decrease |
| KEEP | Context-transfer and indoor JSON writers retain their different existing semantics. Hardware/training hash helpers remain: tiny savings did not justify coupling their measurement paths |
| MERGE | Refreshed this existing summary in place; no new archive, ledger or report tree |
| KEEP | All indexed positives, negatives and failed runs, unique regression tests, source/rights records, firmware and measurements |
| REVIEW | Existing three specific groups in `HUMAN_REVIEW_QUEUE.csv`; no new archive or review queue |

No whole file was deleted in this follow-up: no additional cache/build garbage or proven
disposable evidence was found. Earlier completed cleanup removed 975 files (971 UWA/cache/
extracted-pack/dashboard-QA files, then four closed ChirpBox rework files), consolidated five EPA
entrypoints (844 → 783 lines), and removed the fully merged local branch
`cleanup/repository-convergence-20260831` (recoverable tip `685678bf15570ebe2914fcfe48144e9dfba4221b`).
Its raw negative evidence remains. An old CLI or unindexed support file is not automatically waste.
Only `main` and the current research branch remain; one worktree, no stash or extra worktree.

## Inventory at this pass's start

| Metric | Count |
|---|---:|
| Regular files / directories including root, excluding `.git` | 31,703 / 2,885 |
| Logical worktree bytes, including environment | 7,977,081,098 |
| Environment files / bytes | 29,065 / 5,182,727,269 |
| Experiment records / unique artifact paths | 490 / 856 |
| Protected indexed artifact bytes | 2,617,459,907 |
| Test files / test function definitions after added checks | 431 / 2,901 |
| Guide + active-state startup lines | 258 |

The 856 indexed paths all exist and their declared sizes match. This pass did not rehash the
entire 2.62 GB evidence store or change any indexed raw result. The three largest non-environment
files are indexed indoor-training/validation results, not removable build products.

## Fresh validation

- Three newly added delegation checks failed before consolidation, then passed. Final combined
  verification: 51 related and repository/index tests passed in 1.56 s. One full-store rehash test
  was explicitly deselected. Run with `.venv/bin/python -B -m pytest -q -p no:cacheprovider` on
  `tests/test_provenance.py`, the two UK-AIR experiment tests and indoor active-role development;
  integrity tests use `-k 'not single_compact_hash_bound_ledger'`.
- Shared checks retain existing-file/dangling-symlink rejection, strict JSON, private output
  permissions, fsync-failure cleanup and fail-closed Git behavior. All three new actual-path
  checks reach only a mocked compute boundary; existing source-free dry runs remain covered.
- All 1,288 tracked Python files compile without execution/bytecode; 284 tracked YAML, two JSON
  and five TOML files parse. Every retained test belongs to exactly one suite: unit 338, integration 42,
  hardware-host 39, confirmatory 3, long-run 9. `git diff --check` passes.
- The pending continuous-control test was missing a suite assignment; added its unit mapping
  without changing that research code/test or the pre-existing weekly-package mappings. This
  pending research mapping stays uncommitted with its pending source/test, outside cleanup.
- Checks run serially, one numerical thread, nice19/idle I/O, 25 s timeouts. Memory PSI was
  zero and available RAM exceeded 10 GB. No training, native evaluation or hardware run.

## Preservation and handoff

Four pre-existing untracked weekly-package files and their two Makefile mappings remain untouched.
The 88 P1 support files have potentially unique provenance; repaired ZIP deliveries have external
archive-identity risk. All stay in place, with the existing specific review recommendations.
The pending continuous-control source/test remain untouched and separate from cleanup. The
experiment index, active state and dashboard are unchanged; no new result was generated.
No infrastructure, environment, physical artifact, remote branch or history was deleted/replaced.
The repository is a leaner continuation point, not evidence of role benefit. Further research uses
the existing Goal/state; validate pending continuous controls and source-free cost limits before
any new native run. This maintenance pass does not certify the unfinished research instrument.
