# Progress

## Evidence state

- The unified index contains 207 evidence rows and 606 unique artifacts, including positive and
  negative software, real-data and hardware evidence.
- The latest internal-review ZIP is retained at the repository root; a separate pre-convergence
  snapshot remains outside the repository.
- The latest six bounded shared-world routes are terminal: signed paid-H3 `0/6`, event paid-H3
  `0/6`, direct spatial sketch `0/2`, causal kernel `1/2`, periodic kernel `4/6`, and public
  A-optimal acquisition `0/6`.
- Learner, fresh evaluation, Q7 continuation, boards and PPK2 remained closed after those results.

## Cleanup progress

- Audited seven detached 2026-08-23 worktrees. Their meaningful lineage remains reachable through
  two human-authored recovery tags or has been superseded by indexed evidence; the temporary
  checkouts and duplicate support archives were removed.
- Retired the six closed post-convergence runners, their experiment-only implementation packages
  and their dedicated tests. Configs and raw results remain hash-bound in the index.
- Replaced duplicate long-form status/planning material with this compact startup set.
- Formal tests are split into unit, integration, hardware-host and confirmatory commands in
  `tests/SUITES.md` and the `Makefile`.
- Final validation: `make check` passed 123 unit, 66 integration and 28 confirmatory tests;
  `make test-hardware` passed 77 host-only tests; the broad regression passed 1,590 with 2 skips.
- Final repository size is 753 MiB, down from about 6.7 GiB. The exact deletion inventory,
  retained bulk data and bounded manual-review list are in `CLEANUP_REPORT.md`.
- Exact duplicate evidence was consolidated after the completion audit: 19 archived config copies
  now resolve to their active canonical paths, and 84 byte-identical replay copies were removed
  while their replay status and matching digest remain in the terminal evidence rows.

Final cleanup sizes and validation commands are recorded in `CLEANUP_REPORT.md`.
