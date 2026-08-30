# AGENTS.md

This file is the minimal entry point for agents working in AutoRole.

## Mandatory startup

Read, in order:

1. `OPERATING_RULES.md`
2. `STATUS.md`
3. `NEXT.md`

Read `EXPERIMENT_INDEX.jsonl` only when selecting, reproducing or closing an experiment. Retired
planning material is recoverable from Git history and the pre-convergence snapshot; it is not
default startup material.

## Working rule

Advance the first unfinished item in `NEXT.md`. Keep changes small enough to test, preserve human
work, and record every retained experiment in the single experiment index. Do not recreate chained
approval contracts, versioned terminal registries or per-run governance layers.

Before a commit, inspect the configured Git identity. Never invent an agent/bot identity or add an
AI co-author trailer.
