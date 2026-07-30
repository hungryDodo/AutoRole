# RA Integration Record — 2026-07-30

## Discovery

No local or remote ref is literally named `RA`. After `git fetch --all --prune`, the only
branches ahead of `origin/main` were:

- `origin/yuanhao-telemetry-test`: four commits ahead.
- `origin/yuanhao/large-model-power-profile`: the same four commits plus one.

Both start at `e30adac`, so the latter is the complete candidate chain. Original `main` is
recoverable from ordinary commit history. A temporary backup and integration branch were used
while classifying the work and then removed after verification; the only local branch is now
`main`. The only retained archive marker is the pre-existing `esp32-archive-20260707` tag.

## Functional Classification

| Commit | Classification | Integration decision |
| --- | --- | --- |
| `6cfe92e` initial UART boot marker | Adapt then retain | Do not cherry-pick a one-off marker; replace it with the versioned structured boot/relay protocol. |
| `363f0ff` periodic sensor telemetry | Adapt then retain | Preserve low-rate observability inside structured telemetry, including node, sequence, latent/action and task fields. |
| `58b0767` power-test rewrite of `main.cpp` | Discard/rewrite | It removes the sensor/inference/radio/scheduler threads and replaces the normal runtime with a blocking discrete-role loop. |
| `fd7bada` independent power profiler | Directly retain | Cherry-picked as `fdb3111`; it isolates profiling from the main runtime and passed 11 related tests. |
| `c426411` fixed-role low-power images | Retain with adaptation | Cherry-picked as `f30d619`; fixed-role/UART-off support passed 11 related tests. Board naming and output paths are adapted locally. |

## Verification Boundary

The two retained commits have Python/static C++ evidence. A real Zephyr build and hardware
power measurement remain separate acceptance gates; no energy claim is made from source
inspection. The normal firmware entry point remains the four-thread Zephyr runtime.

## Fresh Patch-Equivalence Audit

After `git fetch --all --prune` on 2026-07-30, GitHub still exposes exactly `main`,
`yuanhao-telemetry-test`, and `yuanhao/large-model-power-profile`. `main` and `origin/main` both
pointed to `b292a5e` before the present iteration.

`git cherry main <branch>` reports Yuanhao's two power-profile commits with `-`, meaning their
patches are already represented on `main` as `fdb3111` and `f30d619`. The three earlier commits
show `+` because they were not cherry-picked byte-for-byte:

- `6cfe92e` and `363f0ff` were superseded by the versioned `AR1 BOOT/STEP/TX/RX/MEM` telemetry.
- `58b0767` remains intentionally excluded because its blocking loop deletes the normal
  sensor/inference/radio/scheduler runtime.

This is visible locally without merging anything:

```bash
git fetch --all --prune
git log --oneline --graph --decorate --all
git cherry main origin/yuanhao-telemetry-test
git cherry main origin/yuanhao/large-model-power-profile
git show --stat fdb3111
git show --stat f30d619
```

The two remote Yuanhao branches are left untouched as reviewable source history. Deleting remote
branches changes shared GitHub state and is unnecessary for keeping the local working branch
clean.
