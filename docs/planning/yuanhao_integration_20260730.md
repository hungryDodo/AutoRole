# Yuanhao Integration Record — 2026-07-30

## Discovery

Yuanhao's work was present in these two branches after `git fetch --all --prune`:

- `origin/yuanhao-telemetry-test`: four commits ahead.
- `origin/yuanhao/large-model-power-profile`: the same four commits plus one.

Both start at `e30adac`, so the latter is the complete candidate chain. A temporary safety branch
was used during the first classification and removed afterward; the only local branch is `main`.
The pre-existing `esp32-archive-20260707` tag remains the obsolete-platform archive.

## Functional Classification

| Commit | Classification | Integration decision |
| --- | --- | --- |
| `6cfe92e` initial UART boot marker | Adapt then retain | Do not cherry-pick a one-off marker; replace it with the versioned structured boot/relay protocol. |
| `363f0ff` periodic sensor telemetry | Adapt then retain | Preserve low-rate observability inside structured telemetry, including node, sequence, latent/action and task fields. |
| `58b0767` power-test rewrite of `main.cpp` | Discard/rewrite | It removes the sensor/inference/radio/scheduler threads and replaces the normal runtime with a blocking discrete-role loop. |
| `fd7bada` independent power profiler | Directly retain | Integrated on `main`; it isolates profiling from the main runtime and passed 11 related tests. |
| `c426411` fixed-role low-power images | Retain with adaptation | Integrated on `main`; fixed-role/UART-off support passed 11 related tests. Board naming and output paths are adapted locally. |

## Verification Boundary

The two retained commits have Python/static C++ evidence. A real Zephyr build and hardware
power measurement remain separate acceptance gates; no energy claim is made from source
inspection. The normal firmware entry point remains the four-thread Zephyr runtime.

## Patch-Equivalence And Convergence Audit

Before convergence, GitHub exposed `main`, `yuanhao-telemetry-test`, and
`yuanhao/large-model-power-profile`.

The pre-convergence `git cherry main <branch>` audit reported Yuanhao's two power-profile commits
with `-`, meaning their patches were already represented on `main`. The three earlier commits
showed `+` because they were not cherry-picked byte-for-byte:

- `6cfe92e` and `363f0ff` were superseded by the versioned `AR1 BOOT/STEP/TX/RX/MEM` telemetry.
- `58b0767` remains intentionally excluded because its blocking loop deletes the normal
  sensor/inference/radio/scheduler runtime.

Patch equivalence was inspected with:

```bash
git fetch --all --prune
git log --oneline --graph --decorate --all
git cherry main origin/yuanhao-telemetry-test
git cherry main origin/yuanhao/large-model-power-profile
git show --stat fd7bada
git show --stat c426411
```

The complete `yuanhao/large-model-power-profile` ancestry, which contains the telemetry branch,
is now merged into `main` with the current validated main tree retained. This records all five
original Yuanhao commits in main ancestry while the classified implementations above remain the
active files. Both source branch tips were verified with `git merge-base --is-ancestor` before
the remote branches were deleted. GitHub therefore converges to a single active `main` branch.

## Attribution Repair

The repository-local Git identity had incorrectly been set to
`AutoRole Codex <autorole-codex@local>`. The active nRF52840 mainline, including 14 earlier
`AutoRole Handoff` commits exposed by the final blame audit, was rewritten using verified human
identities:

- AutoRole iteration commits: `hungryDodo <gr_yao@126.com>` as author and committer.
- Yuanhao commits: `Yuanhao Bai <408532538@qq.com>` remains author; hungryDodo is committer for
  the integration copies.

No source-tree change resulted from the attribution rewrite. Verified recovery bundles were
created outside the repository before each operation. Older pre-nRF52840 ancestry contains other
service identities whose human provenance is not known; those were not reassigned speculatively,
and the full current-tree blame confirms that none owns an active line.
