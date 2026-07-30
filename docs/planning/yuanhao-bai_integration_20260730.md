# @yuanhao-bai Integration Record — 2026-07-30

## Discovery

@yuanhao-bai's work was present in these two branches after `git fetch --all --prune`:

- `origin/yuanhao-telemetry-test`: four commits ahead.
- `origin/yuanhao/large-model-power-profile`: the same four commits plus one.

Both start at `e30adac`, so the latter is the complete candidate chain. A temporary safety branch
was used during the first classification and removed afterward; the only local branch is `main`.
The pre-existing `esp32-archive-20260707` tag remains the deliberate obsolete-platform archive;
it is not an active branch or part of the current integration surface.

## Functional Classification

| Commit | Classification | Integration decision |
| --- | --- | --- |
| `6cfe92e` initial UART boot marker | Adapt then retain | Do not cherry-pick a one-off marker; replace it with the versioned structured boot/relay protocol. |
| `363f0ff` periodic sensor telemetry | Adapt then retain | Preserve low-rate observability inside structured telemetry, including node, sequence, latent/action and task fields. |
| `58b0767` power-test rewrite of `main.cpp` | Discard/rewrite | It removes the sensor/inference/radio/scheduler threads and replaces the normal runtime with a blocking discrete-role loop. |
| `fd7bada` independent power profiler | Directly retain | Integrated on `main`; it isolates profiling from the main runtime and passed 11 related tests. |
| `c426411` fixed-role low-power images | Retain with adaptation | Integrated on `main`; fixed-role/UART-off support passed 11 related tests. Board naming and output paths are adapted locally. |

## Verification Boundary

The two retained commits have Python/static C++ evidence and fresh Zephyr 3.7 builds. The normal
firmware entry point remains the four-thread Zephyr runtime. Real fixed-role execution and power
instrument measurements remain separate acceptance gates; no energy claim is made from source or
build inspection.

The post-merge quality audit passed 20 targeted tests covering the power application, normal
firmware structure, board tooling, and integer golden contract. Fresh nRF52840 builds measured:

| image | Flash | static SRAM | exported parameter bytes |
| --- | ---: | ---: | ---: |
| normal four-thread AR1 runtime | 31,528 B | 13,200 B | 3,831 B |
| cycling power profiler with UART markers | 23,272 B | 7,552 B | 3,831 B |
| fixed sleep, UART/console disabled | 11,642 B | 7,360 B | 0 B after dead-code elimination |
| fixed sentinel/scout | 17,886 B | 7,488 B | 3,831 B |
| fixed relay | 18,062 B | 7,488 B | 3,831 B |
| fixed reporter | 17,934 B | 7,488 B | 3,831 B |

The zero parameter count in the fixed-sleep ELF is intentional: that image never invokes the
model, so the linker removes its unused weights. The four active fixed-role images retain all
3,831 parameter bytes. Their merged Kconfig files were also checked to leave serial and printk
disabled.

## Patch-Equivalence And Convergence Audit

Before convergence, GitHub exposed `main`, `yuanhao-telemetry-test`, and
`yuanhao/large-model-power-profile`.

The pre-convergence `git cherry main <branch>` audit reported @yuanhao-bai's two power-profile commits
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
original @yuanhao-bai commits in main ancestry while the classified implementations above remain the
active files. Both source branch tips were verified with `git merge-base --is-ancestor` before
the remote branches were deleted. GitHub therefore converges to a single active `main` branch.

## Attribution Repair

The repository-local Git identity had incorrectly been set to
`AutoRole Codex <autorole-codex@local>`. The active nRF52840 mainline, including 14 earlier
`AutoRole Handoff` commits exposed by the final blame audit, was rewritten using verified human
identities:

- AutoRole iteration commits: `hungryDodo <gr_yao@126.com>` as author and committer.
- @yuanhao-bai commits retain their original Git author identity; hungryDodo is committer for the
  integration copies.

No source-tree change resulted from the attribution rewrite. Verified recovery bundles were
created outside the repository before each operation. Older pre-nRF52840 ancestry contains other
service identities whose human provenance is not known; those were not reassigned speculatively,
and the full current-tree blame confirms that none owns an active line.

## Contributor Link

The verified GitHub login is @yuanhao-bai. Contributor prose and commit/merge messages use that
exact mention so GitHub can link to the account. Git author metadata remains unchanged because it
is the source of commit ownership; the clickable mention supplements rather than replaces it.
