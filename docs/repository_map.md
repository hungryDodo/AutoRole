# Repository map

This is a navigation guide, not an experiment catalog. Start with the selected
task configuration and the active-state pointer; a retained runner or module is
not evidence that its route is active or authorized.

## Orientation

| Need | Start here |
| --- | --- |
| Current question, boundaries, and next action | `ACTIVE_RESEARCH_STATE.yaml` (top-level active section) |
| Mandatory working rules | `AGENTS.md` |
| Evidence/result lookup | `EXPERIMENT_INDEX.jsonl`, then `docs/evidence.md` |
| Data source and rights boundary | `configs/datasets/sources.yaml`, `docs/datasets.md` |
| Task-specific frozen contract | `configs/tasks/` |
| Test layer and focused commands | `tests/SUITES.md`; `Makefile` is authoritative mapping |
| Architecture and physical/information-flow limits | `docs/architecture.md` |

The active state selects the current bounded task. Retained data, outputs, and
scripts remain subject to their individual source and evaluation boundaries.

## Maintained implementation

`src/autorole/` is the reusable Python implementation. Its main neighborhoods
are deliberately organized by responsibility rather than one universal runner.

| Area | Contents and usual entry point |
| --- | --- |
| `data/` | Dataset-specific readers, causal feature builders, packet/context mechanics, and source-bound preparation. Pair with a task config before opening data. |
| `models/` | Small model definitions, integer reference kernels, model-specific training math, and host C references. `int8_*` modules define common integer behavior. |
| `train/` | Checkpointing, replay, resource/cost accounting, policy/training utilities, and route-specific instruments. |
| `export/` | Graph construction, calibration, int8 export, and integer-reference validation. |
| `sim/`, `graph/`, `tasks/` | Causal simulators, mailbox/transport state, and reusable task environments. Simulator topology is not physical-radio evidence by itself. |
| `hardware/` | Host-side capacity, firmware, PPK2, relay, profiling, and release helpers. These do not authorize physical operations. |
| `baselines/`, `experiment/`, `utils/` | Shared baseline methods, manifests, configuration/provenance, deterministic seeds, and quantization utilities. |

`firmware/nrf52840/` is the Zephyr/C++ target: `src/` contains runtime,
mailbox, role, transport, sensor, and int8 code; `include/` carries interfaces;
`generated/` is generated model material; subdirectories such as
`runtime_profile/`, `dense_profile/`, and `power_profile/` are build variants.
Use its README for build-only guidance. Flashing, BLE, power, and PPK2 actions
need a separate approved hardware envelope.

`dashboard/` is a local, derived evidence-review UI. It is generated/checked by
the evidence scripts; it is not an independent source of experimental truth.

## Script entry points

Scripts are thin task or operational entry points around the modules above.
Inspect `--help`, the selected config, and source boundary before invoking one.

| Directory | Purpose |
| --- | --- |
| `scripts/data/` | Source admission, preprocessing, task-specific fitting, audits, replays, and verification. |
| `scripts/train/` | Reusable training, checkpoint, and replay command-line workflows. |
| `scripts/evaluate/` | Evaluation and cross-domain/route reports where retained. |
| `scripts/export/` | Export, calibration, architecture search, and deployment profiling. |
| `scripts/sim/` | Bounded simulator and replay CLIs. |
| `scripts/hardware/` | Build/profile/report tooling; some commands may be hardware-affecting and require explicit authority. |
| `scripts/evidence/` | Index validation, packaging, dashboard generation, and retention checks. |
| `scripts/experiments/` | Small independent references and frozen-task helpers; they are not a general experiment launcher. |

The ordinary developer entry points are `make compile`, `make index`, and the
test-layer targets in `Makefile`. They are not a blanket permission to run
training, source downloads, hardware, or a frozen scientific protocol.

## Configuration, tests, and local tooling

- `configs/default.yaml` and sibling top-level configs hold reusable defaults;
  `configs/tasks/` holds frozen task contracts; `configs/datasets/sources.yaml`
  is the source register.
- `tests/` is the regression suite. Use `tests/SUITES.md` to select the smallest
  relevant command; `test_repository_hygiene.py` enforces suite inventory.
- `.codex/config.toml` and `.codex/agents/*.toml` configure local agent roles.
  They do not supersede `AGENTS.md` or current scoped authorization.
- `pyproject.toml`, `uv.lock`, and `.python-version` define the host Python
  environment; `Dockerfile` and `docker-compose.example.yml` are optional host
  setup aids.

## Evidence, generated material, and historical routes

`EXPERIMENT_INDEX.jsonl` is the only evidence index. `outputs/`, `artifacts/`,
`runs/`, `data/`, and `.researchops/` are local/generated evidence stores; do
not bulk-read them for orientation. Resolve an indexed record or task binding
first. `cleanup_review/` contains human-review and cleanup handoff material.

Generated build products, model headers, checkpoints, raw data, and evidence
payloads are not maintained source modules. `firmware/nrf52840/generated/` is
generated firmware input and should be regenerated only through its owning
workflow.

Closed, negative, and retired routes remain discoverable through Git history,
the evidence index, and retained configs/runners. They are historical evidence,
not instructions or candidates for automatic reruns. The architecture document
explains their technical boundaries; the active state selects what is current.
