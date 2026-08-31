# AutoRole-Tiny

AutoRole-Tiny is a research system for autonomous resource differentiation and collaboration among
homogeneous nRF52840 sensor nodes. Every node runs the same local model; causal observations,
messages and recurrent state may produce different sensing, compute, sleep, radio, payload, relay
and communication-range actions.

The project is implementation-first. It contains a PyTorch simulator/training stack, real sensor
dataset adapters, integer export/runtime code, a Zephyr/C++ nRF52840 target and experimental
evidence. It is not yet a paper-ready end-to-end result; see [SPEC.md](SPEC.md) for the current
scientific boundary and [PLAN.md](PLAN.md) for the paused work state.

## Start here

- [AGENTS.md](AGENTS.md): working rules and the short mandatory startup sequence.
- [SPEC.md](SPEC.md): scope, evidence contract and current claim boundary.
- [PLAN.md](PLAN.md): current pause and cleanup handoff.
- [EXPERIMENT_INDEX.jsonl](EXPERIMENT_INDEX.jsonl): canonical positive and negative experiment
  ledger.

## Repository map

```text
configs/                 reusable data, task, model and runtime configurations
src/autorole/            simulator, data, models, training, export and host runtime
scripts/                 bounded CLIs and experiment runners
firmware/nrf52840/       Zephyr/C++ deployment target
tests/                   unit, integration, hardware-host and confirmatory suites
runs/, outputs/          ignored raw evidence referenced by the experiment index
```

## Host setup and checks

The tracked lockfile and `.python-version` define the host environment.

```bash
uv sync --frozen
make check       # compileall + compact deterministic core suite
make smoke       # core gate + bounded simulator run
make test-full   # explicit broad historical regression
```

Numerical tests use one thread by default. Firmware builds must use at most two jobs.

## Minimal simulator and training entry points

```bash
uv run python scripts/run_sim.py --config configs/default.yaml --steps 8 --monitor none
uv run python scripts/search_arch.py --config configs/default.yaml --max-trials 5
uv run python scripts/download_datasets.py --dataset all --dry-run
```

Only 3--5 deployable architecture candidates should survive search. A scientific run must add one
row to `EXPERIMENT_INDEX.jsonl` with its config, commit, seeds, command, summary, raw path and hash.

## Data

Raw public datasets stay outside Git. This workstation uses `/home/dodo/projects/datasets`; shared
hosts may use `/data/shared/datasets`. Source URLs, hashes, licenses and supported views live in
`configs/datasets/sources.yaml` and the data adapters. Never infer a physical radio topology from a
dataset that provides only sensor channels or coordinates.

Current real-data paths include OPPORTUNITY, Intel Lab, MetroPT-3, PAMAP2, WESAD, UCI Hydraulic,
DSADS and MHEALTH. Their detailed outcomes are recorded in `EXPERIMENT_INDEX.jsonl`.

## Firmware and hardware

The active hardware target is nRF52840 with Zephyr/C++ and hand-written integer kernels. Firmware
build/discovery details live in `firmware/nrf52840/README.md`.

Hardware remains downstream of an admitted software policy. Connecting boards, BLE fixtures or
PPK2 requires explicit owner approval for the physical action. Existing hardware availability is
not permission to run it.

## License

Project code is MIT unless a file says otherwise. Third-party datasets retain their own recorded
terms; WESAD is restricted to accepted research/non-commercial use with required attribution.
