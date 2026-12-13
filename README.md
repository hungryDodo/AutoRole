# AutoRole-Tiny

AutoRole-Tiny is an implementation-oriented codebase for homogeneous nRF52840 sensor nodes that
share one local quantized model. Nodes can behave differently because they observe different
sensor values, mailbox messages, link state, and local history. All nodes use the same weights.

Current claims, negative results, work in progress and the exact next experiment live in
[ACTIVE_RESEARCH_STATE.yaml](ACTIVE_RESEARCH_STATE.yaml). ResearchOps uses that handoff and the
existing evidence/source records; see [local integration](docs/researchops.md).

## Start here

- [Research focus and closest work](docs/research_focus.md) asks when delayed, paid information changes which node should spend compute.
- [Experiment lessons](docs/failure_lessons.md) and [software fixes](docs/bug_review.md) separate measured failures from candidate explanations.
- [Host benchmarks and code inventory](docs/host_performance.md) report the measured speedups, exclusions and recovery checks.
- [AGENTS.md](AGENTS.md): the only mandatory agent startup file.
- [Architecture](docs/architecture.md): current code and deployment boundary.
- [Repository map](docs/repository_map.md): navigation across maintained code, entry points, and evidence boundaries.
- [Datasets](docs/datasets.md): source, license, and preprocessing notes.
- [Evidence](docs/evidence.md): result retention and index validation.
- [Test suites](tests/SUITES.md): unit, integration, hardware-host, and long-run layers.
- [Earlier cleanup](cleanup_review/CLEANUP_SUMMARY.md) records the previous review.
- [Active research state](ACTIVE_RESEARCH_STATE.yaml): compact current claims, evidence IDs, and next experiment.
- [Research dashboard source](dashboard/index.html): local route/evidence/planning review;
  generate the self-contained `AutoRole_research_dashboard.html` with the command below.
- [Simulator visualization roadmap](docs/simulator_visualization.md): deferred live/replay,
  three-layer topology and intervention demonstration, activated after the roadmap's task,
  timing, accounting and fresh-result criteria are satisfied.

## Repository map

```text
configs/                    reusable runtime, dataset, model, and hardware configuration
src/autorole/               data, graph, model, simulator, training, export, and host utilities
scripts/data/               dataset download, inspection, and preprocessing
scripts/experiments/        bounded gas readiness and validation tools
scripts/sim/                bounded simulator and replay CLIs
scripts/train/              reusable training CLIs
scripts/evaluate/           checkpoint and replay evaluation
scripts/export/             architecture search and int8 export
scripts/hardware/           nRF52840 build, board-farm, profiling and reports
scripts/evidence/           index validation, derived dashboard and run manifests
firmware/nrf52840/          Zephyr/C++ firmware and generated model headers
tests/                      deterministic tests, documented by layer
EXPERIMENT_INDEX.jsonl      canonical positive and negative evidence ledger
```

Run `make host-fast` for the optional compiled gas parser and fixed-weight host replay.
Run `make benchmark-host` to compare them against the original Python implementations.
Use [the historical checkout](docs/repository_map.md#historical-checkout) with `make historical`
for earlier study runners, PPO, OTA, PPK2, capacity search and other retired tools.

The reusable core is under `src/autorole/`. Follow these entry points when tracing an
experiment through its implementation and evidence:

| Responsibility | Entry points |
| --- | --- |
| Shared integer model and export | `src/autorole/models/`, `src/autorole/export/`; [integer execution contract](docs/integer_inference_contract.md) |
| Executable integer reference | `src/autorole/export/integer_reference.py`; firmware `src/int8_nn.cpp` and `include/int8_nn_contract.h` under `firmware/nrf52840/` |
| Local state, roles and message delivery | `src/autorole/sim/`, `src/autorole/graph/`; firmware `src/roles.cpp` and `src/mailbox.cpp` |
| Dataset instruments and fitting | `src/autorole/data/`, `src/autorole/train/`, `scripts/data/`; task protocols in `configs/tasks/` |
| Experimental decisions and results | `ACTIVE_RESEARCH_STATE.yaml` selects the current protocol; `EXPERIMENT_INDEX.jsonl` binds results and failures to retained artifacts |

Read the selected task configuration before running a study. A historical command
may require a specific revision and access to separately retained evidence.
Results and provenance belong in the single index; see [evidence rules](docs/evidence.md)
for lookup and validation boundaries and [test suites](tests/SUITES.md) for focused checks.

## Local research review dashboard

Generate the offline HTML from the single index and selected hash-checked result artifacts:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n19 ionice -c3 .venv/bin/python scripts/evidence/build_research_dashboard.py \
  --as-of YYYY-MM-DD
```

Open `AutoRole_research_dashboard.html` directly in a browser, or open
`dashboard/index.html` after generation. Both provide top/side navigation, route reviews,
real result charts, a searchable experiment ledger, recent papers and next experiments.
The standalone file embeds all view assets and tables; artifact links refer to this checkout.
No dataset, training or hardware run is triggered. The generated files are ignored by Git;
the dashboard is a derived view, not another experiment/source registry. To check it without
rewriting, pass `--check` with the same `--as-of` date.
Run `node scripts/evidence/check_research_dashboard.cjs` to validate every page renderer,
navigation/filter logic, chart inputs, evidence links and embedded assets.
The optional `--browser-fixture` emits `outputs/dashboard/browser-check.html`; open it
in an isolated browser to exercise the real navigation, chart, ledger, dialog and topology handlers.

## Environment and safe checks

The lockfile and `.python-version` define the host environment.

```bash
uv sync --frozen
make compile
make index
make test-unit
```

`make check` also runs the bounded integration and repository-hygiene layers. Hardware-host and
long-run suites are separate commands and are not part of startup. None of these commands grants
permission to flash a board or start a scientific run.

Useful non-mutating entry checks include:

```bash
uv run python scripts/data/download_datasets.py --dataset all --dry-run
uv run python scripts/export/search_arch.py --help
uv run python scripts/sim/run_sim.py --help
```

## Evidence storage and synchronization

Git tracks the compact index, code, configs, tests, firmware, and documentation. Raw evidence is
kept locally under ignored `artifacts/`, `outputs/`, `runs/`, `data/`, and `.researchops/` paths.
`.researchops` is a legacy local evidence store, not a plugin. Indexed raw evidence is named,
sized, and SHA-256 bound in `EXPERIMENT_INDEX.jsonl`. Unindexed historical support files awaiting
a retention decision are listed in `cleanup_review/HUMAN_REVIEW_QUEUE.csv`.

The normal metadata check works in a source-only clone:

```bash
make index
```

On an evidence-bearing workstation, verify all local bytes with:

```bash
uv run python scripts/evidence/validate_experiment_index.py \
  --require-local
```

Historical BattLeDIM/FlockLab commands and frozen configurations are found through the
[single evidence index](docs/evidence.md#finding-evidence), not a second command catalog here.
Inspect a retained runner's `--help` before use; a readiness check is not permission to open
held-out data or rerun a closed experiment. Retired runners/configurations remain in Git.

Raw evidence is not uploaded by ordinary Git synchronization. Back it up separately before
removing the ignored stores.

## Data and licenses

Public datasets stay outside Git. Local defaults use `/home/dodo/projects/datasets`; shared hosts
may use `/data/shared/datasets`. Source URLs, hashes, and license notes live in
`configs/datasets/sources.yaml` and `docs/datasets.md`. WESAD is restricted to accepted
research/non-commercial use and requires its official attribution and citation.

Coordinates or sensor channels do not imply a physical radio topology. Preserve that distinction
when using data adapters or simulator inputs.

## Firmware and hardware

The active hardware target is nRF52840 with Zephyr/C++ and hand-written int8/Q7 kernels. See
`firmware/nrf52840/README.md` for build-only instructions. Physical board access, flashing,
powering, BLE trials, and PPK2 capture always require explicit owner approval at the time of the
action.

## License

Project code is MIT unless a file states otherwise. Third-party data and tools keep their own
terms.
