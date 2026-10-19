# AutoRole-Tiny

AutoRole-Tiny is an implementation-oriented codebase for homogeneous nRF52840 sensor nodes that
share one local quantized model. Nodes can behave differently because they observe different
sensor values, mailbox messages, link state, and local history—not because they carry per-node
trainable weights.

Current claims, negative results, work in progress and the exact next experiment live in
[ACTIVE_RESEARCH_STATE.yaml](ACTIVE_RESEARCH_STATE.yaml). ResearchOps uses that handoff and the
existing evidence/source records; see [local integration](docs/researchops.md).

## Start here

- [AGENTS.md](AGENTS.md): the only mandatory agent startup file.
- [Architecture](docs/architecture.md): current code and deployment boundary.
- [Datasets](docs/datasets.md): source, license, and preprocessing notes.
- [Evidence](docs/evidence.md): result retention and index validation.
- [Test suites](tests/SUITES.md): unit, integration, hardware-host, and long-run layers.
- [Cleanup summary](cleanup_review/CLEANUP_SUMMARY.md): current review handoff.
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
scripts/sim/                bounded simulator and replay CLIs
scripts/train/              reusable training CLIs
scripts/evaluate/           checkpoint and replay evaluation
scripts/export/             architecture search and int8 export
scripts/hardware/           nRF52840 build, board-farm, PPK2, and reporting tools
scripts/evidence/           the single evidence-index validator and run-manifest helper
firmware/nrf52840/          Zephyr/C++ firmware and generated model headers
tests/                      deterministic tests, documented by layer
EXPERIMENT_INDEX.jsonl      canonical positive and negative evidence ledger
```

Historical experiment contracts, one-shot runners, progress logs, receipts, and paper scaffolding
are intentionally absent from the active tree. Git history retains them.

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
`.researchops` is a legacy local evidence store, not a plugin. Every retained raw file is named,
sized, and SHA-256 bound in `EXPERIMENT_INDEX.jsonl`.

The normal metadata check works in a source-only clone:

```bash
make index
```

On an evidence-bearing workstation, verify all local bytes with:

```bash
uv run python scripts/evidence/validate_experiment_index.py \
  --require-local
```

Examples of retained BattLeDIM non-writing readiness checks:

```bash
.venv/bin/python scripts/data/run_battledim_continuous_false_alarm_root_cause.py
.venv/bin/python scripts/data/run_battledim_persistent_selector_detector_matrix.py
.venv/bin/python scripts/data/run_battledim_multimodal_data_sufficiency.py
.venv/bin/python scripts/data/run_battledim_reporter_dropout_opportunity.py
.venv/bin/python scripts/data/run_battledim_joint_fault_signal.py
.venv/bin/python scripts/data/run_battledim_common_mode_fault.py
```

The native FlockLab packet-semantics matrix has a non-writing readiness check:

```bash
.venv/bin/python scripts/data/run_p1r_flocklab_packet_semantics.py --dry-run
```

The receiver-driven native-packet pilot is also explicit and non-writing by default:

```bash
.venv/bin/python scripts/data/run_p1r_flocklab_opportunistic.py --dry-run
```

The adaptive receiver-set work-frontier matrix is likewise non-writing by default:

```bash
.venv/bin/python scripts/data/run_p1r_flocklab_adaptive_receivers.py --dry-run
```

The final native packet burst/ACK ceiling is non-writing by default and compares all frozen
packet-timescale mechanisms in one paired matrix:

```bash
.venv/bin/python scripts/data/run_p1r_flocklab_burst_feedback.py --dry-run
```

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
