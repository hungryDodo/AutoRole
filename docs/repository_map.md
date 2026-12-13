# Repository map

Use [the research question](research_focus.md) for the next study, [the active state](../ACTIVE_RESEARCH_STATE.yaml) for execution boundaries and [the index](../EXPERIMENT_INDEX.jsonl) for actual results. [Failure analysis](failure_lessons.md) and [software fixes](bug_review.md) summarize what changed the architecture. [Maintenance results](host_performance.md) give the measured scope of the cleanup.

## Maintained paths

| Responsibility | Entry points | Invariant |
|---|---|---|
| Data and splits | `src/autorole/data/{registry,task_spec,types,split_audit}.py`, [registry](../configs/datasets/registry.yaml), [source register](../configs/datasets/sources.yaml) | Eleven registered adapters resolve. Two fallback entries do not imply admission. Fit transforms on training data only. |
| Preparation | `scripts/data/preprocess_data.py` for Intel, LWSNDR, UCI hydraulic, MetroPT-3 and Opportunity. `virtualize_timeseries.py` builds causal views. | Virtual views of a single source remain dependent. `fire_splits.py` also supplies the UCI hydraulic group split. |
| CASAS | `inspect_casas_source.py`, `collect_casas_clock.py`, `prepare_casas_activity.py` in `scripts/data` | Source rights, original ZIP member, recorded clock and evaluator labels have separate guards. |
| Gas | `data/gas_catalogue.py`, `gas_records.py`, `gas_selected_stream.py`, `models/gas_{training,gate,policy}.py`, `scripts/experiments/audit_gas_pilot_readiness.py` | Generated fixtures and native admissions are separate. [Transport status](gas_range_acquisition.md) governs the closed operation. |
| Shared network | `src/autorole/models/{cell,ctde}.py`, `graph/{mailbox,topology,regimes}.py` | The centralized teacher stays on the training side. |
| Causal simulator | `scripts/sim/run_{sim,parallel_env,event_network,data_replay,physical_causal_field_benchmark}.py`, `src/autorole/sim/` | Keep sensing geometry, reachability and actually consumed reports distinct. Preserve deadlines, retries and failed attempts. |
| Learning and evaluation | `scripts/train/{pretrain_multitask,reevaluate_checkpoint}.py`, `scripts/evaluate/`, `src/autorole/train/` | Split, checkpoint chain, seeds and complete state belong to the comparison. |
| Integer export | `scripts/export/`, `src/autorole/export/{integer_reference,host_replay}.py`, [contract](integer_inference_contract.md) | Python, compiled reference, wire and firmware outputs need exact agreement. |
| Firmware | `firmware/nrf52840/`, `scripts/hardware/{profile_firmware,board_farm,report_firmware}.py`, [firmware guide](../firmware/nrf52840/README.md) | Host checks grant no physical access. Historical release and energy checks remain prerequisites for claims that use them. |
| Evidence | `scripts/evidence/validate_experiment_index.py`, `build_research_dashboard.py`, `dashboard/`, [retention](evidence.md) | The dashboard is derived. A completed execution may still reject a hypothesis. |
| Tests | [Suites](../tests/SUITES.md), [Makefile](../Makefile) | Every retained test has one owner. External data, hardware and performance are separate from small synthetic checks. |

## Historical checkout

The last full tree is `a77e898db71100a4dda1b67ad98ae40de8579ea2`. It contains the earlier data-specific studies, runners and private tests for EPA, indoor, LOCATA, WEAR, WIDAR, Daphnet and other consumed routes. It also preserves the old fire and KAIST preprocessors, online virtual views, PPO and role-update training, operator sweeps, capacity search, OTA validation, PPK2 analysis and acquisition tools. These are available on demand. They are no longer importable from the main tree.

```bash
make historical
git -C build/historical-a77e898db71100a4dda1b67ad98ae40de8579ea2 status --short
git diff --name-status --diff-filter=D a77e898db71100a4dda1b67ad98ae40de8579ea2 HEAD -- src scripts tests
```

This creates a separate detached local clone, fails if the destination exists, and checks the tracked tree against the exact commit. Override `HISTORICAL_DIR` with a new path as needed. It requires Git history and does not copy ignored data, private evidence, uncommitted edits or the Python environment. Run historical checks from that directory using its locked environment or the original checkout's absolute Python path and `PYTHONPATH=src:.`. Reproducing any specific result still requires the row's own commit, frozen config, artifacts and applicable access boundary. Restoring source does not authorize acquisition, training on closed data, flashing, power operations or release.

The complete pre-cleanup architecture history can be inspected with `git show a77e898d:docs/architecture.md`. The same applies to the earlier README and suite list.
