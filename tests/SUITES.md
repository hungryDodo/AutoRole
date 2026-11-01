# Test suites

The member-byte adapter and cost-partition tests belong to the existing gas
suite. Run their focused checks with `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python
-m pytest -q -p no:cacheprovider tests/test_gas_member_byte_adapter.py
tests/test_gas_cost_partition.py`. Full generated row/frontend/actor and retained
v5 partition checks are indexed as the member-adapter partition preflight;
generated candidate layouts do not qualify native UCI251 data.

`tests/test_gas_flat_rows.py` is the focused generated flat-row boundary suite:
it covers all-72-field/timestamp/density/baseline/ratio validation, one pending
validated boundary row, and explicit EOF fixture length/CRC/SHA identity. It
does not admit native catalogue/FIT/DEV/ZIP data or qualify source-memory/audit
costs.

`tests/test_gas_selected_stream.py` covers the generated selected-ZIP facade:
self-hashed FIT/DEVELOPMENT selection and unique original-member pre-body
guards, sealed CONF rejection, single-context lifecycle, explicit completion
versus early close, and ZIP_STORED/ZIP_DEFLATED cases. Logical exhaustion is
not EOF; this suite makes no native provenance, source-cost/peak, physical-I/O,
or scientific admission claim.

`tests/test_gas_range_protocol.py` and `tests/test_gas_range_acquisition.py`
cover the prepared segmented-transport contract with synthetic responses:
new authorization/path binding, durable one-use evidence, strict 206 strong
ETag pre-body validation, probe/contiguous range sequencing, and terminal
failure without retry or prior-partial splicing. They qualify neither a real
network operation nor ZIP/native/scientific admission, physical I/O, or
application-byte transport cost.

Validation payload, independent replay and constructor-lifetime tests are in the
same gas suite: `tests/test_gas_validation_payloads.py`,
`tests/test_gas_validation_replay.py`, and `tests/test_gas_constructor_lifetimes.py`.

The parser-work, byte-stream and joined-payload tests also belong to this suite.
They check software/evidence contracts; generated layouts do not admit native data.

Clock-domain, joined-source-binding and accepted validation-dataflow checks are
in `tests/test_gas_clock_domains.py`, `tests/test_gas_joined_source_binding.py`
and `tests/test_gas_validation_dataflow.py`. They bind unchanged typed accesses
and finite source recipes; a balanced owner ledger alone does not establish
source-complete peak coverage.

`tests/test_gas_joined_row_owners.py` checks external-row lifetime recipes;
`tests/test_gas_owner_sources.py` checks opt-in source identity, exact borrowed
decoder/packet owners, and refusal to invent identity for equal cloned values.
Source-owned report qualification also authenticates prior generated evidence
through its frozen Git index; it does not admit native data or physical memory.

The owner-source suite also rejects assigning transient identities to persistent
L1/receiver reads. Full generated qualification and coordinated tamper cases are
retained in the experiment index; earlier source protocols remain immutable.

The Makefile is the authoritative file-to-suite mapping. Every retained test belongs to exactly
one layer; `tests/test_repository_hygiene.py` checks coverage and duplicate assignments.

| Layer | Entry | Scope | Routine use |
|---|---|---|---|
| Unit | `make test-unit` | Deterministic math, adapters, causal cuts, codecs, accounting, model shapes | Prefer changed modules first |
| Integration | `make test-integration` | Simulator/transport/replay joins and optional local source checks | Relevant bounded subset |
| Hardware-host | `make test-hardware` | Host-side firmware/build/board/PPK2 interfaces | Only affected host checks; no physical authority |
| Confirmatory | `make test-confirmatory` | Repository hygiene and evidence-index integrity | These are integrity tests, not scientific confirmation |
| Long-run | `make test-long` | Explicit training and optimization regressions | Named runs when justified |

`make check` runs compile, metadata-index, unit, integration and integrity layers.
`make test-full` additionally includes hardware-host and long-run tests. Neither is a
mandatory checkpoint for a small change.

## Focused execution and discovery

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_epa_aqs_pm25_priority_access.py
rg '^def test_|^    def test_' tests/test_epa_aqs_pm25_priority_access.py
rg -n 'epa_aqs|indoor_spatial|physical' Makefile
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_wear_masked.py tests/test_wear_evaluation.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_deployment_matched_training.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_wear_joint_objective.py tests/test_wear_joint_pool.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_wear_waveform.py tests/test_wear_waveform_conv.py tests/test_wear_waveform_training.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_wear_lag.py tests/test_wear_waveform.py tests/test_wear_logical.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_wear_lag_training.py tests/test_int8_mlp.py tests/test_int8_linear.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_freiburg_forecast.py tests/test_int8_affine.py tests/test_freiburg_replay.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_freiburg_reporting.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_freiburg_context_codec.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_freiburg_paid_context.py tests/test_int8_affine.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_freiburg_task_value.py tests/test_int8_affine.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_casas_capture.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_frontend.py tests/test_int8_incremental.py tests/test_gas_archive_acquisition.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_training.py tests/test_gas_gate.py tests/test_gas_catalogue.py tests/test_gas_records.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_wire.py tests/test_gas_policy.py tests/test_gas_policy_compiled.py tests/test_gas_evaluation.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_costs.py tests/test_gas_statistics.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_frontend.py tests/test_gas_streaming.py tests/test_gas_gate.py tests/test_gas_wire.py tests/test_gas_policy.py tests/test_gas_policy_compiled.py tests/test_gas_costs.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_deployment.py tests/test_gas_wire.py tests/test_gas_policy.py tests/test_gas_policy_compiled.py tests/test_gas_costs.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_buffers.py tests/test_gas_policy.py tests/test_gas_policy_compiled.py tests/test_gas_costs.py tests/test_gas_deployment.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_incremental.py tests/test_int8_incremental.py tests/test_gas_policy.py tests/test_gas_policy_compiled.py tests/test_gas_costs.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_kernel_execution.py tests/test_gas_incremental.py tests/test_gas_policy.py tests/test_gas_policy_compiled.py tests/test_gas_prestimulus.py tests/test_gas_costs.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_kernel_payload.py tests/test_gas_kernel_execution.py tests/test_gas_incremental.py tests/test_gas_costs_v5.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_gate_execution.py tests/test_gas_wire_buffers.py tests/test_gas_gate.py tests/test_gas_wire.py tests/test_gas_policy_compiled.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_host_payloads.py tests/test_gas_costs_v5.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_caller_returns.py tests/test_gas_caller_validation.py tests/test_gas_kernel_execution.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_kernel_setup.py tests/test_gas_setup_validation.py tests/test_gas_incremental.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_raw_payloads.py tests/test_gas_raw_validation.py tests/test_gas_frontend.py tests/test_gas_streaming.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_cost_domain.py tests/test_gas_pilot_readiness.py tests/test_gas_costs_v5.py tests/test_gas_evaluation.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_initialization.py tests/test_gas_ownership_validation.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_cache_l1.py tests/test_gas_nullable_clock.py tests/test_gas_finite_payloads.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_ascii_member_parser.py tests/test_gas_ascii_member_validation.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_prestimulus.py tests/test_gas_deployment.py tests/test_gas_costs.py tests/test_gas_buffers.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gas_primitive_vector.py tests/test_gas_costs_v5.py tests/test_gas_evaluation.py tests/test_gas_policy.py
make index
make index-local
```

Source-free CLI tests must also pass after a real result exists. They check no-write/no-source
behavior without requiring evidence deletion. Optional source checks may skip absent public data;
they must not download data or open a held-out split just because a test suite runs.

`test_wear_joint_objective.py` covers the fixed four-view grouped INT8-forward
losses: manual CE formulas, equivalence of the independent loss to the existing
per-view implementation, identical-view objective/gradient twins, all-parameter
frozen-surrogate finite differences, and invalid input rejection.
`test_wear_joint_pool.py` covers INT64 score pooling and first-tie behavior,
valid-entry bias multiplicity for compiled hidden pooling, reset-safe causal
age cases, canonical score/hidden packets, and a small analytic C/Python
differential fixture. These are implementation checks, not evidence that joint
training or pooling improves a native task, or that logical costs are physical
measurements.
The independent `wear_joint_reference.py`, `wear_joint_metric_reference.py`,
and `wear_joint_effect_reference.py` audit scripts have no standalone test
module in this inventory; their frozen-run outputs need separate replay review.

## Scientific boundaries

Tests establish the behavior they exercise, not experimental efficacy. Passing accounting tests
does not demonstrate physical radio, measured latency/energy, deployment, shared-model learning
or causal necessity of a persistent role.

Task-specific splits, seeds, masks, information timing and preserved failure boundaries live in
their configs, test modules and indexed raw evidence. Search those files for the current task.
Historical per-experiment prose formerly appended here remains in Git history; this document
does not duplicate the experiment ledger.

Core unit tests usually take seconds; the whole growing suite can take substantially longer.
The gas primitive checks use generated rational/C fixtures, dense integer model references,
fake archive streams and a loopback redirect server. They never contact UCI, clean caches,
download the real archive or open reserved member bodies; they do not qualify a native model.
Source integration depends on local data; hardware-host depends on the toolchain; long-run tests
may need accelerators. Inspect the selected test/config and use observed elapsed time when
planning a run, rather than assuming a fixed duration from this document.
