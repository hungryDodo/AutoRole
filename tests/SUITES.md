# Validation suites

The [Makefile](../Makefile) assigns each retained test file exactly once. Use the frozen
environment from `uv sync --frozen`. Run individual checks with `PYTHONPATH=src:. .venv/bin/python -m pytest -q PATH`.
The snapshot-specific test list and its original code are available through [the historical checkout](../docs/repository_map.md#historical-checkout).
One repository hygiene check verifies the local [ResearchOps skill links](../docs/researchops.md).
They are installation state and absent in a plain source archive. The numerical code and
source-only index check have no dependency on those links.

| Target | Coverage and prerequisites |
|---|---|
| `make test-unit` | Shared data, fixed-point models, gas, evidence utilities and deterministic unit checks. Some optional retained evidence is inspected when present. |
| `make test-integration` | Simulator, replay, CLI and adapter integration. Intel, LWSNDR and P1 local-source tests use real files when present. Run those only within the source boundary. |
| `make test-hardware` | Host-only C++ compilation, firmware contracts, inventory and synthetic traces. No physical device operation. |
| `make test-confirmatory` | Repository and retained evidence integrity. Requires local evidence for full hash checks. This does not run scientific confirmation. |
| `make test-long` | Synthetic training, staged checkpoints, continuous roles, Q7 and reconstruction. No provider operation is required. |
| `make test`, `make test-full` | Unit and integration, or all five suites respectively. These inherit the prerequisites above. |
| `make index`, `make index-local` | Validate the ledger and any local bytes, or require every artifact. A source-only checkout supports the former. |

## Focused offline checks

```bash
make host-fast
PYTHONPATH=src:. .venv/bin/python -m pytest -q \
  tests/test_host_replay.py tests/test_trajectory_replay_cpp.py \
  tests/test_gas_records.py tests/test_gas_gate.py tests/test_sensorscope_metadata.py \
  tests/test_casas_source_metadata.py tests/test_casas_clock.py tests/test_p1_semantic_contracts.py
```

`make benchmark-host` runs the [separate performance comparison](../docs/host_performance.md).
These timings are excluded from ordinary regression assertions.

## Gas evidence boundaries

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
through its frozen Git index. It does not admit native data or physical memory.

See the [architecture guide](../docs/architecture.md) for the accounting domains and witness lifetimes.
