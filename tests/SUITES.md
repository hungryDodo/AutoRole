# Test suites

Tests stay in one directory to avoid import and fixture churn, but commands are layered by scope.

| Layer | Command | What it checks | Default cleanup verification |
|---|---|---|---|
| Unit | `make test-unit` | Pure math, data structures, codecs, masks, model shapes, and integer parity | Yes |
| Integration | `make test-integration` | Simulator, physical world, causal episode, replay, and routed transport joins | Bounded subset only |
| Hardware-host | `make test-hardware` | Host-side build, board inventory, firmware, OTA, and PPK2 contracts | No |
| Confirmatory | `make test-confirmatory` | Evidence-index integrity and repository hygiene | Yes |
| Long-run | `make test-long` | The broad historical regression, including training-heavy tests | No |

`make check` runs compile, metadata-index, unit, integration, and confirmatory layers. It does not
run the hardware-host or broad long-run layers.

Hardware-host tests use fixtures and subprocess construction; they do not authorize flashing,
powering, BLE activity, or measurement. Long-run and confirmatory names describe test scope, not
permission to regenerate evidence.

One-shot experiment tests were removed when their retained raw results entered the single index
and their reusable primitives were already covered by unit or integration tests.
