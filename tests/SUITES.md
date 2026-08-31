# Test suites

Formal tests are layered by what they are allowed to prove. The files remain flat so historical
imports and fixture paths do not change.

| Layer | Command | Purpose |
|---|---|---|
| Unit | `make test-unit` | Pure data structures, math, codecs, masks and deterministic helpers. |
| Integration | `make test-integration` | Shared simulator, physical world, causal episode and routed transport joins. |
| Hardware-host | `make test-hardware` | Host-side firmware/build/PPK2 contracts only; it never flashes, powers or measures a device. |
| Confirmatory | `make test-confirmatory` | Evidence-index integrity, closed-namespace and repository-hygiene checks. |

`make check` runs compile, index, unit, integration and confirmatory layers. Hardware-host tests
are explicit because their optional toolchain requirements are broader. `make test-full` is the
historical broad regression and is not a startup requirement.

Tests may not start training, scientific runners, fresh evaluation or physical hardware. A test
that needs a retained result reads it; it never regenerates it.
