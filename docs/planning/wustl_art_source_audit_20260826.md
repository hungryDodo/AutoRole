# WUSTL ART Source Admission Audit — 2026-08-26

## Question

Can the Washington University ART experimental release provide a new, source-native AutoRole
task in which constrained sensor nodes choose an action before a real communication outcome?

This was a read-only source audit.  It created no experiment namespace, trained no model and used
no local hardware.  Four small public CSV archives were streamed to a temporary directory for
schema inspection and then removed.

## Primary-source facts

The project page says each normal row is one **successful** packet transmission with fields
`round, source, destination, sequence, RSSI, LQI`; a separate table maps rounds to wall-clock
timestamps.  The high-contention evaluation publishes whole-run outputs for no topology control,
ART, ART without gradient optimization and PCBL.

The associated SenSys 2008 paper is already direct prior art for this mechanism.  ART changes
per-link transmit power from online acknowledgement history, adds 12 bytes of RAM per neighbour
and about 1.5 KiB of ROM, and was evaluated on a 28-node indoor testbed.  The paper reports energy
savings without degrading link quality and gains under heavy contention.

## Bounded file audit

| Public archive | Bytes | SHA-256 | ZIP members |
| --- | ---: | --- | ---: |
| `High-contention-notopology.csv.zip` | 1,187,349 | `51a2a41baebb034f1a5f3ad6318636a2775d8c0a793b7bb15d37dcc8216d43a0` | 2 |
| `High-contention-art.csv.zip` | 1,585,323 | `787506a926dbb0250b3715e59fcbeff1e684adcbd6d713ec3e8d1dd1262d3cf3` | 4 |
| `High-contention-art-nogradient.csv.zip` | 1,252,976 | `ddd8879aacf100f007614ea28102c3b49906a3ddb067b963d3141c7e3d7db70a` | 2 |
| `High-contention-pcbl.csv.zip` | 248,915 | `09d80b09c24bca847eb45b54c60c6d2f7570d009d2c97602bf50d5d8aa28ccca` | 2 |

The ART ZIP unexpectedly also contains the two no-gradient members.  This is a packaging detail,
not evidence that the two policies share action-time states.  The files have no header, and their
six-column rows match the project-page schema.

## Admission failures

1. **The node action is absent.**  The release does not record the transmit-power command or the
   controller state that selected it.  A protocol label for the entire archive is not a per-state
   action field.
2. **Failures and work are censored.**  Only successful transmissions appear.  Failed attempts,
   ACK outcomes, retries, listening time, controller compute and energy cannot be reconstructed
   without importing assumptions from the paper or a simulator.
3. **The alternatives are separate protocol runs.**  No-topology, ART and PCBL were executed at
   different times.  Their rows are not randomized or exact-replay counterfactuals for the same
   environment and queue state.
4. **There is no native downstream sensing task.**  The release evaluates link/topology control;
   it does not join communication choices to an action-independent application truth.
5. **Source binding is incomplete.**  The download page states no dataset license or reuse terms.
   The current server certificate also fails normal TLS verification, so the inspected bytes
   cannot be treated as a cryptographically authenticated immutable release.
6. **The mechanism is established prior art.**  Reimplementing ACK-driven transmit-power control
   would reproduce ART/P-TPC rather than create a distinct AutoRole role-differentiation claim.

## Decision

`NO_WUSTL_ART_NATIVE_CAUSAL_ACTION_TASK`

Retain the paper and page as mandatory topology/power-control prior art and as a schema example for
real successful-packet traces.  Do not retain the downloaded archives, construct missing failures,
fit an AutoRole selector, create a scientific namespace, or start Q7/radio/hardware work from this
source.  Re-entry would require an independently licensed release that logs the actual per-node
action, action-time state or propensity, all attempts and work, and an action-independent task
consequence.

## Primary records

- Experimental-data page: https://wsn.cse.wustl.edu/index.php?title=ART_Experimental_Data
- Paper: https://www.cse.wustl.edu/~lu/papers/sensys08.pdf
- DOI: https://doi.org/10.1145/1460412.1460419
