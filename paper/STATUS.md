# Paper Status And Evidence Boundary

`main.tex` is a historical 2026-07 research scaffold, not the current submission manuscript. Its
conceptual architecture, task and training figures are retained to preserve design provenance, but
the repository currently has no source-data manifest or generator for any of the six PDFs. They
must not be described as reproducible publication figures until those inputs are supplied.

Three quantitative-looking placeholder PDFs (`fig_tradeoff`, `fig_roles` and `fig_hardware`) were
excluded from `main.tex` and removed during repository convergence. They remain recoverable from
Git history but are not result evidence and must not return to a submission build without a frozen
experiment contract, registered source data, a deterministic generator and an explicit claim
allowlist. The fabricated numeric baseline table was likewise removed from the TeX source.

Current scientific boundary: P1 information headroom passed, but the separately frozen P1 causal
actor gate ended `FAIL_STOP_P1_ACTOR`. Direct-BLE work is build/plumbing evidence only. There is no
current registered task-quality, direct-radio reliability, calibrated-power, or physical-deployment
result supporting the scaffold's intended system claims.
