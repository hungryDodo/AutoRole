# Paper Status And Evidence Boundary

`main.tex` is a historical 2026-07 research scaffold, not the current submission manuscript. Its
conceptual architecture, task and training figures are retained to preserve design provenance, but
the repository currently has no source-data manifest or generator for any of the six PDFs. They
must not be described as reproducible publication figures until those inputs are supplied.

The following quantitative-looking placeholder assets are quarantined in place and excluded from
the active `main.tex` references and `Makefile` dependency graph:

- `figures/fig_tradeoff.pdf`, SHA-256
  `e82672b092675a7bb57f88dd8a1c044720861db8acb80efee0523a59c1f895af` (mock trade-off);
- `figures/fig_roles.pdf`, SHA-256
  `84c46b0b9d4e9182d96b0d33f7ad76f2692d92a92fb5c7ef5002031426cec70d` (placeholder roles);
- `figures/fig_hardware.pdf`, SHA-256
  `4053c7ebfbfcd4c47aea7c1e5c7e0618ccc129ddbc97f3781020721ea9b15655` (placeholder hardware).

The fabricated numeric baseline table was removed from the TeX source. No file above is result
evidence, and none may be restored to a submission build without a frozen experiment contract,
registered source data, a deterministic generator, exact hashes and an explicit claim allowlist.

Current scientific boundary: P1 information headroom passed, but the separately frozen P1 causal
actor gate ended `FAIL_STOP_P1_ACTOR`. Direct-BLE work is build/plumbing evidence only. There is no
current registered task-quality, direct-radio reliability, calibrated-power, or physical-deployment
result supporting the scaffold's intended system claims.
