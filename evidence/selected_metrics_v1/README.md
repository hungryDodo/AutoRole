# Selected retained-metrics evidence

`manifest.json` pins the minimum retained inputs used by
`scripts/recompute_selected_evidence_v1.py`. The command is read-only: it validates every listed
file by path, size, and SHA-256 before recomputing S11/S14 task metrics and selected-S43 runtime
statistics.

The listed `.researchops/` files are immutable historical evidence. They must be explicitly
included in the P0 integration snapshot even though the broader `.researchops/` tree remains
ignored. This bundle does not authorize an experiment, hardware access, a paper claim, or a
bootstrap confidence interval. The latter remains `UNKNOWN` because the retained inputs do not
specify its resampling unit, sample count, RNG seed, or quantile convention.

Run from the repository root:

```bash
.venv/bin/python scripts/recompute_selected_evidence_v1.py
```
