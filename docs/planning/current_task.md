# Current Task

## Focus

Real-dataset pipeline validation for AutoRole-Tiny.

## Status

Real Intel Lab, LWSNDR, and Indoor Fire dataset adapters, smoke tasks, baseline evaluation,
simulation entry points, training smoke wrappers, configs, tests, and researcher-facing docs
are implemented and validated locally.

## Scope

- Inspect actual raw dataset layouts available on the server.
- Build a unified `SensorGraphData` representation with masks, chronological splits,
  train-only normalization, sparse graph metadata, labels, and `.npz` persistence.
- Implement Intel Lab, LWSNDR, and Indoor Fire adapters plus smoke preprocessing CLIs.
- Add task metrics, event injection, derived localization, baseline smoke evaluation,
  processed-data simulation, and teacher/student/AutoRole smoke training wrappers.
- Update docs and configs so a new researcher can reproduce the smoke pipeline.

## Result

All required local acceptance commands ran successfully against the mounted server datasets.
`pytest -q` passes with 24 tests. The user-facing `--data-root /data/shared/datasets` path
is accepted, but this container currently resolves it to `/home/appuser/projects/datasets`
because `/data/shared/datasets` is absent here.

## Out Of Scope For This Server Pass

- Long training runs and final paper-quality metrics.
- Real nRF52840 flashing or power measurements without hardware.
- Docker image rebuilds during in-container development; the Dockerfile is preserved for
  future rebuilds only.
- Local LaTeX compilation; paper sources are intended to be compiled in Overleaf.
