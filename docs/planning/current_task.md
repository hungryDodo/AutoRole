# Current Task

## Focus

Official long-training and paper-result preparation for AutoRole-Tiny.

## Status

Real-dataset smoke validation is complete. The active focus is separating disposable smoke
artifacts from official long-training outputs and defining the first paper-result matrix.

## Scope

- Delete local smoke artifacts after validation.
- Reserve `data/processed/_smoke/` and `runs/_smoke/` for disposable checks.
- Reserve `data/processed/official/` and `runs/official/` for paper-eligible outputs.
- Require manifests for official long-training outputs before paper tables or figures.
- Define the first official experiment matrix for tasks, methods, seeds, sweeps, and figures.

## Result

Smoke outputs from the previous validation pass have been removed locally. Guardrails are
being added so smoke training wrappers reject official-looking output paths and mark their
manifests as `paper_eligible: false`.

## Out Of Scope For This Server Pass

- Long training execution and final paper-quality metrics.
- Real nRF52840 flashing or power measurements without hardware.
- Docker image rebuilds during in-container development; the Dockerfile is preserved for
  future rebuilds only.
- Local LaTeX compilation; paper sources are intended to be compiled in Overleaf.
