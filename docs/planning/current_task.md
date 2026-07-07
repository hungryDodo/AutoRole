# Current Task

## Focus

Automated preliminary official-pipeline execution for AutoRole-Tiny.

## Status

Real-dataset smoke validation and artifact separation are complete. The active focus is
launching an exploratory multi-GPU pipeline from `configs/official_runs.yaml`.

## Scope

- Preprocess official datasets into `data/processed/official/`.
- Run teacher, student, and AutoRole stages from one automation script.
- Use available CUDA GPUs by scheduling independent task/method/seed jobs across devices.
- Keep the first run exploratory and `paper_eligible: false` while validating long-run behavior.
- Stop on first job error unless explicitly resumed with a continue-on-error setting.

## Result

Automation scripts are implemented and validated on a tiny `/tmp` processed dataset. The
next step is to launch the preliminary pipeline in the background and monitor logs.

## Out Of Scope For This Server Pass

- Long training execution and final paper-quality metrics.
- Real nRF52840 flashing or power measurements without hardware.
- Docker image rebuilds during in-container development; the Dockerfile is preserved for
  future rebuilds only.
- Local LaTeX compilation; paper sources are intended to be compiled in Overleaf.
