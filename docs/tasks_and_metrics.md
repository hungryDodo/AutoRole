# Tasks, metrics, and baselines

## Tasks

- `masked_field_reconstruction`: randomly hide valid node/channel readings and predict the
  original values. Metrics: MAE, RMSE, per-channel MAE, missing-mask-only MAE.
- `event_on_real_background`: inject a synthetic spatial event into Intel background fields
  using node coordinates. Metrics: accuracy, precision, recall, F1, AUROC when available,
  IoU, and weighted-centroid localization RMSE.
- `labelled_event_detection`: use LWSNDR labels for node/time event classification. Metrics:
  accuracy, precision, recall, F1, AUROC when available, and IoU.
- `external_event_validation`: use Indoor Fire labels as an optional external validation
  dataset. It must not block Intel/LWSNDR if schema changes.
- `derived_event_localization`: convert node event beliefs into a source estimate with a
  weighted centroid over known coordinates.

## Resource metrics

Smoke scripts report task metrics first and write `paper_eligible: false` manifests. Full
experiments should additionally record:

- communication rounds `K`
- bytes per node per step
- tx/rx counts
- awake ratio and role distribution
- estimated energy per decision

## Baselines

Implemented baseline entry points:

- `local_only`
- `temporal_only`
- `graph_interpolation`
- `gossip_consensus`
- `centralized_oracle` placeholder upper-bound record
- `fixed_duty_cycle`
- `random_roles`
- `autorole_no_roles`

They currently provide the comparison harness and must be expanded/calibrated before final
paper tables. Only runs under `runs/official/` with a paper-eligible manifest can be used in
statistics.
