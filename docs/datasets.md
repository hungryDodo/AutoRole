# Datasets and processed format

The preferred raw-data root is `/data/shared/datasets`. In the current container that path
is not mounted, so the CLIs fall back to `/home/appuser/projects/datasets` and print a
warning. Raw data must stay outside the repository. Processed/cache outputs go under
ignored paths such as `data/processed/`, `data/cache/`, and `runs/`.

Official processed artifacts use `data/processed/official/`. Disposable smoke artifacts use
`data/processed/_smoke/` and must be deleted after validation.

## Detected local layouts

### Intel Berkeley Lab Sensor Data

Detected files:

```text
intel_lab_data/data.txt
intel_lab_data/mote_locs.txt
intel_lab_data/connectivity.txt
```

`data.txt` is whitespace-delimited with:

```text
date time epoch moteid temperature humidity light voltage
```

`mote_locs.txt` provides `moteid x y`. `connectivity.txt` provides directed
`src dst success_probability`. Intel is the main dataset for masked reconstruction,
graph construction, event-on-real-background injection, derived localization, topology
ablation, and failure/communication simulation.

### LWSNDR

Detected files:

```text
LWSNDR/MultiHopLebelledReadings/*.txt
LWSNDR/SingleHopLabelledReadings/*.txt
```

The parser accepts spelling variants such as `Tepmrature` and `Temprature`. Multi-hop is
the default labelled event dataset; single-hop remains a sanity/ablation subset. Columns
are normalized to:

```text
time node_id humidity temperature label
```

Coordinates are not available, so the default graph for smoke runs is a chain over node id.

### Indoor Fire

Detected files:

```text
indoor_fire/indoor_fire_detection_multisensornodes_dataset.csv
indoor_fire/Indoor Fire Dataset with Distributed Multi-Sensor Nodes.csv
```

The loader prefers the detection CSV when present, detects numeric gas/environment channels,
uses `Sensor_ID` as node id, and derives event labels from `fire_label`, `anomaly_label`, or
`ternary_label`.

## Unified format

Preprocessing writes:

```text
data/processed/official/<dataset>/data.npz
data/processed/official/<dataset>/metadata.json
```

The in-memory representation is `SensorGraphData`:

- `x`: `[T, N, C]` float32 readings
- `mask`: `[T, N, C]`, `1` valid and `0` missing
- `timestamps`: length `T`
- `node_ids`: length `N`
- `channel_names`: length `C`
- optional `coords`: `[N, 2]`
- optional `edge_index`: `[2, E]`
- optional `edge_weight`: `[E]`
- optional `labels`, such as `event` or `event_center`
- chronological split metadata and train-only normalization stats

Missing values are represented with `mask`; node ids are preserved and mapped to contiguous
indices only inside tensors. Splits are chronological by default.

## Commands

```bash
python scripts/inspect_datasets.py --data-root /data/shared/datasets --out runs/dataset_report

python scripts/preprocess_data.py --dataset intel --data-root /data/shared/datasets \
  --config configs/datasets/intel.yaml --out data/processed/official/intel_full

python scripts/preprocess_data.py --dataset lwsndr --data-root /data/shared/datasets \
  --config configs/datasets/lwsndr.yaml --out data/processed/official/lwsndr_multihop

python scripts/preprocess_data.py --dataset indoor_fire --data-root /data/shared/datasets \
  --config configs/datasets/indoor_fire.yaml --out data/processed/official/indoor_fire_detection
```
