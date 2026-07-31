# Datasets and processed format

Raw data stays outside the repository. A shared machine may use `/data/shared/datasets`; this
workstation currently uses `/home/dodo/projects/datasets` because `/data` is root-owned. Set
`AUTOROLE_DATA_ROOT` to override both. Public sources are pinned in
`configs/datasets/sources.yaml` and downloaded idempotently with hashes and provenance:

```bash
uv run python scripts/download_datasets.py --dataset all --dry-run
uv run python scripts/download_datasets.py --dataset intel lwsndr
uv run python scripts/download_datasets.py --dataset intel lwsndr --verify-only
```

Intel and LWSNDR are automatic. EN54 Indoor Fire and Industrial Hall currently require one manual
Mendeley `Download All`; the command prints their exact page and destination instead of pretending
an anonymous API request succeeded. Processed/cache outputs go under ignored paths such as
`data/processed/`, `data/cache/`, and `runs/`.

Official processed artifacts use `data/processed/official/`. Disposable smoke artifacts use
`data/processed/_smoke/` and must be deleted after validation.

## Current source roles

### Intel Berkeley Lab Sensor Data

Downloaded and hash-verified files:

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

The readings contain seven mote IDs absent from the official 54-node coordinate table, including
three large corrupt-looking IDs. Spatial loading now drops those rows and records the IDs/count;
it never invents replacement coordinates. The measured connectivity file is an all-period average,
not a packet trace.

### LWSNDR

Downloaded and hash-verified files:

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

Coordinates are not available. `coords` therefore remains `None`; the optional chain is explicitly
labelled `synthetic_node_id_chain`, not physical provenance. Use single-hop/multi-hop transfer as a
small labelled steam-event sanity rather than a primary spatial claim.

### Indoor Fire

Manual destination after downloading EN54 v2 from its Mendeley source page:

```text
indoor_fire/indoor_fire_detection_multisensornodes_dataset.csv
indoor_fire/Indoor Fire Dataset with Distributed Multi-Sensor Nodes.csv
```

The loader prefers the detection CSV, uses `Sensor_ID`, and accepts only an explicit EN54 sensor
channel allowlist. Identifiers such as numeric `experiment_number` and every label are excluded.
Fire labels distinguish fire from background/nuisance. Splits are made over contiguous complete
experiment/background groups, with zero group overlap, and normalization is fit only on train.
The CSV does not encode trustworthy node geometry, so coordinates and graph remain absent until a
versioned official layout is registered. Until then, Indoor Fire is a non-spatial detection sanity,
not localization or propagation evidence.

### Industrial Hall external validation

The Industrial Hall Early Fire and Nuisance dataset is reserved for zero-shot/domain-shift
evaluation and is not part of first-round training. Download it once from the Mendeley page printed
by the dry-run command, then extract it under:

```text
/home/dodo/projects/datasets/indoor_fire_industrial/
```

Do not merge its runs into the EN54 training split. A dedicated schema/provenance adapter is still
required before this source can produce an official metric.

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
