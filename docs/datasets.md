# Datasets and task protocol

## Dataset roles

The first paper should not start by collecting a new dataset. It uses existing data and a reproducible event-injection protocol.

| Dataset | Role in paper | Why |
|---|---|---|
| Intel Berkeley Lab Sensor Data | Main multi-node background | Real spatial sensor graph with temperature, humidity, light, voltage and node deployment information. |
| LWSNDR | Labelled event-detection sanity check | Real WSN event labels from temperature/humidity changes. |
| Synthetic smoke data | CI and debugging | Lets tests and scripts run without external downloads. |

## Intel Berkeley Lab Data

Expected raw format includes columns similar to:

```text
date time epoch moteid temperature humidity light voltage
```

Put raw files in:

```text
data/raw/intel_lab/
```

Then run:

```bash
python scripts/prepare_intel_lab.py --raw-dir data/raw/intel_lab --out-dir data/processed/intel_lab
```

If node coordinates are available separately, update `table_to_tensor` to fill the `positions` array. Until then, experiments can use synthetic/kNN coordinates for smoke testing.

## LWSNDR

The adapter expects a converted CSV with:

```text
time,node_id,temperature,humidity,label
```

Put it in:

```text
data/raw/lwsndr/
```

Then run:

```bash
python scripts/prepare_lwsndr.py --config configs/default.yaml
```

## Task modes

### Mode A: Masked field reconstruction

Mask nodes/channels and predict missing values. This tests information recovery.

### Mode B: Event-region detection

Inject an event on a real background or use labelled event data. Each node predicts whether it is affected.

### Mode C: Derived event localization

Use the distributed event-region belief map to compute a source estimate through weighted centroid or peak detection. This tests whether local beliefs form a useful global event map.

## Why event injection is acceptable

Event injection is not a new dataset claim. It is a reproducible protocol that provides controlled event position, radius, amplitude, SNR, and failure settings on top of real background dynamics.
