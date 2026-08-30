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

The OPPORTUNITY route uses the five upper-body IMUs (`BACK`, `RUA`, `RLA`, `LUA`, `LLA`) as five
native physical-location nodes. The official archive is UCI dataset 226 (CC BY 4.0, DOI
`10.24432/C5M027`). Axis, modality, shoe, object, ambient, UWB and annotation fields are not nodes.
The adapter reads the 24 subject/run files directly from the hash-bound archive, keeps raw missing
masks, and freezes S1/S2 train, S3 validation and S4 test without crossing run boundaries:

```bash
uv run python scripts/download_datasets.py --dataset opportunity \
  --root /home/dodo/projects/datasets
uv run python scripts/preprocess_data.py --dataset opportunity \
  --data-root /home/dodo/projects/datasets \
  --config configs/datasets/opportunity.yaml \
  --out data/processed/official/opportunity_upper_body_imu
```

This establishes data provenance only. Body locations do not define a measured radio topology, and
the validation-target information gate must pass before a local selector, CTDE, QAT or firmware run.

Intel, LWSNDR, UCI Hydraulic, UCI MetroPT-3, EN54 Indoor Fire, Industrial Hall, and the KAIST
vibration archive are automatic and hash-pinned. The Mendeley datasets use the publisher's public
file endpoint; their recursive loaders retain the nested publisher filenames. Processed and run
outputs remain ignored under `data/processed/`, `data/cache/`, and `runs/`.

Official processed artifacts use `data/processed/official/`. Disposable smoke artifacts use
`data/processed/_smoke/` and must be deleted after validation.

## Current source roles

### UCI MHEALTH

UCI dataset [`319`](https://archive.ics.uci.edu/dataset/319/mhealth+dataset), DOI
`10.24432/C5TW22`, is licensed CC BY 4.0 and contains 50 Hz recordings from native chest,
left-ankle and right-lower-arm devices for ten subjects and twelve activities. The source-bound
AutoRole view uses only the three accelerometer axes common to all devices; ECG and the
ankle/arm-only gyroscope and magnetometer channels are excluded from the shared-node input.

```bash
.venv/bin/python scripts/download_datasets.py --dataset mhealth
.venv/bin/python scripts/download_datasets.py --dataset mhealth --verify-only
.venv/bin/python scripts/probe_mhealth_train_subset.py --dry-run
```

The compute/payload diagnostics opened only subjects 1--6. Activity-zero intervals and label
changes are reset boundaries, and their 64-sample windows never cross them. A later, independently
frozen representation-transfer contract opened subjects 7--10 once, only after three complete
training reproductions matched; those subjects are now consumed and must not be reused for tuning
or another held evaluation. The source has no measured radio topology or energy ledger, so it
supports post-window compute, representation and classification diagnostics, not network, relay or
physical-energy claims.

### UCI Daily and Sports Activities

UCI dataset [`256`](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities), DOI
`10.24432/C5C59F`, is licensed CC BY 4.0.  It records 19 activities from eight subjects with five
synchronized, identical Xsens MTx units on the torso, both arms and both legs.  Every unit provides
the same accelerometer, gyroscope and magnetometer axes at 25 Hz; each subject/activity has 60
independent five-second segments of 125 samples.

```bash
.venv/bin/python scripts/download_datasets.py --dataset dsads
.venv/bin/python scripts/download_datasets.py --dataset dsads --verify-only
.venv/bin/python scripts/probe_dsads_adapter.py --dry-run
```

The official archive is pinned at 170,800,010 bytes with SHA-256
`f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e`.  A source-admission CRC
check decompressed all members, so subjects 6--8 are not byte-unopened; their values have not been
decoded or scored by the AutoRole adapter.  The first view opens only subjects 1--5 and preserves
each 125-step recording as an independent reset group.  This source is being prepared as a
prospective representation/negative-transfer target, not as another same-window reporter-selection
experiment.  It has no measured peer-radio topology, packet ledger or energy trace.

### UCI Daphnet Freezing of Gait

UCI dataset [`245`](https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait),
DOI `10.24432/C56K78`, is licensed CC BY 4.0. It contains three synchronized 64 Hz
accelerometers at the ankle, thigh and trunk/hip of ten people with Parkinson's disease.
The official annotations distinguish experiment-external samples, normal experiment activity
and freezing-of-gait events. The archive contains 17 recording files, 1,917,887 samples and
237 annotated freeze onsets.

```bash
.venv/bin/python scripts/download_datasets.py --dataset daphnet_fog
.venv/bin/python scripts/download_datasets.py --dataset daphnet_fog --verify-only
.venv/bin/python scripts/probe_daphnet_train_subset.py --dry-run
```

The first model/readiness view opens only subjects 1--6. These six subjects contain 734,422
in-experiment samples across 22 uninterrupted experiment segments and 172 freeze onsets; subject
4 is an important no-freeze negative. During source admission, a one-time archive audit decoded
the per-subject label/event counts for all ten subjects. Subjects 7--10 are therefore reserved from
model selection but cannot be called globally blind or fresh. The three body sites are native
sensing locations but do not define a measured radio topology, so the source can test causal
sensing/compute/reporting hypotheses only with explicitly modeled communication and work.

### Freiburg Street-Level Weather Station Network

The University of Freiburg/Urbisphere source is pinned from Zenodo records
[`12732565`](https://zenodo.org/records/12732565) and
[`12732552`](https://zenodo.org/records/12732552), licensed CC BY 4.0. It contains 41 native
street-level stations with hourly air temperature and relative humidity from September 2022 through
August 2023; the metadata table describes 42 stations because `FRTECH` is absent from the L2 data.
Coordinates, LCZ and installation metadata describe sensing sites, not a peer-radio topology.

The publisher data header has four quoted cells while each data row has five columns; the adapter
locks this exact source defect rather than using a permissive DictReader. It also excludes seven
temperature-only hours beyond the common interval. Most importantly, `data_type=imputed` values are
never exposed as measurements or truth: they become `NaN` plus `mask=false`.

```bash
.venv/bin/python scripts/download_datasets.py --dataset freiburg_weather
.venv/bin/python scripts/download_datasets.py --dataset freiburg_weather --verify-only
.venv/bin/python scripts/probe_freiburg_weather.py --dry-run
```

The initial design range ends at 2023-05-01. May-August outcomes remain sealed after the negative
persistent K6 daily-mode information gate. This source supports masked environmental field
reconstruction/forecast diagnostics, but not measured radio, relay, retry or energy claims.

### LoRa signal quality and GPS multi-gateway trace

Zenodo record [`13835721`](https://zenodo.org/records/13835721), DOI
`10.5281/zenodo.13835721`, is licensed CC BY 4.0. Its 1,210 packet rows contain contemporaneous
RSSI/SNR outcomes at three passive gateways, spreading factor, timestamp and GPS. The adapter treats
RSSI zero as no reception; zero SNR with nonzero RSSI is valid. It resets each device at gaps
strictly greater than 300 seconds.

```bash
.venv/bin/python scripts/download_datasets.py --dataset lora_gps_gateway
.venv/bin/python scripts/download_datasets.py --dataset lora_gps_gateway --verify-only
.venv/bin/python scripts/probe_lora_gps_gateway.py --dry-run
```

The complete file was inspected during the 2026-08-26 feasibility audit, so it is development-only
and has no fresh split. The exact-K1 action is a counterfactual listener allocation over real
same-packet outcomes; gateway control, feedback traffic, idle listening, latency and energy are not
available. The source therefore cannot support network/energy Pareto, decentralized-role or MCU
deployment claims.

### AERPAW mobile LoRaWAN gateway trace

Dryad DOI [`10.5061/dryad.w0vt4b939`](https://datadryad.org/dataset/doi:10.5061/dryad.w0vt4b939)
is published under CC0 1.0. The source records one mobile transmitter cycling DR0--DR3 and six
passive gateways. It is useful for real link reception/RSSI/SNR calibration, but it is not a
peer-swarm, routing or relay trace.

Dryad currently protects the browser download with a proof-of-work page, so this source is manual
and hash-pinned rather than automated. Place file 3840956 at the path below and extract the four
pinned members with a 7z-compatible tool:

```text
aerpaw_lorawan/_downloads/LoRaWAN_Gateway_Performance_and_Vehicle_Tracking_Data.7z
aerpaw_lorawan/_downloads/extracted/LoRa_meta.sigmf-meta
aerpaw_lorawan/_downloads/extracted/LoRa_data.sigmf-data
aerpaw_lorawan/_downloads/extracted/failed_tx_packages.csv
aerpaw_lorawan/_downloads/extracted/Gateway-dataRate-pk-Table.csv
```

```bash
.venv/bin/python scripts/download_datasets.py --dataset aerpaw_lorawan --dry-run
.venv/bin/python scripts/probe_aerpaw_lorawan.py --dry-run
```

The publisher SigMF metadata repeats each distinct packet--gateway reception `n` times when `n`
gateways received that packet. The source-bound adapter verifies that every repeated row and RSSI/SNR
pair is identical, then reduces 86,765 capture rows to 25,013 distinct gateway receptions over
8,602 packets. It also joins 462 all-gateway failures and maps the publisher's blank failed-packet
DR field to DR0, consistent with the DR0/SF10 cycle.

The complete readiness screen is terminal for dynamic gateway roles: the best fixed gateway receives
93.98% of packets, while an any-gateway hindsight choice reaches 94.63%, only 0.65 percentage points
or 10.81% miss-loss reduction. The same gateway is best in 15/16 chronological blocks. This is below
the frozen 15% information gate, all source outcomes are now development-consumed, and no gateway
learner, fresh split, peer-network claim or hardware follow-up is authorized.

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

The current default graph uses registered mote coordinates to derive bounded inbound kNN policy
edges. It records `edge_index[0]=source` and `edge_index[1]=destination`; each receiver gets at most
`graph.max_neighbors` sources. This is real geometry with a derived communication policy, not an
observed radio-link trace. The optional connectivity-file mode instead uses the published
all-period link averages and records that distinct provenance.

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

Automatic destination for EN54 v2 from its Mendeley source page:

```text
indoor_fire/indoor_fire_detection_multisensornodes_dataset.csv
indoor_fire/Indoor Fire Dataset with Distributed Multi-Sensor Nodes.csv
```

The loader pins and prefers the v2 detection CSV (`52,891,092` bytes, SHA-256
`091db2c5754f432ce71bdaecb95aa4f55ab805085b5c2b73083a112320614e06`). Its actual schema is
304,920 rows by 24 columns: nine nodes, 33,880 aligned 10-second time points, and 15 physical
sensor channels. This differs from the publisher's short shape description, so the file contract,
not the prose count, is authoritative.

The deployment-facing profile selects five channels available in both fire datasets:
`CO_Room`, `H2_Room`, `PM05_Room`, `PM10_Room`, and `VOC_Room_RAW`. Identifiers and labels can never
enter the sensor tensor. The declared D3 profile removes `Ventilating`, then retains only complete
nine-node times. That produces 31,669 time points and 18 real temporal gaps. Recurrent state and
messages reset at every gap and every experiment-group boundary.

The primary protocol is three-fold scenario/run CV. Train, validation, and test never share a
group; all 12 positive event runs are tested exactly once across the folds. Validation selects the
classification threshold, which is then frozen for test. The CSV has no trustworthy node geometry,
so coordinates and the physical graph remain absent. Any virtual topology must carry its seed and
generator provenance; this dataset cannot support a physical localization claim by itself.

Normalization metadata is part of deployment provenance. The retained baseline fits mean and
standard deviation on train only, then QAT learns against fixed Q0.7 clipping. A configurable
`q7_robust_symmetric` alternative enlarges each denominator so a selected absolute train
percentile maps to a target Q7 magnitude. On PM fold 0, p99.9/target-0.95 reduces the observed train
out-of-range fraction to 0.0570%, but after correcting the float/QAT stage contract its float
AutoRole validation AUPRC is only `0.884486 +/- 0.004863`, versus standard z-score
`0.996725 +/- 0.002176`. Robust final-QAT-8 is `0.772993 +/- 0.138205`; it is not compared as a
matched final model because the upstream float degradation already rejects it. The older
`0.666607/0.914296` comparison used a stage-polluted configuration and is invalid. Neither
validation nor test participates in fitting either normalization.

### Industrial Hall external validation

The Industrial Hall Early Fire and Nuisance dataset is reserved for zero-shot/domain-shift
evaluation and is not part of first-round training. Download it once from the Mendeley page printed
by the dry-run command, then extract it under:

```text
/home/dodo/projects/datasets/indoor_fire_industrial/
```

The pinned source is `35,800,222` bytes with SHA-256
`b431b611a44e4282510bd53158aaa71512554481433d8f3a90f9475c17134839`. Its nodes sample at nominal
10-second intervals but are not timestamp-synchronous. UTC 10-second binning yields 27,598 complete
nine-node steps without duplicate node/bin pairs. The numeric `fire` column is the primary target;
`anomaly_label` would incorrectly mix nuisance events into fire. Publisher and scenario-derived
nuisance labels are both retained so their disagreement remains auditable.

Industrial Hall is a zero-shot target. EN54 train normalization and its validation-selected
threshold are frozen; no Industrial statistic or label may be fitted. Do not merge Industrial rows
into EN54 training or select a checkpoint from its test score.

### UCI Hydraulic

The UCI condition-monitoring archive is hash-verified and contains 2,205 complete 60-second
operating cycles. The first adapter deliberately keeps only the six homogeneous pressure sensors
`PS1`--`PS6` as native nodes, downsamples each cycle to 60 one-second steps, and uses pump leakage
from `profile.txt` as the event label. Complete operating-profile runs, not individual windows,
are assigned to train/validation/test. It is a useful real multi-sensor interface and missing-data
benchmark, but it is not high-frequency vibration evidence.

A separate `PS1` artifact demonstrates the single-sensor case. Sixteen causal lag/gain/noise
views are created inside the same source group and split with a seeded connected policy graph.
The artifact is explicitly marked `causal_virtual_views_not_physical_nodes_or_topology_fidelity`.

### UCI MetroPT-3

[MetroPT-3](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset) is UCI dataset 791,
DOI `10.24432/C5VW3R`, licensed CC BY 4.0. It contains 1,516,948 timestamped records from one
operational train compressor Air Production Unit (APU): pressure, oil temperature, motor current,
and analogue/digital valve signals. It is a large multichannel equipment time series for anomaly
detection, prediction and masked completion. It is not an accelerometer dataset and must not be
reported as vibration evidence.

The official ZIP is pinned at SHA-256
`aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a`. The adapter reads
`MetroPT3(AirCompressor).csv` directly from that ZIP, avoiding a second 218 MB extracted CSV. All
15 signals remain local channels of one real node, `MetroPT3_APU`; channels are never presented as
15 physical agents. Coordinates and a physical graph are absent.

UCI describes the table as unlabeled but publishes four company-reported air-leak intervals. The
adapter exposes those intervals as `event` and `failure_id`, with inclusive boundaries and an
explicit warning that the publisher-local timezone is unspecified and that the reports are not
exhaustive sample-level ground truth. Missing masks come only from non-finite/unparseable source
CSV cells; metadata also records that UCI reports no missing values.

The source split is chronological and group-safe: February is train, March--April validation, and
May onward test. This preserves UCI's recommendation to train on the first month. Timestamp gaps
over 15 seconds and both split boundaries reset recurrent state; normalization is fitted only on
February. The official semantic-v1 transform maps the publisher's seven analogue channels by name
to train-only p99.9/Q7-aware scaling and its eight binary channels to fixed `-0.5/+0.5` values
(`-64/+64` in Q0.7). Missing values remain numeric zero with a separate zero mask. The publisher
PDF order (`Motor_current`, then `Oil_temperature`) and CSV storage order (the reverse) are both
hash-bound, rather than inferred from column position. The optional multi-agent derivative uses
seeded causal lag/gain/noise views that cannot
cross a reset or split. Its connected policy graph and seeded coordinates are communication-domain
randomization, not physical APU nodes, wiring, geometry, propagation or topology convergence.
The legacy `metropt3_apu` artifact is retained only because the frozen temporal-reporter RED result
binds its old fingerprint; do not overwrite it or compare its metrics directly with semantic-v1.

```bash
uv run python scripts/download_datasets.py --dataset metropt3 \
  --root /home/dodo/projects/datasets

uv run python scripts/preprocess_data.py --dataset metropt3 \
  --data-root /home/dodo/projects/datasets \
  --config configs/datasets/metropt3.yaml \
  --out data/processed/official/metropt3_apu_semantics_q7_v1

uv run python scripts/virtualize_timeseries.py \
  --processed data/processed/official/metropt3_apu_semantics_q7_v1 \
  --source-node 0 --nodes 8 --max-lag 8 \
  --topology random_connected --max-neighbors 4 --seed 23 \
  --out data/processed/official/metropt3_apu_virtual8 --dry-run
```

For the full MetroPT-3 source, dense eight-view `x+mask` alone are estimated at 1,456,270,080
bytes before labels, temporary arrays, or compressed output. The CLI reports this estimate in
`--dry-run` and refuses materialization above its 512 MiB default unless the caller explicitly
overrides it. Prefer a bounded, provenance-preserving source artifact or an online view transform
for training; the override is an acknowledgement, not a memory guarantee.

The online path stores only reset-safe `[start, stop)` segments and materializes one selected
window. Noise is keyed by seed plus absolute time/node/channel, so overlapping windows are exactly
repeatable regardless of sampling order. On the full artifact, an eight-node 64-step window uses
61,440 B for `x+mask`, 63,488 B including the repeated event target, and 252,416 B for all temporal
multitask arrays. February train is divided into 36 reset-safe intervals. The source NPZ is still
loaded in memory (about 305 MiB unnormalized or 521 MiB normalized peak RSS in the observed smoke),
so this closes virtual-node expansion, not disk-streaming of the original source.

```bash
uv run --frozen python scripts/run_online_virtual_views.py \
  --processed data/processed/official/metropt3_apu_semantics_q7_v1 \
  --config configs/continuous_role_smoke.yaml \
  --split train --nodes 8 --steps 64 --max-lag 8 \
  --topology random_connected --max-neighbors 4 --seed 23 --dry-run

uv run --frozen python scripts/run_online_virtual_views.py \
  --processed data/processed/official/metropt3_apu_semantics_q7_v1 \
  --config configs/continuous_role_smoke.yaml \
  --split train --nodes 8 --steps 64 --max-lag 8 \
  --topology random_connected --max-neighbors 4 --seed 23
```

### KAIST rotating-machine vibration v6

The pinned `vibration.zip` is 2,659,778,162 bytes with SHA-256
`df73fa80371a2ad3c983825044447b7772fcefd1db2ac409b2b298b533e4659f`. It contains 45 MATLAB v5
records spanning 0/2/4 Nm and normal, bearing inner/outer race, misalignment, and unbalance
conditions. Each record exposes four native accelerometer points at 25.6 kHz. This is the first
high-frequency homogeneous-node vibration benchmark; the point coordinates and physical wiring
are not published.

The adapter reads directly from the verified ZIP, so a second 3.7 GB extraction is unnecessary.
Non-overlapping 2,560-sample windows produce 0.1-second RMS, peak, crest, kurtosis, zero-crossing,
spectral-centroid, low-band and high-band features. Every source file contributes at most 600
windows to avoid duration imbalance. The split holds out complete torque domains: 0 Nm train,
2 Nm validation and 4 Nm test, with 9,000 steps in each. The optional SciPy parser stays outside
the base environment and is installed with `uv sync --extra kaist`.

Split provenance is the complete ZIP member name, recorded per timestep in `groups_by_time`.
Binary event labels come from the parsed filename fault family (`Normal = 0`, every fault family
`= 1`), and normalization is fitted on the 0 Nm training split only.
Each split contains 15 disjoint MAT-file groups; recurrent state resets at every file boundary,
and the loader fails closed if a file appears in more than one split. There is no cross-file or
window leakage between train, validation and test. There is, however, severe and structurally
important class imbalance: each split has one Normal file (600 timesteps) and 14 fault files
(8,400 timesteps), hence 93.33% fault timesteps and node targets. The same fault families and
severity settings recur at each torque. The split therefore measures exploratory load-domain
transfer only; it is not an unseen-machine, unseen-fault-instance or physical-topology protocol,
and the adapter records it as `split_paper_eligible: false`.

#### KAIST evaluation and replay validity

The original exploratory eight-episode replay selected a source-file segment uniformly. With
only one Normal file among 15, the probability that eight independent episodes contain no Normal
file is `(14/15)^8 = 57.58%`. This occurred for seeds 13 and 23: all 512 node targets were positive,
so AUROC and AUPRC were undefined. Seed 7 happened to contain one Normal episode and had 448
positive plus 64 negative targets. The historical path
`runs/kaist_rl/_exploratory/gate_ppo.json` is no longer present in the current workspace, so its
bytes cannot be revalidated. Its recorded aggregate treated an absent AUPRC as zero; neither that
historical aggregate nor its method ordering can support a gate comparison.

KAIST now records `binary_balanced_segment_then_uniform_offset` as its recommended replay policy.
It alternates between all-Normal and all-fault reset-safe file segments, then selects an offset
inside the chosen file. `--sampling-policy auto` consumes that provenance; for legacy processed
artifacts without the field, it detects whether both the training and evaluation splits can
support this policy. Evaluation rejects a target schedule without both classes, reports finite
task-output coverage separately by class, and no longer substitutes zero for an undefined AUPRC.
This is controlled class-balanced sampling, not a claim that the source population is balanced.

The current stratified evaluator was also applied post hoc to the existing seed-23 supervised
checkpoints under `runs/kaist_rl/_exploratory/{teacher,student}/seed_23/` without retraining. It
selected 512 timesteps per split, giving 1,024 positive and 1,024 negative node targets; the
validation-selected threshold was then frozen for test:

| Checkpoint | Split | AUPRC | AUROC | Calibrated F1 |
| --- | --- | ---: | ---: | ---: |
| teacher | validation | 0.83999 | 0.77020 | 0.71214 |
| teacher | test | 0.80693 | 0.72850 | 0.64479 |
| student | validation | 0.72044 | 0.64698 | 0.68032 |
| student | test | 0.62269 | 0.54515 | 0.66406 |

The balanced random-AUPRC baseline is 0.5. By contrast, the old evenly-spaced evaluation had
1,912 positive targets out of 2,048 (93.36%); its calibrated F1 of 0.96566 is exactly the
all-positive F1 at that prevalence. The old teacher/student test AUPRC values of 0.97705/0.95019
must therefore not be compared directly with the balanced values above. These results show that
the teacher contains ranking signal and that the one-epoch student remains weak; they are not
final model-quality results.

#### Final exploratory gate-only replay artifact

`runs/kaist_rl/_exploratory/gate_ppo_balanced.json` (current compacted-file SHA-256
`5af6f62541fc4e25c48f343c219744aca69d61d1ecf68612cb1b55985db7d400`) contains 24 paired runs.
Its `compaction.source_sha256` records the distinct pre-compaction source SHA-256
`e4b77497da2bbfd745aa0283ae7f6839bb6d2db9a04f40518f4f3bc9bf5aa555`:
three seeds, four gate-policy variants, two resource coefficients and eight PPO updates. Every
evaluation uses eight 16-step episodes on four nodes and contains exactly 256 positive plus 256
negative targets. Train/evaluation schedule hashes are paired across variants. Event bookkeeping
is now finite in every run (`nonfinite_event_score_rate = 0`). Both replay and policy use a seeded
virtual `random_connected` graph because KAIST publishes no physical graph.

The task head is executed for only 29.69%--37.50% of targets. AUPRC is therefore conditional on
finite, task-active outputs and must be read with the reported positive/negative prediction
coverage; the reward additionally includes the fixed abstention penalty. Three-seed aggregate
results are shown as means, with population standard deviation after `±`; each change is
final minus the paired warm-start evaluation:

| Gate policy | Resource coefficient | Final AUPRC | AUPRC change | Reward change | Utilization | Task-active rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IPPO direct | 0.00 | 0.56552 ± 0.01109 | -0.00451 | +0.00464 | 0.40227 | 0.32227 |
| IPPO direct | 0.05 | 0.56627 ± 0.01049 | -0.00375 | +0.00200 | 0.40209 | 0.31966 |
| IPPO latent-2 | 0.00 | 0.56112 ± 0.01032 | -0.00233 | -0.00004 | 0.44473 | 0.37500 |
| IPPO latent-2 | 0.05 | 0.56077 ± 0.00983 | -0.00268 | -0.00004 | 0.44473 | 0.37500 |
| RMAPPO direct | 0.00 | 0.56595 ± 0.01071 | -0.00408 | +0.00283 | 0.40272 | 0.31901 |
| RMAPPO direct | 0.05 | 0.56621 ± 0.01050 | -0.00382 | +0.00176 | 0.40238 | 0.31836 |
| RMAPPO latent-2 | 0.00 | 0.56029 ± 0.01076 | -0.00317 | -0.00007 | 0.44473 | 0.37500 |
| RMAPPO latent-2 | 0.05 | 0.56154 ± 0.01083 | -0.00192 | -0.00002 | 0.44473 | 0.37500 |

The artifact's mechanical exploratory Pareto filter selects IPPO-direct at coefficient 0.05, but
the differences are smaller than the between-seed standard deviations and every mean AUPRC
change from the warm start is negative. Latent interventions are also cautionary: shuffling has
approximately zero reward effect, while freezing, zeroing or replacing the latent with neutral
gates improves mean reward by about 0.031, 0.052 and 0.063 respectively. Thus this run validates
the paired, balanced gate-training plumbing and proxy resource accounting only. It does not
establish a best MARL algorithm, useful learned role semantics, convergence, real-topology
transfer, MCU latency/memory/energy, or final task quality. Message and task content remain frozen
from the supervised warm start; PPO optimizes only five stochastic resource gates. The `rmappo`
labels identify the centralized-critic variant in this minimal experiment, not a canonical RMAPPO
implementation claim.

`kaist_point1_virtual16` additionally turns one real Point1 stream into 16 causal views. This is a
domain-randomization experiment, not a claim that the machine had 16 accelerometers.

### Virtual-view rules

Virtual nodes may use only current/past source values from the same complete source group and the
same split. The implementation records source fingerprint, source node, lag/gain/noise seed,
coordinates, graph generator and output fingerprint. It rejects a group that spans more than one
split. Such data can test robustness over a declared topology distribution; without a real graph
distribution or graphon/random-geometric assumptions, it cannot prove probabilistic convergence
to an unknown physical topology.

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
uv run python scripts/inspect_datasets.py \
  --data-root /home/dodo/projects/datasets --out runs/dataset_report

uv run python scripts/preprocess_data.py --dataset intel --data-root /data/shared/datasets \
  --config configs/datasets/intel.yaml --out data/processed/official/intel_full

uv run python scripts/prepare_replay_task.py \
  --processed data/processed/official/intel_full \
  --out data/processed/official/intel_event_seed23 --seed 23 \
  --sigma 4 --amplitude 2 --channel 0

uv run python scripts/preprocess_data.py --dataset lwsndr --data-root /data/shared/datasets \
  --config configs/datasets/lwsndr.yaml --out data/processed/official/lwsndr_multihop

for fold in 0 1 2; do
  uv run python scripts/preprocess_data.py --dataset indoor_fire \
    --data-root /home/dodo/projects/datasets --config configs/datasets/indoor_fire.yaml \
    --split-fold "$fold" --out "data/processed/official/indoor_fire_fold_$fold"
done

uv run python scripts/preprocess_data.py --dataset industrial_fire \
  --data-root /home/dodo/projects/datasets --config configs/datasets/industrial_fire.yaml \
  --out data/processed/official/industrial_fire_external

uv run python scripts/validate_fire_cv.py \
  data/processed/official/indoor_fire_fold_{0,1,2}

uv sync --extra kaist
uv run --extra kaist python scripts/preprocess_data.py --dataset kaist_vibration \
  --data-root /home/dodo/projects/datasets --config configs/datasets/kaist_vibration.yaml \
  --out data/processed/official/kaist_vibration_features

uv run python scripts/virtualize_timeseries.py \
  --processed data/processed/official/uci_hydraulic_pressure --source-node 0 \
  --nodes 16 --max-lag 8 --topology random_connected --seed 23 \
  --out data/processed/official/uci_hydraulic_ps1_virtual16
```

`prepare_replay_task.py` uses independent deterministic seed streams for train, validation and
test. It injects signal only where the source mask is observed, retains the full generated event
label as ground truth, fingerprints the source/output, and refuses to overwrite an existing task.
The resulting label is a seeded event on real sensor background, not a measured Intel event.
