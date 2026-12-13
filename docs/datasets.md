# Datasets and processed format

The source and rights boundaries below remain in force. Consult the
[current adapter map](repository_map.md) before following older examples.
Commands for retired studies, including fire and KAIST preparation, refer to
the [historical checkout](repository_map.md#historical-checkout).

Raw data stays outside the repository. A shared machine may use `/data/shared/datasets`; this
workstation currently uses `/home/dodo/projects/datasets` because `/data` is root-owned. Set
`AUTOROLE_DATA_ROOT` to override both. Public sources are pinned in
`configs/datasets/sources.yaml` and downloaded idempotently with hashes and provenance:

```bash
uv run python scripts/data/download_datasets.py --dataset all --dry-run
uv run python scripts/data/download_datasets.py --dataset intel lwsndr
uv run python scripts/data/download_datasets.py --dataset intel lwsndr --verify-only
```

The OPPORTUNITY route uses the five upper-body IMUs (`BACK`, `RUA`, `RLA`, `LUA`, `LLA`) as five
native physical-location nodes. The official archive is UCI dataset 226 (CC BY 4.0, DOI
`10.24432/C5M027`). Axis, modality, shoe, object, ambient, UWB and annotation fields are not nodes.
The adapter reads the 24 subject/run files directly from the hash-bound archive, keeps raw missing
masks, and freezes S1/S2 train, S3 validation and S4 test without crossing run boundaries:

```bash
uv run python scripts/data/download_datasets.py --dataset opportunity \
  --root /home/dodo/projects/datasets
uv run python scripts/data/preprocess_data.py --dataset opportunity \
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

## P1 authoritative semantic screen

`configs/datasets/registry.yaml` is the current machine-readable semantic registry. It separates
native sensing geometry (`G_sense`), measured radio evidence (`G_radio`), and raw interaction
graphs (`G_interact`) instead of treating any synchronized table as a wireless network. P1 selected
Intel Lab and Freiburg as spatial sources, OPPORTUNITY/PAMAP2/MHEALTH as representation sources,
and FlockLab as descriptive link evidence. Hydraulic and MetroPT-3 remain process controls.

Exathlon process-failure traces were unsuitable for raw CPU-idle monitoring, while two consumed
CPU-contention development traces exposed a strong low-idle task signal and a system-level
calibration issue. Four larger CPU-contention trace values were subsequently frozen by official
Git blob identity before download for one value-held transfer evaluation. Their labels had already
informed task construction, so this boundary tests value transfer and is not described as fully
fresh confirmation. The first retained attempt stopped before any arm or metric because app8 and
app9 each contain one exact adjacent duplicate timestamp. The repaired adapter collapses only a
duplicate whose four selected CPU values are identical; conflicting duplicates and time reversal
remain hard errors.

The historical P1 decision, block results, negative controls, source verification and profiles
remain bound by `autorole-p1-data-semantics-headroom-20260901` in `EXPERIMENT_INDEX.jsonl`.
Current research status and next action live in `ACTIVE_RESEARCH_STATE.yaml`; the historical
P1 stop label is not a current execution restriction.

## Source and license records

This document records source provenance, licenses, preprocessing semantics, and split boundaries.

WIDAR qualification follows the author-linked share and provider CC BY 4.0
declarations recorded in `configs/datasets/sources.yaml`. The bounded probe
first selected the first documented date, user1's first trial, and r1/r2.
Current packaging uses a per-user ZIP; older path assumptions and failures remain
retained. Framing and raw CSI integer semantics have independent replays. A subsequent
same-member qualification verifies full DEFLATE EOF, size and CRC, decodes
4,007 records, and reproduces the local causal frontend on 40 closed windows
with an independent unpackbits/direct-DFT implementation. These windows come
from one trial and are correlated. The subsequent fixed perception pilot consumes
only user1, gestures 1–6,
torso/orientation 1, repetitions 1–4, and receivers 1–2: 24 whole trials. Both
receivers of repetitions 1–2 form FIT; repetitions 3–4 form consumed internal DEV.
The shared integer-head quality gate failed. Subsequent repeatability and
quantization diagnostics use only repetitions 1–2, with explicit NPZ key allowlists;
they do not rescore DEV or admit whole-trial centroids as causal inputs.
The subsequent matched first-window header-reference crossfit also uses only
repetitions 1–2 and fold-specific scalers. Its centering hypothesis failed; no
reference-window or coordinate-subset rescue is admitted. A subsequent fixed
readout-position diagnostic supports proposing a separate recording-relative
one-second challenge on repetitions 5–8. That frozen-head challenge failed on the
24 new whole trials: both model sets miss the F1 floor. All 48 members have full
CRC verification; only CSI through one second and the first later header were
interpreted. Later CSI values remain closed, as do repetitions 9 onward. The
last-four-heavy-window static control exactly preserves final features and integer
outputs while reducing scheduled work; it supplies no role-mechanism evidence.
A subsequent endpoint-geometry diagnostic uses only consumed FIT repetitions 1–2
and challenge prefixes 5–8. Its excess-displacement pattern is unsupported.
Correlated pair distances establish neither a population claim nor the cause of
the classifier failure. The next audit concerns author DFS source text; sample
CSI, numerical workspaces and model payloads in code archives remain excluded.
The subsequent source audit reads only six named source/license text members
after directory inspection and full source-member CRC checks. Whole-trial
calibration/PCA and centered-window dependencies are documented; no author code
or numerical member is executed or evaluated. A license file under TFTB does not
establish a uniform license for the entire bundle. The archive is the current
author-distributed version, without an exact-2019-release claim. Retained
archive metadata has 20 repetitions per combination, while the paper’s Dataset-1
summary reports five. The selected archive is not asserted to reproduce that
published benchmark protocol. Other
members, population benchmark
splits and cross-receiver alignment remain unqualified. The dated README defines
the filename labels; its conflict with generic project HTML is retained. The CSI
Tool's receiver-local clock and driver counter definitions do not establish a
shared epoch or common transmitted-packet identity. This does not enable a
whole-corpus downloader.

Historical experiment outcomes belong in `EXPERIMENT_INDEX.jsonl`; a dataset appearing here does
not make its retired adapter or experiment route active.

### Sensor.Community and PeMS metadata screens

The 622 review reads documentation only; neither candidate is admitted for native
experimental evidence. Sensor.Community's official
[API wiki](https://github.com/opendata-stuttgart/meta/wiki/EN-APIs) asks clients to
leave timestamp assignment to the server. Its daily archive and SDS011 support
therefore do not establish source measurement times or bounded delivery delay.
Archive schema/type stability, sampling, QC and coordinate/relocation provenance
also remain unqualified. The official site's contents license links DbCL/ODbL;
code licenses do not replace those conditions. No archive readings, live API
values, maps or device locations were requested.

[Caltrans PeMS](https://dot.ca.gov/programs/traffic-operations/mpr/pems-source)
describes archived detectors and historical speed reprocessing. The 623 review
finds an explicit public data reuse/redistribution statement in its
[2023 report's final Data Summary](https://dot.ca.gov/-/media/dot-media/programs/research-innovation-system-information/documents/final-reports/ca23-task3370-a11y.pdf),
PDF page 36, printed page 26. This is evidence about the described PeMS traffic
product, beyond a report copyright notice; exact conditions/version for a
derived DCRNN HDF still need qualification. The official project dictionary
distinguishes station and adjusted coordinates, lane count and revision fields.
Road-use category `ML/OR/FR` is not detector hardware identity.

At author commit `602afd9d`, the location files retain 207 METR-LA and 325
PEMS-BAY unique station IDs with finite nominal coordinates. LA's ordered IDs
match the author's list. BAY is headerless: default CSV header inference drops
its first station. The original strict-header failure and a failed request for
the pinned BAY ID-list path are retained; the explicit schema keeps all rows.
BAY's independent ID-list and both HDF column bindings remain unverified.
These are station inventory results, not measured geometry accuracy, radio,
source synchronization or a native density intervention.

The pinned author preprocessing constructs rolling input/target windows before
splitting examples. A literal consecutive-origin example under its 12-step
target offsets shares 11 target ticks across that boundary. The scaler uses
training input values; generic metric masks accept NaN or a supplied sentinel.
This audit neither executes the external training code nor establishes its
upstream imputation lineage or actual caller sentinel. A future protocol must
bind the artifact and masks, split/purge raw indices prospectively, and treat
any initial study as conditional replay of the released processed signal.
Physical clock/hardware/radio qualification does not block designing that
logical benchmark; it remains necessary for corresponding native claims.
No HDF, speed/flow/occupancy arrays, account or terms acceptance was accessed.

The separate 624 protocol subsequently acquires the author-linked METR-LA
opaque HDF only: 57,038,056 bytes, local SHA-256
`64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05`.
The connector did not expose a provider digest; this is a local content pin,
with unchanged before/after provider descriptors. Bounded immutable-reference
segments preserve failed partial transfers and keep host stages within their
limits. The explicit 64 MiB opaque-input cap is separate from 8 MiB derived
outputs; this does not change other protocols' byte limits.

The guarded host HDF reader binds all 207 columns in author order and inspects
the global 34,272-row integer index without sorting or filling. It permits only
numeric datasets and checks storage/chunk footprints before values. Unsupported
NULL/array/object attributes are described without materialization; external,
virtual, object-value and unsafe-chunk inputs are rejected. Only rows `[0,288)`
were decoded: 59,616 finite cells, 3,032 zeros and 56,584 finite nonzero values;
no NaN, infinity or negative values in that prefix. Separate raw-offset reads
and scalar arithmetic reproduce the prefix bits, mask counts, index and station
binding. HDF offset metadata still uses the same library, so this is not an
independent HDF-format implementation.

Those 288 rows are consumed development evidence. The METR suffix and all BAY
values remain unopened under 624; a later task needs prospective FIT/DEV and
confirmation partitions before further values. The actual pinned training
caller uses zero as a loss sentinel, which does not establish a physical
observation mask. Speed units, timezone and upstream imputation causality
remain unqualified. There is no model fit, quality score, density selection,
native synchronization, energy, radio or role/int8 claim from this stage.

Protocol 625 separately freezes raw-index FIT `[0,8064)`, DEV `[8064,12096)`
and reserved `[12096,34272)` before new values. Each 12-tick local history and
three-tick-ahead target stays inside its own partition. FIT and DEV are now
consumed development; reserved METR values and all BAY values remain unopened.
The shared 24-feature ridge baseline uses a fixed raw-unit quantizer, int8
weights, int32 accumulation and integer requantization. All nodes sense and
predict; no peer packets or role mechanism is involved. Target eligibility is
still a processed benchmark mask. Descriptive week/day metrics do not turn
correlated traffic windows into independent native confirmation.

Protocol 626 reuses exactly those consumed FIT/DEV ranges. Author coordinates
define one nominal nearest peer per receiver as a logical information
association. Generated 12-byte unicasts arrive after one index tick, with
periods 1 and 12; this is neither radio reachability nor measured latency.
Seven shared models compare local lag/clock/EMA inputs against matched age,
self-cache and peer-cache inputs, including warmup/terminal packets, buffers,
routing and in-flight fields in analytical costs. Both fixed opportunity gates
fail; all seven numerical replays and four wire-byte digest/count proofs pass.
This closes that continuous-sensing setup, not all peer information or roles.
Any distinct sensing-budget experiment must predeclare masks and budgets and
keep inactive values and their underlying validity evaluator-only. The
reserved suffix and BAY boundary are unchanged.

Protocol 627 pairs continuous sensing with three fixed hash assignments of
24-on/24-off acquisition at exactly half the per-node attempt budget. It copies
both values and validity only at active positions. Persistent own last-valid
caches prevent an artificial loss of history, and fresh peer reports carry
acquisition timestamps. All fixed targets, including inactive nodes, remain
scored. Sixteen shared predictors and hold/direct controls fail the primary
criterion; all numerical-preservation guards pass. Eight split independent
reports reproduce every model, rule, mask, wire stream, metric/cohort and cost.
The original 25-second replay timeout is retained; smaller groups and scratch
blocks recover within unchanged host limits. These remain consumed-source
development results, with no new source, native-causality or physical-cost
admission. A subsequent structural diagnostic is restricted to FIT and must be
specified before inspecting its outputs.

The separate [Mobile Century export](https://traffic.berkeley.edu/project/downloads/mobilecenturydata)
documents 30-second per-lane loop counts/occupancy, Unix UTC and approximate
station coordinates for its 2008 field test. Its registration and research-only,
no-redistribution conditions were read, not accepted. It is not a substitute
for DCRNN provenance; source-specific authority is needed before registration.

### UK-AIR London hourly PM2.5

Defra's [Automatic London Network](https://uk-air.defra.gov.uk/networks/network-info?view=ALN)
publishes QA/QC hourly measurements, station coordinates and method metadata under the Open
Government Licence v3.0. The selective AutoRole view uses five stations whose 2021--2023 annual
files report ratified reference-equivalent PM2.5: BEX, HRL, KC1, TED2 and HP1. The files remain
outside Git and are pinned by exact byte count and SHA-256 in
`configs/tasks/uk_air_london_pm25_transfer_boundary.yaml`.

The source preflight rejected 2019--2020 as the primary interval after annual headers exposed
TEOM-FDMS/BAM transitions; CLL2 and HORS were also excluded from the main roster because their
2021--2023 annual method labels were inconsistent with the selected files. The task boundary uses
2021 for model fitting, 2022 for bounded mechanism selection, and 2023 for no-retune development
replication. The five 2024 bodies remain unopened as one held year. UK-AIR provides no peer-radio,
packet, route, latency, or energy trace, so coordinates define only `G_sense` and node-to-collector
interaction.

```bash
uv run python scripts/data/fetch_uk_air_london_pm25_development.py
uv run python scripts/data/fetch_uk_air_london_pm25_development.py --actual
uv run python scripts/data/fetch_uk_air_london_pm25_development.py --verify-only
```

### ChirpBox outdoor LoRa connectivity and environment

Zenodo record [`5519683`](https://zenodo.org/records/5519683), DOI
`10.5281/zenodo.5519683`, is licensed CC BY 4.0 and accompanies the SenSys DATA 2021 paper
`10.1145/3485730.3493696`. It contains four months of 21-node outdoor measurements: each
connectivity evaluation schedules every transmitter for 20 collision-free 8-byte probes while all
other nodes record directed PRR/RSS/SNR, followed by per-node SX1276 temperature. AutoRole's first
use is a development-only active link-monitoring task at fixed SF7/480 MHz. The published matrix is
indexed receiver-by-transmitter, so selecting one source pays for its measured 20-probe column;
unselected current columns remain evaluator-only.
The data provide measured aggregate PRR, not individual packet identities or nRF52840/BLE energy.
The pinned 541,073,994-byte CSV was acquired outside Git after the boundary commit and verified by
its published MD5 plus a recorded local SHA-256; raw bytes remain outside the repository.
The chronological split and first opportunity test are in
`configs/tasks/chirpbox_active_link_monitoring.yaml`; later ranges must not be used for tuning.
The tested bounded rework was closed by the indexed September 5 result. Its standalone
implementation and `bounded_rework` config stanza were retired; both negative result files
remain indexed, and the exact runner/config are recoverable at `f9a52bcb`. The shared loader,
monitoring/factorial helpers, source attribution and unopened-range boundary remain active.

### UCI MHEALTH

UCI dataset [`319`](https://archive.ics.uci.edu/dataset/319/mhealth+dataset), DOI
`10.24432/C5TW22`, is licensed CC BY 4.0 and contains 50 Hz recordings from native chest,
left-ankle and right-lower-arm devices for ten subjects and twelve activities. The source-bound
AutoRole view uses only the three accelerometer axes common to all devices; ECG and the
ankle/arm-only gyroscope and magnetometer channels are excluded from the shared-node input.

```bash
uv run python scripts/data/download_datasets.py --dataset mhealth
uv run python scripts/data/download_datasets.py --dataset mhealth --verify-only
```

Activity-zero intervals and label changes are reset boundaries. Historical work consumed all ten
subjects across development and held evaluations, so this source must not be reused as a fresh
target. It has no measured radio topology or energy ledger. The former source-bound adapter and
transfer route are retired; retained results are indexed in `EXPERIMENT_INDEX.jsonl`.

### UCI Daily and Sports Activities

UCI dataset [`256`](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities), DOI
`10.24432/C5C59F`, is licensed CC BY 4.0.  It records 19 activities from eight subjects with five
Xsens MTx units on the torso, both arms and both legs, with nine motion channels sampled at
25 Hz. These five units are not identical in accelerometer range: the original paper's Section 2
specifies ±5 g at the two wrists and ±18 g at the torso and knees. The paper describes wired
connections to an Xbus Master and Bluetooth from that gateway to a receiver, rather than five
independent radio nodes. A subject/activity recording lasts five minutes and is divided into
60 five-second files of 125 samples; these files are slices of a recording, not 60 independent
experiments. UCI raw columns are T, RA, LA, RL, LL; the paper's engineered feature-vector order
is different and must not be applied to the raw columns.

```bash
uv run python scripts/data/download_datasets.py --dataset dsads
uv run python scripts/data/download_datasets.py --dataset dsads --verify-only
```

The official archive is pinned at 170,800,010 bytes with SHA-256
`f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e`. A source-admission CRC check
decompressed all members, so none can be described as byte-unopened. Resetting at a file boundary
is an implementation choice and does not make that slice statistically independent. The earlier
source-admission audit decoded subject 1, but the later indexed gradient-weighting LOSO study
consumed design subjects 1–5. That exact route is closed; subjects 6–8 remain reserved and closed
to numeric access here. A possible T/RL/LL subset has three matched ±18 g units, but audit 645
admits no new fits, actor, quality or novelty claim. The former adapter is retired; any new
development protocol must retain subject/activity groups, distinguish dataset sample time from
physical availability, and account for paid inputs. No measured peer-radio topology, packet
ledger or energy trace is supplied.

The authenticated historical DSADS design result evaluates masked reconstruction and
next-window forecasting under source-weighted transfer; it does not establish 19-class activity
classification or shared local int8 quality. Its embedded semantic configuration verifies design
LOSO over subjects 1–5 and training-fold normalization, but the exact original configuration bytes
and complete feature contract remain unrecovered. The separately frozen
`configs/tasks/dsads_three_unit_perception_v1.yaml` specifies an ordinary T/RL/LL classification
prerequisite with fixed features and ten new heads; it opens no reserved subjects and admits no
role mechanism. Dynamic sensor selection and stable finite-state sampling already have prior
methods, including IDSS and AdaSense; they must be treated as strong references and controls.

That prerequisite has now completed on the exact 570 selected members from design subjects
1–5, with five subject folds and ten shared heads. The full int8 head attains mean macro-F1
0.599875 and mean NLL 1.241936 nats. All seven ordinary quality gates pass, but the cheap
subject-2 head loses 0.0134478 macro-F1 under quantization, exceeding the frozen 0.01 limit.
The joint decision therefore closes this fixed feature/linear-head opportunity without rescue.
Five independent preparation proofs, ten saved-model mathematical replays and all 324,900 C
accumulators pass; these do not independently reproduce optimizer training. See indexed
`autorole-p1r-dsads-threeunit-perception-v1-20261029` and its `quantization.csv`/`costs.csv`.
Subjects 6–8 remain closed. This is a five-second task with a float frontend and an int8 affine
head; it supplies no fast-transition, role, native density or measured hardware-cost evidence.

### UCI Daphnet Freezing of Gait

UCI dataset [`245`](https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait),
DOI `10.24432/C56K78`, is licensed CC BY 4.0. It contains three synchronized 64 Hz
accelerometers at the ankle, thigh and trunk/hip of ten people with Parkinson's disease.
The official annotations distinguish experiment-external samples, normal experiment activity
and freezing-of-gait events. The archive contains 17 recording files, 1,917,887 samples and
237 annotated freeze onsets.

```bash
uv run python scripts/data/download_datasets.py --dataset daphnet_fog
uv run python scripts/data/download_datasets.py --dataset daphnet_fog --verify-only
```

The first model/readiness view opens only subjects 1--6. These six subjects contain 734,422
in-experiment samples across 22 uninterrupted experiment segments and 172 freeze onsets; subject
4 is an important no-freeze negative. During source admission, a one-time archive audit decoded
the per-subject label/event counts for all ten subjects. Subjects 7--10 are therefore reserved from
model selection but cannot be called globally blind or fresh. The three body sites are native
sensing locations but do not define a measured radio topology, so the source can test causal
sensing/compute/reporting hypotheses only with explicitly modeled communication and work.

The 649 document audit confirms the provider's millisecond timestamp, three acceleration blocks
in mg, and labels 0 (outside experiment), 1 (non-freeze), and 2 (freeze). The related original
[BODYNETS 2009 study](https://eudl.eu/pdf/10.4108/ICST.BODYNETS2009.5852) describes a central
wearable computer, four-second context, half-second updates, and auditory-cueing off/on sessions.
Its video-derived annotation and two-second evaluation tolerance do not establish physical
onset accuracy or network latency. The browser exposed the primary paper, while both host
download attempts returned 403; exact paper bytes and identity with the UCI-cited 2010 export
remain unverified. Uniform sensor-class descriptions do not establish chip/range/calibration
equivalence. Retrospective scheduling must hold recorded trajectories fixed and cannot claim a
new controller's clinical or physical effect. Existing high-rate-mask and conditional-risk
families remain closed; a different delivered-output task requires its own explicit contract.

### FoG-STAR

Zenodo record [`17838806`](https://zenodo.org/records/17838806), DOI
`10.5281/zenodo.17838806`, is licensed CC BY 4.0. It contains 329,027 synchronized 60 Hz samples
from 22 people with Parkinson's disease wearing four Nordic Thingy:52 IMUs at the left ankle,
right ankle, lower back and wrist. Each node contributes the same accelerometer and gyroscope
axes. Video-derived annotations provide activity, FoG presence and manifestation/severity.
Crucially for AutoRole, the publisher retained real BLE missingness: per-location missing rates are
reported between 3.1% and 8.2%, including rare multi-second single-node gaps. These are measured
node-to-phone losses, not a peer-to-peer relay trace.

Before decoding sensor outcomes, the literal subject IDs 1--22 were ranked by SHA-256 using salt
`autorole-fogstar-subject-split-v1`. The frozen groups are fit
`[3,8,17,9,12,22,19,1,4,6,18]`, tune `[7,16,10,13,14]`, and initially unopened test
`[21,15,20,5,11,2]`. The original first-pilot boundary allowed only fit/tune outcomes, with splits
by subject, session and task before windows. The later indexed
`autorole-p1r-fogstar-paid-local-bid-test-confirmation-20260902` consumed all six test subjects
and rejected the frozen bidder. Subsequent fit-only fusion and pooling diagnostics culminated in
`autorole-p1r-fogstar-robust-raw-pooling-20260903`, which closed the main route and further tuning.
These historical test outcomes are consumed and closed to new selection or rescoring here;
they supply no fresh confirmation for a new mechanism. The original split is retained for
provenance. Source admission does not authorize a role, peer-radio, BLE-energy or clinical claim.

```bash
uv run python scripts/data/download_datasets.py --dataset fog_star
uv run python scripts/data/download_datasets.py --dataset fog_star --verify-only
```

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
retained in the source-bound array but marked `mask=false`. Consumers must apply that mask
before constructing measurements or truth; an unmasked minimum would include imputed values.

```bash
uv run python scripts/data/download_datasets.py --dataset freiburg_weather
uv run python scripts/data/download_datasets.py --dataset freiburg_weather --verify-only
```

The initial design range ended at 2023-05-01 and later outcomes remain sealed. Historical work did
not admit a persistent station-mode route. The source can support masked environmental field
diagnostics, but not measured radio, relay, retry, or energy claims.

The frozen native-minimum source qualification
(`autorole-p1r-freiburg-native-minimum-qualification-v2-20261025`) requires at least 168
hours per month with all 41 temperatures observed and finite. Its independently rebuilt
September--April counts are `0, 0, 155, 718, 571, 515, 204, 0` hours, so this protocol stops
before policy scoring. The retained timestamp-conversion failure and corrected qualification
do not change the station roster, mask or threshold. This limits full-network minimum truth;
it does not reject other masked field tasks or measure any policy effect.

SensorScope remains an unselected fallback. The official
[record API](https://zenodo.org/api/records/2654726) declares open access and CC BY 4.0;
the retained metadata snapshot is indexed as
`autorole-p1r-sensorscope-metadata-v1-20261025`. Its bounded directory-audit script stopped
because a case-sensitive HTTP-header lookup lost `Content-Range`; this instrument failure
does not reject the source. No station values or archive members were decompressed, and
deployment clocks, coordinates and task boundaries remain unqualified.

The versioned recovery
`autorole-p1r-sensorscope-plaine-morte-metadata-v2-20261025` validates only catalogs and
coordinates: 13 meteorological file IDs match 14 coordinate rows, with extra ID 1 retained.
The coordinate header names both `AltGPS` and `AltMap` while each data row has four columns,
so the altitude meaning remains unresolved. The horizontal columns say “swiss”; neither a
surveyed datum nor radio connectivity is inferred. Eleven exact HTTP ranges, catalog bounds
and the coordinate member CRC were independently replayed. The 355-byte field-definition
member is the only nested prose selected for the next stage; station weather values remain
unopened and source admission still requires a frozen development boundary.

The selected definition member was subsequently verified in
`autorole-p1r-sensorscope-plaine-morte-definition-v3-20261025`: it has 18 fields, including
station ID, calendar fields, epoch seconds, sequence number, and ambient temperature in column 10.
Its CRC and all three new byte ranges were independently replayed. Epoch origin, timezone,
cadence and physical synchronization still need actual-record checks; 120-second sampling is
not inferred from the general system description. The candidate is now source-bound to
[`sensorscope_plaine_morte_clock_boundary.yaml`](../configs/tasks/sensorscope_plaine_morte_clock_boundary.yaml).
That boundary permits bounded station-member decompression for CRC and columns 1--9 clock
metadata only. Weather columns 10--18 and other deployments remain closed. Even the reserved
March 12--13 fit dates require a separate frozen weather protocol before value access.

### Örebro 3D Sensor Network candidate

The author release [Orebro3DSEN](https://github.com/jburgues/Orebro3DSEN) is pinned at commit
`d5a55a0fc5e77b95456fbb7be62bc8154508dbee` (archive SHA-256
`502997e66ebaa49ecf186b9751f3d040ac9c78bf33450df53bb8934de4e9e21e`) under GPL-3.0. The full
study, Burgués et al., *Sensors and Actuators B* 304 (2020) 127309,
DOI `10.1016/j.snb.2019.127309`, reports ten independent indoor ethanol-dispersion experiments,
27 fixed MOX sensors arranged as a nominal `3 × 3 × 3` grid, and nominal 2 Hz synchronized
concentration rows. All ten logs were structurally profiled: they contain 11,892--15,239 finite
rows apiece and no empty concentration cells.

The later full paper specifies 600 seconds of baseline followed by a 5,400-second release; its
earlier conference version says 15 baseline minutes. The logs and full-paper protocol support the
600-second boundary, so the conflicting earlier statement is retained as a source caveat rather
than silently averaged. Source location, vessel size, airflow and window condition vary across
experiments and can support a condition-held split. Native timestamps have sub-second jitter and
must be preserved.

The source-bound adapter now treats each log as an indivisible experiment, retains native timestamp
jitter and negative calibrated concentrations, and keeps source condition/location evaluator-only.
The condition split is frozen before feature windows: experiments 1,2,3,6,8,9 train; 5,7 validation;
4,10 test. The default loader opens only train and validation members; test requires an explicit
transition. `C_xyz` denotes the center of one of 27 equal cells. Metric centers are derived from the
author CAD's `5.94 × 4.56 m` plan and the paper's `78 m³` room volume, so they are nominal geometry,
not surveyed node coordinates and are not used for meter-error scoring. Native source coordinates
are mapped only to the paper-supported nominal source cell (`C_xyz`) until surveyed node positions
are available. The 27 channels mix five TGS sensor models but are individually
calibrated to ethanol ppm; this supports a common concentration task, not a homogeneous-raw-
hardware claim. All outcomes were structurally profiled before admission, so there is no fresh-
source claim.

The original test outcomes, experiments 4 and 10, were subsequently opened once in
`autorole-p1r-orebro-release-spatial-contention-test-confirmation-v1-20260903`
([retained result](../outputs/p1r_orebro/orebro_release_spatial_contention_test_confirmation_v1.json)).
The later
`autorole-p1r-orebro-release-contention-root-cause-completion-v1-20260903`
([retained result](../outputs/p1r_orebro/orebro_release_contention_root_cause_completion_v1.json))
explicitly records that all source outcomes were already consumed. Thus all ten experiments
are available only as development or diagnostic evidence. The original split and default-loader
exclusion remain access guards; they do not restore fresh confirmation. Fixed nominal-grid
coloring was closed as a primary route after condition-transfer failure. Reusing this source
requires a different falsifiable hypothesis and cannot establish homogeneous hardware or a
measured radio/energy benefit. The pinned author
[README](https://github.com/jburgues/Orebro3DSEN/blob/d5a55a0fc5e77b95456fbb7be62bc8154508dbee/README.md)
confirms individually calibrated concentration channels and shared acquisition groups, without
providing a measured peer graph.

The full paper compares mean concentration, population variance and positive EWMA-derivative bout
frequency, primarily over five-minute maps. Its reported bout threshold is optimized separately by
experiment, which is not legal for a held-condition controller. The AutoRole development pilot
therefore compares those mechanisms in parallel at 30- and 300-second windows, carries bout state
causally across windows, and fits one global threshold on train experiments only. Validation never
refits a threshold, feature, static subset or persistent selector.
Because the bout state requires continuous local history, this first native pilot keeps all 27
nodes sensing and computing locally and budgets only which `K` feature summaries are reported per
window. It is a reporting-selection experiment, not evidence of reduced sensing work.

```bash
uv run python scripts/data/download_datasets.py --dataset orebro_3dsen
uv run python scripts/data/download_datasets.py --dataset orebro_3dsen --verify-only
```

### BattLeDIM L-Town leakage benchmark

The official [BattLeDIM challenge](https://battledim.ucy.ac.cy/?page_id=30) and Zenodo record
[`4017659`](https://zenodo.org/records/4017659), DOI `10.5281/zenodo.4017659`, are licensed CC BY
4.0. L-Town is a hypothetical 42.6 km water network with 33 synchronized pressure sensors sampled
every five minutes. The 2018 development release contains 105,120 complete timestamps and 14
labelled leak-rate trajectories (six abrupt and eight incipient); the nominal EPANET model has 785
nodes and 909 pipe/pump/valve links.

```bash
uv run python scripts/data/download_datasets.py --dataset battledim
uv run python scripts/data/download_datasets.py --dataset battledim --verify-only
```

The adapters open only hash-bound 2018 pressure, demand, flow, tank-level and leakage tables plus
`L-TOWN.inp`; they do not open 2019 outcomes. The 33 pressure streams remain the homogeneous-node
task inputs. The 82 demand meters, three flow meters and one tank level are separate centralized
SCADA process context used only for diagnostic data-sufficiency and residual-model comparisons
until a paid distributed acquisition path is defined. Leak identities are split chronologically
before constructing windows or thresholds. The EPANET connectivity and coordinates are nominal
hydraulic-model priors: neither is a measured peer-radio graph, surveyed deployment geometry,
energy trace, or evidence from a real municipal field deployment. This source is admitted to test
budgeted dynamic reporting and persistent responsibility against strong static placement,
graph-sampling, and leak-detection controls—not to inherit any of those stronger claims
automatically.

### LoRa signal quality and GPS multi-gateway trace

Zenodo record [`13835721`](https://zenodo.org/records/13835721), DOI
`10.5281/zenodo.13835721`, is licensed CC BY 4.0. Its 1,210 packet rows contain contemporaneous
RSSI/SNR outcomes at three passive gateways, spreading factor, timestamp and GPS. The adapter treats
RSSI zero as no reception; zero SNR with nonzero RSSI is valid. It resets each device at gaps
strictly greater than 300 seconds.

```bash
uv run python scripts/data/download_datasets.py --dataset lora_gps_gateway
uv run python scripts/data/download_datasets.py --dataset lora_gps_gateway --verify-only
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
uv run python scripts/data/download_datasets.py --dataset aerpaw_lorawan --dry-run
```

The publisher SigMF metadata repeats each distinct packet--gateway reception `n` times when `n`
gateways received that packet. The source-bound adapter verifies that every repeated row and RSSI/SNR
pair is identical, then reduces 86,765 capture rows to 25,013 distinct gateway receptions over
8,602 packets. It also joins 462 all-gateway failures and maps the publisher's blank failed-packet
DR field to DR0, consistent with the DR0/SF10 cycle.

The complete source was consumed by a readiness screen that did not admit dynamic gateway roles.
No gateway learner, fresh split, peer-network claim, or hardware follow-up remains active; the
detailed negative result is retained through `EXPERIMENT_INDEX.jsonl`.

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

The source describes `epoch` as a monotonically increasing sequence number from each mote, not a
deployment-wide clock. A full-capture audit found mote restarts and join offsets: among duplicated
cross-mote epoch values, the median wall-clock span is about 994,780 seconds (11.5 days), so joining
the whole deployment on epoch creates fictitious spatial snapshots. Current experiments therefore
use the source wall-clock timestamp, contiguous bounded bins, explicit gap resets, and a per-cell
physical-plausibility mask. The old epoch-aligned adapter remains only for reproducing historical
indexed results and must not support a new spatial claim.

The same audit found 113,550 duplicate epoch--mote groups and substantial out-of-domain raw values
(17.39% of coordinate-bound temperature rows outside -10--60 degC, 13.00% humidity outside
0--100%, and 4.16% voltage outside 2--3 V). These values are masked rather than clipped or silently
imputed. Bounds and rejection counts are emitted by the wall-clock adapter. Node selection and any
additional learned quality filter must be fitted on the training interval only.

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
labelled `synthetic_node_id_chain`, not physical provenance. The provider documents TelosB,
temperature/humidity, five-second sampling, a six-hour collection period, and normal versus
introduced-steam labels. It does not establish cross-node clock alignment, availability delays,
node-ID semantics or independent event repetitions. The original ISSNIP paper was not accessible
in audit 645; author and Crossref metadata confirm its identity only. The current adapter also
falls back from absent multihop to singlehop and discards source-file grouping. Its normalization
is train-only and observed NaNs are rejected. This source remains an unqualified steam-event
sanity candidate; the audit does not admit a native fast-decision or confirmation protocol.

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

Normalization metadata is part of deployment provenance. Mean and standard deviation are fitted
on train only, then held fixed for validation, test, and Q0.7 export. Historical normalization and
QAT comparisons are indexed evidence rather than an active experiment route; validation and test
must never participate in fitting normalization.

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

```bash
uv run python scripts/data/download_datasets.py --dataset uci_hydraulic
uv run python scripts/data/preprocess_data.py --dataset uci_hydraulic \
  --config configs/datasets/uci_hydraulic.yaml \
  --out data/processed/official/uci_hydraulic_pressure
```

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
The legacy `metropt3_apu` artifact is retained only because indexed evidence binds its old
fingerprint; do not overwrite it or compare it with semantic-v1.

```bash
uv run python scripts/data/download_datasets.py --dataset metropt3 \
  --root /home/dodo/projects/datasets

uv run python scripts/data/preprocess_data.py --dataset metropt3 \
  --data-root /home/dodo/projects/datasets \
  --config configs/datasets/metropt3.yaml \
  --out data/processed/official/metropt3_apu_semantics_q7_v1

uv run python scripts/data/virtualize_timeseries.py \
  --processed data/processed/official/metropt3_apu_semantics_q7_v1 \
  --source-node 0 --nodes 8 --max-lag 8 \
  --topology random_connected --max-neighbors 4 --seed 23 \
  --out data/processed/official/metropt3_apu_virtual8 --dry-run
```

The CLI estimates dense multi-view memory in `--dry-run` and refuses materialization above its
512 MiB default unless explicitly overridden. Prefer a bounded source artifact or the online view
transform; an override is an acknowledgement, not a memory guarantee.

The online path stores reset-safe `[start, stop)` segments and materializes one selected window.
Noise is keyed by seed plus absolute time, node, and channel, so overlapping windows are repeatable
regardless of sampling order. The source NPZ is still loaded in memory; this path avoids dense
virtual-node expansion but is not a streaming reader for the original source.

```bash
uv run --frozen python scripts/sim/run_online_virtual_views.py \
  --processed data/processed/official/metropt3_apu_semantics_q7_v1 \
  --config configs/continuous_role_smoke.yaml \
  --split train --nodes 8 --steps 64 --max-lag 8 \
  --topology random_connected --max-neighbors 4 --seed 23 --dry-run

uv run --frozen python scripts/sim/run_online_virtual_views.py \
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

#### KAIST replay boundary

Uniform source-file sampling is invalid here because each split has one Normal file and fourteen
fault files; short schedules often contain only one class. The retained replay path therefore uses
`binary_balanced_segment_then_uniform_offset`, rejects a schedule without both classes, and reports
task-output coverage by class instead of replacing an undefined AUPRC with zero. This is controlled
sampling, not a claim that the source population is balanced. Historical supervised and PPO
results are exploratory, closed, and available only through `EXPERIMENT_INDEX.jsonl`; they do not
establish a best MARL method, role semantics, convergence, physical topology, or MCU behavior.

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
uv run python scripts/data/inspect_datasets.py \
  --data-root /home/dodo/projects/datasets --out runs/dataset_report

uv run python scripts/data/preprocess_data.py --dataset intel --data-root /data/shared/datasets \
  --config configs/datasets/intel.yaml --out data/processed/official/intel_full

uv run python scripts/sim/prepare_replay_task.py \
  --processed data/processed/official/intel_full \
  --out data/processed/official/intel_event_seed23 --seed 23 \
  --sigma 4 --amplitude 2 --channel 0

uv run python scripts/data/preprocess_data.py --dataset lwsndr --data-root /data/shared/datasets \
  --config configs/datasets/lwsndr.yaml --out data/processed/official/lwsndr_multihop

for fold in 0 1 2; do
  uv run python scripts/data/preprocess_data.py --dataset indoor_fire \
    --data-root /home/dodo/projects/datasets --config configs/datasets/indoor_fire.yaml \
    --split-fold "$fold" --out "data/processed/official/indoor_fire_fold_$fold"
done

uv run python scripts/data/preprocess_data.py --dataset industrial_fire \
  --data-root /home/dodo/projects/datasets --config configs/datasets/industrial_fire.yaml \
  --out data/processed/official/industrial_fire_external

uv sync --extra kaist
uv run --extra kaist python scripts/data/preprocess_data.py --dataset kaist_vibration \
  --data-root /home/dodo/projects/datasets --config configs/datasets/kaist_vibration.yaml \
  --out data/processed/official/kaist_vibration_features

uv run python scripts/data/virtualize_timeseries.py \
  --processed data/processed/official/uci_hydraulic_pressure --source-node 0 \
  --nodes 16 --max-lag 8 --topology random_connected --seed 23 \
  --out data/processed/official/uci_hydraulic_ps1_virtual16
```

`prepare_replay_task.py` uses independent deterministic seed streams for train, validation and
test. It injects signal only where the source mask is observed, retains the full generated event
label as ground truth, fingerprints the source/output, and refuses to overwrite an existing task.
The resulting label is a seeded event on real sensor background, not a measured Intel event.
