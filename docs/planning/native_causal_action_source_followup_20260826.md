# Native Causal-Action Source Follow-up — 2026-08-26

## Question and boundary

This follow-up asks whether a real public source can support the next AutoRole software gate without
relabeling a passive measurement trace as a causal multi-node control task. It focuses on historical
wireless sensor networks, a current nRF52840 testbed, and a recent multi-transmitter C-V2X trace.

The original screen did not open outcome bytes. A later bounded follow-up streamed one public
FIT IoT-LAB CSMA raw log without retaining it and read the six small processed-statistics files;
it created no experiment namespace and used no hardware. A public source is not admitted merely
because it has many devices or radio logs. It must also have frozen terms and bytes, native action
owners, an action committed before its outcome, and enough alternative-action support to test a
same-information teacher.

## Evidence summary

| Candidate | What the primary source establishes | Missing field that blocks an AutoRole experiment | Decision |
|---|---|---|---|
| GreenOrbs | A real forest WSN with up to 330 TelosB nodes. The December 2009 study covers 29 consecutive days and 2.54 million packets under different network scale, power, packet-rate, and duty-cycle configurations. Its backend recorded sensor, route, link, neighbor and node-status data. | No official downloadable archive with dataset-specific terms and immutable hashes was found. Configurations were changed for whole trace intervals; the trace does not expose per-state randomized node actions or matched alternate outcomes. | Historical systems evidence only; do not source-bind or train. |
| CitySee | A real 1,196-node urban WSN. The paper reports more than 8 GB of C1 sensor/routing-path, C2 neighbor RSSI/link-ETX, and C3 CPU/radio/TX/RX/loop-counter traces. | No official data release or dataset license was found. CTP and collection settings are logged system behavior, not counterfactual node decisions with action propensities. | Valuable architecture precedent, not an executable data source. |
| D-Cube | A real low-power benchmark infrastructure with about 50 nodes per platform. Its nRF52840 collection suite supports up to 48 sources in a bounded-delay multi-hop task and measures reliability and average energy. The software is MIT-licensed. | D-Cube is an execution service, not a released offline action dataset. The official site says detailed individual-run results are visible only to protocol developers; public leaderboards expose protocol-level aggregates. A submitted binary also chooses a whole protocol, not a logged per-node action with alternate outcomes. | Retain as a future post-algorithm protocol benchmark; it cannot supply the missing training/headroom trace. |
| SEE-V2X | A real C-V2X cross-layer trace with 1--4 transmitters, TX/RX application logs, MAC PCAP, SCI and configuration files. Priority, packet size, interval, resource reservation, frequency resource and retransmission fields make the action/outcome ordering more useful than passive sensing data. | The official repository has no LICENSE file for the dataset and links only to mutable Google Drive files, so terms and immutable release identity cannot be frozen. Parameters are mostly experiment-level sweeps, not adaptive per-state choices, and C-V2X vehicle radios are outside the homogeneous constrained-MCU scope. | Closest observed action trace, but fail source binding and scope; do not download. |
| EXpLoRa | Zenodo DOI `10.5281/zenodo.3708457` is CC BY 4.0 and provides one small immutable CSV. The record describes a NITOS campaign with LoRa modes and three power levels. | The actual file has only 7,431 sequential ten-packet aggregate rows (74,310 packets), not packet-level simultaneous-node traffic. Stable node IDs are 52--57; channel is absent, payload length is always 8, and no topology, action propensity, latency, retry, listening, energy or downstream collaborative task is present. | Useful static link characterization only; fail native causal collaboration admission. |
| InSecTT TDMA interference | Zenodo DOI `10.5281/zenodo.6306288` provides a 6,887,750-byte immutable archive. Its embedded README is CC BY 4.0, and the real setup uses nRF52840 sniffer nodes with a 100-ms/100-slot TDMA superframe. | The five scenarios contain only one or two fixed-slot sniffers. Their 11 CSV files record per-slot RSSI matrices under externally chosen BLE/artificial-interference scenarios; they contain no node policy action, action propensity, alternate outcome, packet delivery/latency/retry ledger or downstream collaborative task. | Retain only as real interference-pattern/model-validation data; fail native causal-action admission. |
| Industrial Wi-SUN traces | The paper reports a real 11-node single-hop warehouse deployment over 99 usable days. Each minute a node samples once, then sends the same payload with FSK, OQPSK and OFDM in each of three cycles; the release records RSSI, CCA and CCA retries. | The PHY packets are sequential, 50 ms apart, and all three modes are always executed in fixed protocol order, so they are near-paired measurements rather than randomized same-state actions. The GitHub repository has no README/LICENSE and reports `license=null`; packet energy, complete latency/listening, action propensity and a collaborative task are absent. | `NO_WISUN_SOURCE_BOUND_CAUSAL_ACTION_SUPPORT`; no download or experiment. |
| FIT IoT-LAB radio characterization | The official tool can schedule a real node over explicit channel and transmit-power lists and records every sent/received packet number, RSSI and LQI in per-configuration JSON logs. This is the cleanest identified way to create action-before-outcome radio data. | It is a data-collection service, not a frozen public outcome dataset. Producing the required rows needs an account, reservation and new remote-hardware execution; the standard sweep has no downstream collaborative task or adaptive action propensity. | Retain as a future post-algorithm acquisition option; do not reserve nodes or treat tool documentation as data. |
| FIT IoT-LAB Duocast | Zenodo DOI `10.5281/zenodo.5341805` is an open CC BY 4.0, 232,662,863-byte OpenWSN release with packet transmissions/receptions, retries, CCA, schedule changes and RPL changes from real M3 motes. The experiment plan compares unicast and duocast on the same reserved topology. | Unicast and duocast are run as successive 60-minute whole-protocol variants. Parent selection is the fixed RPL/lowest-rank algorithm; nodes do not choose among logged alternatives from a legal state, and no propensity or same-state counterfactual is present. | Strong protocol-reproduction source, but not a native adaptive AutoRole action dataset; no archive download. |
| FIT IoT-LAB randomized CSMA configurations | Frozen commit `4ba8e89e...` publishes six roughly 20-hour M3 runs. Eight nodes independently change four CSMA parameters every 100 seconds and send one packet per second to a sink. Run 1 contains 5,759 configuration events, 559,382 source sends and 331,035 sink receptions; hundreds of node-specific configurations recur across all six runs. | The raw logs predate the published experiment firmware, whose ranges do not match the rows and whose `DEBUG=0` could not emit the 1,125,369 observed `csma ok` lines. The paper calls the topology single-hop, while a conservative raw join finds multiple transmitters on 72.56% of 171,752 matched deliveries. No exact executed-code/propensity receipt, pre-action parent snapshot, failed-packet cost ledger, explicit data notice, or complete resource/collaboration fields exists. | Closest public native-action trace found, but fail executed-source identity, propensity, route semantics and complete-accounting gates; do not train or create a namespace. |
| FIT IoT-LAB application traces | The CC BY releases contain real multi-node broadcast/RPL traces for five fixed application traffic patterns, with transmit/receive timestamps, message IDs, delay and success. | Periodic, event and hybrid traffic modes are application-wide generators fixed before a run. They are not per-node resource actions chosen from legal state, and the source provides no alternative action outcome for a policy. | Reproducible workload evidence only; fail causal-action admission. |
| DISC-C sparse ISAC | Zenodo DOI `10.5281/zenodo.21216512` documents repeated 8.7-second real 60-GHz CIR measurements under three traffic patterns and `M={4,8,16,32,64}` sparse packet budgets, with packet timestamps and activity labels. | The record's dataset license field is blank, the archive is 34.7 GB, and the sparse runs use one sensing device/one subject rather than multiple constrained actors. Different runs are not same-state adaptive counterfactuals. | Interesting sparse-sensing benchmark, but fail license, scope and causal-action admission; no download. |
| Columbia E-CSMA | CRAWDAD/IMPACT describe real TinyOS/Mica2 packet-transmission traces from an enhanced-CSMA testbed and bind the historical dataset DOI. | Current access moved behind a free IEEE DataPort account and the accessible metadata do not expose a frozen license/schema. The trace records one protocol execution rather than alternate actions from the same legal state, and no collaborative sensing task is joined. | Historical MAC evidence only; no account request or experiment. |
| WUSTL ART | The official page publishes small CSV/SQLite traces from a 28-node indoor testbed. Rows identify successful transmissions by round, source, destination and sequence with RSSI/LQI, and the high-contention study includes no-topology, ART, ART-without-gradient and PCBL whole-run outputs. | The release omits the per-link transmit-power action, failed attempts, ACK/retry/work ledger and downstream task. Protocol variants are separate runs, not same-state alternatives. The page states no dataset license and its current TLS certificate does not verify normally. | Direct prior art and protocol-result evidence only; `NO_WUSTL_ART_NATIVE_CAUSAL_ACTION_TASK`. |
| Smart-home cyber-physical anomaly record | The Cardiff Figshare record is CC BY 4.0 and describes a real smart-home capture with physical sensors, IoT traffic and anomaly labels. | The public Figshare API currently returns an empty file roster. Even if restored, user/adversary commands are exogenous scenario labels, not homogeneous sensor-node actions with matched alternative consequences. | No source bytes and wrong action ownership; do not use. |

## Why these candidates do not clear the information gate

GreenOrbs and CitySee answer “what happened under one deployed protocol.” That is enough to study
failure patterns, routing load, or protocol history, but not enough to identify what would have
happened had the same node taken another action from the same legal information state. Treating a
different day or a different experiment-wide configuration as that counterfactual would mix the
action with time, environment and network state.

D-Cube solves a different problem: it can execute a complete protocol on real nodes and score the
result. That makes it a credible later evaluation substrate once a software hypothesis exists. Its
public output cannot train or falsify a decentralized action rule because the required per-node
pre-action state, chosen action, packet-level outcome and alternate-action support are not released.

SEE-V2X has the strongest action-before-outcome structure in this set, but using it now would require
guessing dataset rights, inventing an immutable source receipt and moving the scientific claim to
vehicle sidelink scheduling. Those are three separate scope changes, not a clean AutoRole next step.

EXpLoRa was inspected directly because its archive is only 787,928 bytes and clearly licensed. The
file SHA-256 is `7907671ccff18351ce489e83d0a78bc88aac66fe36b3efe6c62e67232d007cc9`.
The record-level description is broader than the released table: the table has no channel column,
one fixed payload length and a time-ordered sweep of node/configuration batches. Four gaps longer
than 300 seconds divide the campaign, but they do not create six train and four sealed cases or
same-state alternatives. Summing independent sequential measurements into a simultaneous fleet
allocation would invent collision and resource consequences.

InSecTT was also small enough for a no-retention stream audit. The official v1.0.0 ZIP is
`6,887,750` bytes with SHA-256
`b0c4c447ca20c27f35d1d849dac6f3285e22bcac4c806a914c52c1da527ad5aa`; the embedded README SHA-256
is `37e5725455b7a3efe34f52fcf95a8e68419d1c430805b42edf3b94c2f25200be` and states CC BY 4.0.
The archive contains five scenarios, 11 sniffer CSVs, 7,028 superframe rows and 100 RSSI slots per
row. Only two sniffer IDs occur, assigned fixed slots 1 and 3. The scenarios change BLE version,
channel set or artificial-interferer timing outside the logged node decision loop. Treating those
scenario labels as adaptive node actions would confuse an experiment-wide setup with a causal
policy decision. The measurements can validate interference detection or a synthetic channel
model, but they cannot identify an AutoRole action or its counterfactual task/resource consequence.

The industrial Wi-SUN paper provides unusually useful protocol detail, but it does not close the
causal gap. In every 60-second period, a node samples its sensors once and then runs three transmit
cycles. Each cycle sends FSK, OQPSK and OFDM packets sequentially, with 50 ms between packets and
100/200 ms between cycles. The payload is therefore matched, but radio state, interference and CCA
can change within the sequence. Because all three modes were always sent, a policy that sends only
one mode would also change the radio workload and potentially the subsequent channel state; that
counterfactual was not randomized or replayed. The deployment is also a single-hop star, so it does
not expose peer collaboration, relay or role differentiation.

Source binding fails independently of that scientific limitation. The frozen GitHub commit is
`66c350d88d28fa39516fbc90722bdd3d9930d991` with tree
`1ba7738f3b65c8b7927c492edee06a98acabf3db`. Its 11 CSVs and eight notebooks have no README or
LICENSE, and the GitHub API reports `license=null`. The journal article itself is CC BY 4.0, but
that does not establish permission for the separately hosted dataset/database. No CSV was
downloaded or retained. Explicit dataset terms from the owner would remove the legal/source
identity blocker, but the trace would still remain only a bounded modulation-diversity or channel-
model diagnostic rather than a native AutoRole causal-action source.

## Why the randomized CSMA trace still stops before a headroom run

The AINA 2025 FIT IoT-LAB repository is materially closer to the required task than a fixed link
sweep. Its eight M3 senders own a persistent four-parameter CSMA action. In the first raw run, each
node changes configuration 719 or 720 times at approximately 100-second intervals; the 71,967-second
stream has 559,382 send events, 331,035 sink receptions and 1,125,369 successful per-hop CSMA events.
Across the six processed releases, each node has 354--605 exact configurations present in every run,
and same-node/same-configuration mean outcomes vary substantially across runs. This establishes real
actor/action/outcome diversity rather than a passive sensor matrix.

The source nevertheless fails identification before an AutoRole experiment. The frozen sender code
defines ranges `0..7`, `min..8`, `0..5` and `0..7`, while the released rows contain `3..8`, `3..10`,
`1..8` and `1..7`. The source comments describe the latter ranges, but comments are not the executed
firmware receipt. Because the logged pseudorandom action schedule has no propensity column, this
mismatch prevents an exact behavior probability from being derived. The six runs repeat nearly the
same node-specific action support, so simply treating neighboring epochs as counterfactuals would
also mix action with changing interference and routing state.

Git history makes this a confirmed provenance gap rather than a speculative version mismatch. The
run-1 LFS object first appears at commit `3d117c08023d8664f3ccebe3c0cc14d9067ec3f8`
on 2024-12-19 and remains byte-identical through the audited commit. The experiment sender and CSMA
files first appear later, as newly added files in commit
`40e79a6f38fb6af128c3e8f8b33f4e3b78d5109f` on 2025-02-04; no earlier firmware path exists in the
repository trees. The published `csma.c` fixes `DEBUG=0`, so its `PRINTF`-guarded `csma ok` statement
could not have generated the `1,125,369` such rows in run 1. The root GPL-2.0 text was added later
still, on 2026-03-04, without a data-file notice. The exact executed binary/source and its action
probabilities are therefore not recoverable from the repository history.

The associated paper calls the deployment a single-hop cellular topology, but the raw rows do not
support that simplification. A conservative three-second join of source sends, sink receipts and
intervening `csma ok` rows matches 171,752 delivered packets; 124,620 (`72.56%`) contain more than
one distinct transmitting node. Common ordered paths include `m3-150 -> m3-153 -> m3-123` and
`m3-166 -> m3-159 -> m3-153 -> m3-123`. The downstream log therefore contains successful multi-hop
forwarding behavior but no pre-action RPL parent/topology snapshot. A node's CSMA configuration
affects both its own packet and forwarded packets, so replacing the unknown graph with a star would
change the task.

The entire run contains no explicit failure-like MAC row. The released preprocessor marks missing
sink delivery as zero and stores `1 / successful_transmission_count`, which is useful as the
paper's retrospective PRR proxy but does not recover the retries, collisions, listening or work of
failed packets. Native sensing energy and controller compute are absent, and independent random
configurations provide no paid collaboration message to ablate. Finally, the repository root GPL
text contains no notice explicitly placing the data under that license. Any one of these gaps is
sufficient to stop a source-bound headroom run. The exact machine-readable audit is
`outputs/exploratory/fit_iotlab_csma_randomized_source_readiness_v1.json`.

The later `Wireless-Link-Quality-Prediction` repository does not repair this branch. It retains the
same AINA code mismatch and adds a different 24-node broadcast/PDR forecasting dataset. Those rows
are useful link-dynamics evidence but have a fixed application action, so they are not a native
resource-control or collaboration task.

## Terminal decision

`NO_SOURCE_BOUND_NATIVE_CAUSAL_ACTION_TASK_AFTER_RANDOMIZED_CSMA_AUDIT`

This decision stops a new experiment; it does not stop the project. It also does not say the four
systems are poor datasets or platforms. It says their currently public evidence cannot support the
specific causal, decentralized, homogeneous-MCU claim required here.

The PPK2 remains disconnected. No one-board or multi-board campaign is authorized. D-Cube should be
revisited only after a software candidate has independently passed its information and resource
gates; then it can be considered as a whole-protocol real-node benchmark rather than as training
data.

## Machine-checkable re-entry artifact

The follow-up adds:

- `configs/evidence/native_causal_multinode_source.schema.json`, which defines the full source,
  actor, split, action, outcome, resource and authorization surface;
- `src/autorole/data/native_causal_source_spec.py`, which computes fail-closed source and learner
  admission without a new dependency; and
- `scripts/validate_native_causal_source_spec.py`, a read-only validator for a future candidate.

The source gate requires at least six train cases and four sealed cases. A learner remains closed
until a same-information teacher improves the strongest static/legal envelope by at least 15%, wins
at least 5/6 paired train cases, is non-inferior on all declared resource axes, and loses at least
10% of its gain under a matched collaboration intervention. Hardware is deliberately fixed to
false in this schema stage.

## Primary records checked

- GreenOrbs measurement paper:
  https://tns.thss.tsinghua.edu.cn/~jiliang/publications/INFOCOM2011_GreenOrbs.pdf
- CitySee deployment paper:
  https://www.cs.iit.edu/~xli/paper/Conf/citysee-info12.pdf
- D-Cube official overview and suites:
  https://iti-testbed.tugraz.at/
  https://iti-testbed.tugraz.at/wiki/index.php/Overview_of_Available_Suites
- D-Cube official software and license:
  https://github.com/TuGraz-ITI/D-Cube-Benchmark
- SEE-V2X official repository and project page:
  https://github.com/UCR-CISL/SEE-V2X/
  https://cisl.ucr.edu/SEE-V2X/
- EXpLoRa official Zenodo record:
  https://doi.org/10.5281/zenodo.3708457
- InSecTT TDMA interference official Zenodo record and frozen repository tag:
  https://doi.org/10.5281/zenodo.6306288
  https://github.com/juliankaroliny/InSecTT_TDMA_Interference_Dataset/tree/v1.0.0
- Industrial Wi-SUN article and official data repository:
  https://doi.org/10.3390/data5030064
  https://github.com/wine-uoc/wisun_traces/tree/66c350d88d28fa39516fbc90722bdd3d9930d991
- FIT IoT-LAB official radio-characterization documentation and implementation:
  https://www.iot-lab.info/docs/tools/radio-characterization/
  https://github.com/iot-lab/iot-lab-radio
- FIT IoT-LAB Duocast dataset, paper artifacts and experiment plan:
  https://doi.org/10.5281/zenodo.5341805
  https://doi.org/10.5281/zenodo.5499988
  https://doi.org/10.1145/3479239.3485696
- FIT IoT-LAB randomized CSMA configuration repository at the audited commit:
  https://github.com/SamirSim/AINA-2025-Config-Pred/tree/4ba8e89eb58be57200d585044d86955d19dbfa23
- AINA paper open copy and DOI:
  https://publis.icube.unistra.fr/docs/18573/islandora_174056.pdf
  https://doi.org/10.1007/978-3-031-87766-7_38
- Later fixed-action link-quality repository checked as a possible provenance repair:
  https://github.com/SamirSim/Wireless-Link-Quality-Prediction
- FIT IoT-LAB reproducible fixed-application trace paper and Lighting release:
  https://doi.org/10.1145/3479242.3487321
  https://doi.org/10.5281/zenodo.7348231
- DISC-C official Zenodo record:
  https://doi.org/10.5281/zenodo.21216512
- Columbia E-CSMA archive metadata:
  https://crawdad.org/columbia/ecsma/20061117/
  https://www.impactcybertrust.org/dataset_view?idDataset=960
- Cardiff smart-home cyber-physical dataset record:
  https://doi.org/10.17035/d.2023.0259651425

## RL-ASL: useful receiver-control prior art, not a new source or AutoRole route

The closest recent method-level match is RL-ASL (IEEE TMC 2026, DOI
`10.1109/TMC.2026.3688437`). It makes a legal local decision at each scheduled TSCH receive slot:
listen or skip. The receiver uses only its ASN and histories derived from prior child receptions.
Training is offline in Cooja on four synthetic periodic/jittered traffic patterns; deployment uses
a frozen `640 x 2` Q-table. The paper reports three one-hour repetitions on a five-node topology
and a larger FIT IoT-LAB star/mesh, with power inferred from Energest duty cycles and M3 datasheet
currents rather than a physical current instrument.

The public BSD-3-Clause Contiki-NG fork is useful implementation evidence, but it is not a real
action dataset. It contains the Cooja scenarios and a pretrained table, not the raw FIT IoT-LAB
rows. Its README points to a separate `contiki-ng-sage-4.4` repository for testbed firmware; the
advertised `fit-iot-lab` and `develop` branch tips currently contain no RL-ASL paths or testbed
result files. Static inspection also sharpens the deployment boundary:

- `498/640` released Q-table rows are all zero, and action ties select `SKIP_RX`; reachable-state
  coverage is therefore required before treating unseen-topology behavior as safe.
- Runtime is not only a table lookup. State construction scans neighbors and calls `sqrtf`,
  `fmodf` and `expf`; those costs must be charged in an MCU comparison.
- A skipped slot has no observed packet outcome, so its training reward is generated by the
  inter-arrival probability model. The result is a learned timing heuristic, not logged
  counterfactual supervision from real traffic.
- The public handshake implementation is triggered by parent updates. The released code does not
  establish a separately charged handshake before every receive-slot action.

Decision: `NO_NEW_AUTOROLE_ROUTE_FROM_RL_ASL_PRIOR_ART`. Receiver slot skipping is valid adaptive
radio control, but it is already published prior art and overlaps AutoRole's closed local-trigger,
sleep/radio, timing-predictor and slow-mode branches. Reimplementing it would not create a new
autonomous-role contribution, and its synthetic traffic cannot repair the missing native task.
Retain RL-ASL, PRIL-M and Orchestra as mandatory controls if a future source supplies a genuine
scheduled-receiver task. Do not create a learner/namespace, reserve IoT-LAB time or start hardware
from this audit. Raw audit: `outputs/exploratory/rl_asl_receiver_listening_prior_art_audit_v1.json`.

Primary sources:

- Paper preprint and DOI: https://arxiv.org/abs/2604.07533 and
  https://doi.org/10.1109/TMC.2026.3688437
- Public Contiki-NG implementation: https://github.com/fdojurado/contiki-ng-rl-asl
- Advertised FIT IoT-LAB fork: https://github.com/fdojurado/contiki-ng-sage-4.4

## Post-RL-ASL TSCH/RPL source screen

A follow-up Zenodo/API screen checked the most relevant public TSCH and MAC artifacts rather than
opening a new simulator route:

- `10.5281/zenodo.7468518` is a clean CC BY 4.0, 15-node, five-day real 6TiSCH trace. Every node
  runs the same fixed Contiki-NG protocol and sends one 10-byte UDP packet every 10 seconds plus
  jitter. RSSI/LQI/ASN/channel logs characterize the executed network; they do not contain a
  randomized node action or outcomes for an alternative action.
- `10.5281/zenodo.228613` is a small CC BY 4.0 real w-iLab.2 dataset. Its 30 RM090 senders vary
  experiment-wide density, packet interval and USRP interference. The released rows are
  network-level 5--60-second aggregates with no node identity, action propensity or per-node work.
  The `780,690`-byte archive was inspected without retention; SHA-256 is
  `20863a2a9c16bf95ef779119d5f3374380c12d333e99e03131e460c1b4fbe50c`.
- TOMO (`10.5281/zenodo.21722542`) and PRIMO (`10.5281/zenodo.21760052`) have unusually complete
  routing/control/energy accounting, but they are Cooja campaigns comparing fixed full objective
  functions across paired synthetic mobility trajectories. They are useful reproducibility
  references, not a native real sensing/action task or per-state counterfactual source.
- The I4 packet reception trace (`10.5281/zenodo.582285`) fixes nine Tmote Sky nodes in continuous
  receive mode for 24 hours. It has real link outcomes but no receiver action.

Decision: `NO_ELIGIBLE_NATIVE_CAUSAL_TASK_AFTER_RL_ASL_TSCH_SCREEN`. Keep the real 6TiSCH/MAC
records as possible traffic/channel validation assets and the simulator campaigns as routing
baselines. None authorizes an AutoRole learner, source experiment, remote testbed or hardware.
Raw screen: `outputs/exploratory/post_rl_asl_tsch_source_screen_v1.json`.

## WiSHFUL/SODA native-action follow-up

The next official-source audit separated three superficially similar cases that are not equivalent
for AutoRole:

- SODA (`10.5281/zenodo.3472626`) is a clean CC BY 4.0 6TiSCH release with 54 real-testbed logs.
  Its 373,690 commands, 387,659 packet-sent rows, 375,383 packet-received rows and 663,521 radio
  duty-cycle rows are useful protocol evidence.  However, "Open Data Action" is the name of the
  publishing initiative: the packet schedule and network formation are external commands applied
  to fixed OpenWSN firmware.  All 1,620 transmit-power commands use power zero.  The source nodes do
  not choose an online action from their local state.
- The CC BY 4.0 FED4FIRE 6LoWPAN PCAP release (`10.5281/zenodo.4084678`) similarly varies fixed
  TSCH/CSMA scenarios, root placement and offered traffic.  It supplies real packet captures, not
  state/action/outcome rows from a native node policy.
- The WiSHFUL examples repository is closer.  Its WMP and REACT examples really apply a contention
  window computed from prior local wireless counters.  The released WMP measurements contain
  1,801 rows and 25 observed contention-window values; six REACT files contain 4,076 rows and 118
  values from 2 through 131.  This is genuine adaptive radio control rather than a passive trace.
  It still fails the source Gate: the repository exposes no license, only one deterministic policy
  is observed, action propensities and matched alternative actions are absent, the resource ledger
  is incomplete, and the ALIX/ath9k Wi-Fi task is neither a homogeneous sensor-MCU task nor a
  collaborative sensing objective.  The WMP source also retains unresolved merge-conflict markers,
  so the public result bytes are not joined to an unambiguous executable implementation.

The adjacent 5.7 GB two-client WLAN telemetry release and ChirpBox LoRa record were rejected at
metadata level.  The former iterates experiment-wide AP configurations; the latter schedules fixed
round-robin PHY probes.  Neither is a node-owned online action task, so downloading their large
payloads would add no information to the Gate.

Decision: `NO_ELIGIBLE_NATIVE_CAUSAL_TASK_AFTER_WISHFUL_SODA_AUDIT`.  Retain SODA/FED4FIRE as real
traffic baselines and WiSHFUL as a strong adaptive-MAC reference, but do not train an AutoRole
learner from these rows or start hardware.  Raw evidence:
`outputs/exploratory/wishful_soda_native_action_source_audit_v1.json`.

Primary sources:

- https://zenodo.org/records/3472626
- https://zenodo.org/records/4084678
- https://github.com/wishful-project/examples
- https://zenodo.org/records/20706738
- https://zenodo.org/records/5594944

## Robot-swarm specialization and hierarchy source screen

The next screen moved from passive sensor-network traces to robot swarms because these systems
directly exercise autonomous differentiation.  The result is important for novelty but does not
open a new AutoRole dataset:

- The 2015 task-specialization study is direct prior art for dynamic division of labor.  In its
  simulated four-robot foraging task, `13/22` evolutionary runs ended with a majority of items
  handled through task partitioning; the authors explicitly report that robots dynamically changed
  between dropper and collector behavior as the shared cache changed.  Its CC0 release is only
  `491,692` bytes and was fully inspected without repository retention.  The four archives contain
  fixed-mixture fitness tables, generation/run aggregates, one four-robot x-coordinate trajectory
  and run-level partition/speed/fitness tables.  They do not contain per-step local observations,
  actions and resource costs.
- SoNS is stronger direct systems prior art.  Its CC0 Dryad release covers real heterogeneous
  aerial-ground robot trials and ARGoS simulations up to 250 robots, including dynamic hierarchy,
  collective sensing/actuation, splitting/merging and fault tolerance.  The public per-robot CSV
  schema records external pose, self-recorded target pose, target-graph node, brain ID, optional
  parent ID and later actuation error.  It does not record the local sensory/message state that
  caused a graph or goal decision, randomized alternatives, behavior propensity, or complete
  radio/compute/energy work.  The full dataset is `154,765,073,330` bytes, so only its publisher
  metadata and `8,396`-byte README schema were inspected; no mission archive was downloaded.
- SonoRo is a real acoustic swarm platform, but its CC BY 4.0 release contains 52 MP4 files and 34
  PNG files (`4,446,139,501` bytes total), not machine-readable per-robot acoustic observations,
  commands, messages and resource rows.  DS1 contains 1,385 whole-controller real-robot scores plus
  1,380 pseudo-reality scores per controller, not a sequential node action trace.

Decision: `NO_ELIGIBLE_NATIVE_CAUSAL_TASK_AFTER_ROBOT_SWARM_SPECIALIZATION_AUDIT`.  These records
must be retained as direct prior art, especially SoNS.  AutoRole cannot claim generic autonomous
role differentiation or dynamic hierarchy as novel.  The defensible claim surface remains narrower:
a homogeneous constrained-MCU swarm with shared local integer parameters, legal causal information,
matched collaboration interventions and explicit sensing/compute/communication/latency/energy
consequences.  No learner, simulator experiment, large download or hardware action is authorized.
Raw audit:
`outputs/exploratory/robot_swarm_specialization_native_source_audit_v1.json`.

Primary sources:

- https://datadryad.org/dataset/doi%3A10.5061%2Fdryad.7pn80
- https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1004273
- https://datadryad.org/dataset/doi%3A10.5061%2Fdryad.xpnvx0knc
- https://zenodo.org/records/10038653
- https://doi.org/10.1126/scirobotics.adl5161
- https://zenodo.org/records/17664282
- https://zenodo.org/records/6501500

## Robot message/action follow-up

Three additional releases were checked because they expose either actual inter-robot messages or an
explicit action column:

- The CC0 Secure and Secret Cooperation dataset preserves one ROS bag per real experiment and says
  that every robot message was recorded.  Its version contains `93,840,314,275` bytes, including an
  `89,734,653,158`-byte real-robot archive.  Simulation JSONs expose per-step Merkle leaves,
  senders, neighbors and ranges.  This is strong direct prior art for secure sequential cooperation,
  but all runs execute one Merkle-proof controller; there is no alternative-action/propensity
  support or complete sensing/radio/compute/latency/energy ledger.  The schema failure is already
  decisive, so no ROS bag was downloaded.
- DaRUS DOI `10.18419/DARUS-6135` is a CC BY 4.0 simulation release whose rows explicitly contain
  robot displacement actions, previous actions and geometric context.  A bounded 2,048-byte HTTP
  range preview confirmed the publisher schema.  The labels are fixed leader/follower roles or
  injected anomalous behaviors; the task is retrospective anomaly detection, not a native online
  resource decision with alternate outcomes.
- The CC BY 4.0 Kilobot localization supplement is a `27,977`-byte fixed software release.  Its ZIP
  passes and contains ARGoS configuration, C source, deployable HEX and a README, but no outcome
  dataset.

Decision: `NO_ELIGIBLE_NATIVE_CAUSAL_TASK_AFTER_ROBOT_MESSAGE_ACTION_AUDIT`.  Message-complete
logging and an action column are individually useful but still insufficient without a source-native
choice, legal alternatives and task/resource consequences.  Raw audit:
`outputs/exploratory/robot_swarm_message_action_source_audit_v1.json`.

Primary sources:

- https://datadryad.org/dataset/doi%3A10.5061%2Fdryad.3j9kd51j8
- https://doi.org/10.1126/scirobotics.abf1538
- https://doi.org/10.18419/DARUS-6135
- https://zenodo.org/records/14599973

## LoRa dynamic SF/channel follow-up

Zenodo record `17340086` is the closest small public radio-action artifact found in this pass.  It
is CC BY 4.0 and contains real TTGO LoRa32/SX127x measurements in which the sender changes channel,
spreading factor, bandwidth, transmit power and payload length.  The exact 2,108,304-byte ZIP has
SHA-256 `c4915698ce17dfc172ae6b09467626ec5e7e0452accc19e40cec0e99141a0c27`
and passes CRC validation.

The downloadable bytes do not support the current task.  The archive contains nine Arduino
sources, 89 text files and eight spreadsheets, but no Python simulation or analysis file despite
the record description.  Its rows are fixed sender/receiver sweeps or random/cyclic configuration
sequences, not a joined multi-node chronology with local observations, concurrent peer actions,
propensity/exact counterfactual support, a native collaboration intervention and full work.

Decision: `NO_ELIGIBLE_NATIVE_CAUSAL_TASK_AFTER_LORA_DYNAMIC_SF_CHANNEL_AUDIT`.  The exact rejected
candidate is machine-checked through
`configs/evidence/lora_dynamic_sf_channel_zenodo_17340086_source_candidate_v1.json`; raw source
inventory and boundary are in
`outputs/exploratory/lora_dynamic_sf_channel_source_audit_v1.json`.  The archive remained temporary
and was not copied into the project.

Primary sources:

- https://zenodo.org/records/17340086
- https://doi.org/10.3390/electronics14173341
