# CTDE, staged training, and first MARL closure

The current implemented research path is a shared recurrent local actor, a training-only
permutation-invariant feed-forward centralized critic, and gate-only PPO. It is **MAPPO-like**, not
canonical RMAPPO: the critic is not recurrent and PPO currently changes the five resource gates
while the supervised task/message content model stays frozen. MATD3 is a possible
continuous-action comparator; IPPO and VDN/QMIX with legacy discrete roles are required ablations.
ROMA-style specialization regularizers and targeted attention enter only after the simpler actor
establishes a Pareto gain.

This ordering follows the shared-policy and recurrent MAPPO baseline described by the
[MAPPO paper](https://arxiv.org/abs/2103.01955) and its
[official implementation](https://github.com/marlbenchmark/on-policy). ROMA motivates dynamic,
identifiable role embeddings, but its complete discrete-action method is not copied into this
continuous MCU setting; see the [ROMA paper](https://proceedings.mlr.press/v119/wang20f.html).
RODE supplies a useful low-frequency discrete-role baseline, while LDSA motivates an explicit
switching penalty. ATOC and DCC motivate event/importance-triggered communication, but their
group BiLSTM or per-neighbor counterfactual evaluation is too expensive to assume on the MCU;
DCC-style relevance can instead supervise a small trigger offline. See
[RODE](https://arxiv.org/abs/2010.01523),
[LDSA](https://proceedings.neurips.cc/paper_files/paper/2022/file/0b4145b562cc22fb7fa50a2cd17c191d-Paper-Conference.pdf),
[ATOC](https://arxiv.org/abs/1805.07733), and [DCC](https://arxiv.org/abs/2109.05413).
ETCNet formulates event-triggered transmission under a bandwidth constraint, IMAC jointly learns
message content and scheduling under an information bottleneck, and SchedNet treats access to a
shared medium as a learned scheduling problem. They justify measuring event triggers against a
rate-matched periodic baseline, not assuming that event-driven updates are always cheaper. See
[ETCNet](https://arxiv.org/abs/2010.04978),
[IMAC](https://proceedings.mlr.press/v119/wang20i.html), and
[SchedNet](https://openreview.net/forum?id=SJxu5iR9KQ).

## Supervised checkpoint DAG

The real-data warm-start path is a strict chain:

```text
teacher -> student -> autorole -> qat
global     local +     enable      firmware-exact
inputs     distill     gate loss   Q0.7 forward
```

- Teacher sees the complete node tensor.
- Student freezes and queries the teacher, uses the real directed neighbor graph, and exposes the
  continuous latent without applying a resource-gate objective yet.
- AutoRole strict-loads the student and enables the continuous action budget.
- QAT strict-loads AutoRole and switches the same actor to the firmware-aligned Q7 forward path.

The resolver forces teacher/student/AutoRole to float even when a deployment-facing entry config
already declares QAT. Only the final stage may bind the Q7 sensor-input contract. Every trainable
stage may use `best_val`: each epoch evaluates validation only, the earliest best state is restored,
and test is not evaluated until after the checkpoint is frozen. The official pipeline defaults QAT
to this protocol but keeps upstream parents at `final`; upstream `best_val` is an explicit
architecture-dependent search choice because downstream QAT validation shows that it can help or
hurt. One-off training retains both explicit choices.

Every checkpoint records stage, task, seed, processed-data hash, complete train-split hash,
cross-stage config-chain hash, parent path/hash, and its own config hash. Wrong stage, task, seed,
data, split, configuration, or state shape fails closed. Only different task/seed chains may run
in parallel; stages inside one chain cannot. Evaluation additionally records
`causal_recurrent_evaluation_v2`, uses one contiguous causal window, and binds its own SHA-256 plus
the evaluated checkpoint SHA-256 in the run manifest. Older isolated-timestamp recurrent metrics
are invalid even when their checkpoint itself is valid.

Inspect the generated commands without writing data or runs:

```bash
uv run python scripts/run_official_pipeline.py --dry-run --skip-preprocess \
  --tasks lwsndr_event_detection --seeds 7 --device cpu
```

Run a short real-data chain after preprocessing:

```bash
uv run python scripts/run_official_pipeline.py \
  --tasks lwsndr_event_detection --seeds 7 --epochs 4 \
  --stage-epochs qat=24 --upstream-checkpoint-selection best_val \
  --qat-checkpoint-selection best_val --max-steps 32 \
  --device cpu --parallel-gpus 1
```

`--epochs` is the fallback for every stage; repeatable `--stage-epochs STAGE=N` overrides only the
named stage. Indoor Fire PM currently uses 4/4/4 float-stage epochs plus a 24-epoch QAT upper bound
with validation selection. Selected epochs range from 0 to 23; three cap-hitting runs received a
separately reported 48-epoch sensitivity check. The comparable result keeps the common 24-epoch
cap rather than claiming the last epoch is best. Budgets and checkpoint-selection metadata remain
experiment inputs recorded in lineage, not universal constants.

When no task filter is supplied, a missing manual-only external dataset is reported and skipped so
Intel/LWSNDR work can continue. Explicitly requesting that missing task fails instead of silently
changing the requested experiment.

## Current CTDE information boundary

The deployable actor signature contains only local sensor values/masks, recurrent state and the
allowed-neighbor mailbox. The generic centralized critic receives the training batch of node
sensors/masks and optionally critic-only global features; it reduces a variable node set with
masked mean/max pooling. In real replay, `critic_mode=rmappo` uses that feed-forward team-value
critic and computes GAE from the team-mean reward; its resulting advantage is broadcast to the
shared local actors. `critic_mode=ippo` uses a shared per-node critic with only local sensor/mask
input and computes per-node GAE from each node's realized reward. IPPO shares parameters rather
than creating one network per node. The actor remains shared and local in both cases. The
centralized teacher is another training-only module and is not an actor input.

Consequently, a global event label, clean target, topology statistic or fault state may supervise
the teacher/critic, but cannot be passed to a deployed role-update trigger. If a global event score
is later used as an oracle, its student trigger must be distilled to local inputs and evaluated
separately; no such global-score trigger is present in the current sweep.

## Minimal recurrent MAPPO smoke

`train_rmappo_smoke.py` exercises the actual shared `AutoRoleCell`, its recurrent state and all
five continuous gates. Each local actor sees a noisy local signal; only the DeepSets-style critic
sees the clean global target. A host-only Beta distribution makes the gates stochastic during PPO
training. Execution can use its mean and does not add a distribution object to firmware.

```bash
uv run python scripts/train_rmappo_smoke.py --dry-run
uv run python scripts/train_rmappo_smoke.py --seeds 7 13 23 --device cpu
```

On 2026-07-31, 128 updates produced deterministic evaluation returns
`0.8462/0.8443/0.7967` for seeds `7/13/23`, from `0.7136/0.7263/0.7138`. The fixed 0.5-gate
baseline is `0.75`; all three runs passed it. This proves that rollout, GAE, clipped PPO, shared
recurrent actor, continuous role distribution and centralized critic optimize together. It is a
toy algorithm acceptance test, not sensor-task evidence and not a MAPPO-vs-other-algorithm result.

## Realized-energy contract

Energy-profile schema v2 separates five scheduled action terms from five realized event terms:
received messages, received payload elements, role updates, role-switch L1 distance and fault
recovery. Every term carries a source and evidence class, and the profile fixes a positive
normalization reference so adding a newly measured term does not silently rescale the existing
reward. The replay-PPO coefficient remains dimensionless and multiplies normalized realized
energy; it is not a supervised Stage-3 loss term.

The provisional node-0 profile measures compute, uses explicit proxies for sensing,
communication and outgoing message work, and leaves all newly introduced event weights at zero
with `unmeasured_disabled` provenance. Event counts still flow through simulation, training and
evaluation, including one-shot recovery, so later isolated PPK2 measurements can enable a term
without changing interfaces. Role update/switch reward regularizers remain separate algorithmic
penalties and must not be described as physical energy.

## Dynamic role-update ablation

### Fixed-period and event-trigger semantics

`RoleUpdateController` is a deterministic, per-node hold controller applied during evaluation:

| mode | implemented update condition after the forced initial update |
|---|---|
| every step | always accept the newly proposed gates |
| fixed-period | accept when the node-local role age reaches `interval=K` |
| event | accept a newly latched event after `min_hold`, or force an update at `max_hold` |
| hybrid | event, fixed-period or `max_hold`, whichever fires first |

An event score is the maximum of normalized sensor/mask change, recurrent-hidden change and
mailbox-validity change. A high threshold latches the event; the latch clears only below the lower
hysteresis threshold. `event_trigger_rate` counts only accepted event conditions, whereas
`role_update_rate` counts all applied updates, including episode initialization and `max_hold`.
Periodic updates and max-hold backstops are reported separately and are not relabelled as events.
Hybrid mode is implemented by the controller but is not part of the reported rate-matched run.

All currently implemented event scores are local to each node:

- `event_t*` means all available **local** sources, including validity/occupancy changes in the
  allowed-neighbor mailbox; it does not inspect message-content novelty. It is not a centralized
  or global event oracle.
- `event_local_t*` removes mailbox change and keeps local sensor/mask and hidden-state novelty.
- `event_value_t*` additionally removes mask-change handling, but still includes sensor-value and
  hidden-state novelty; the label must not be read as a pure raw-value trigger.

The controller still computes the recurrent policy and proposed gates every step, then chooses
whether to apply them. The current result therefore measures held-gate behavior and transition
frequency, not saved actor/trunk inference. Training rollouts can now apply the same local hold
controller. They retain the rewards from held steps but exclude their unused gate proposals from
the PPO likelihood and entropy objective, so the preceding accepted action receives the future
return rather than assigning likelihood to an action that was not executed. The trunk and trigger
inputs are still computed each step; this closes the stochastic-action contract, not actor compute
savings. Update and switch penalties remain normalized reward proxies, not measured energy.

### Paired and rate-matched comparison

The sweep enforces the same checkpoint, split, episode seeds, source windows, horizon, topology,
topology seed and cost model for every schedule. The exogenous data are paired, although mailbox
and scheduler state can correctly diverge after different actions. Evaluation applies deterministic
gate means, so a policy-action sampling stream does not confound the schedule comparison. Rate
matching uses the nearest fixed-period candidate by the **observed total `role_update_rate`**, not
nominal `1/K` and not `event_trigger_rate`. Forced episode-initial updates explain why fixed `K=7`
measured 0.1555 rather than exactly `1/7`.

The exploratory, `paper_eligible: false` artifact
`runs/fire_rl/_exploratory/pm_fold0_role_update_rate_matched.json` uses one
`rmappo_latent_d2`, cost-0.05, seed-23 policy on 24 paired 64-step Indoor Fire PM fold-0
validation episodes:

| schedule | update rate | AUPRC | reward with transition cost | resource utilization |
|---|---:|---:|---:|---:|
| every step | 1.0000 | 0.1992 | -0.7299 | 0.4966 |
| fixed K=6 | 0.1723 | 0.1649 | -0.7353 | 0.4953 |
| fixed K=7 | 0.1555 | 0.2182 | -0.7346 | 0.4923 |
| event, all local sources, threshold 0.25 | 0.1478 | 0.2256 | -0.7352 | 0.4948 |
| event, no mailbox, threshold 0.25 | 0.1517 | 0.2290 | -0.7352 | 0.4947 |

The no-mailbox event candidate was nearest to `K=7` with an absolute update-rate gap of 0.0038;
its AUPRC delta was +0.0108 and its reward-with-transition-cost delta was -0.0006. The all-source
candidate's corresponding gaps were 0.0077, +0.0075 and -0.0006. The combined sensor/mask source
was active far more often than hidden novelty; the current counters do not separate sensor-value
changes from mask changes inside that source. The value/hidden ablation mostly fell back to
`max_hold` and is not rate-matched to `K=7`.

These are aggregate validation metrics without confidence intervals, from a threshold evaluated
on the same fold and a trigger that was not trained. They establish a reproducible checkpoint-only
trade-off, not statistical superiority, energy savings or a paper-level causal conclusion. A fair
next comparison must choose thresholds without test leakage, lock them before held-out evaluation,
match actual update rate (and preferably its per-node distribution), retain paired windows, and
report paired uncertainty together with task coverage, realized bytes/cost and event delay.

### Train-time held-action acceptance probe

An eight-update, one-seed CUDA probe used the same PM checkpoint, source windows, topology,
provisional measured-compute profile and coefficient 1.0 for every schedule. Train/evaluation
window hashes were identical. The results are deliberately an implementation check, not a search:

| training/evaluation schedule | final update rate | final validation AUPRC | final mean energy proxy |
|---|---:|---:|---:|
| every step | 1.0000 | 0.6104 | 3.3718 uJ |
| periodic `K=4` | 0.2500 | 0.6586 | 3.3806 uJ |
| event, `min_hold=2`, `max_hold=8` | 0.2357 | 0.6338 | 3.3790 uJ |

All three eight-update policies ended below their own initial AUPRC, and their energy differences
are negligible at this scale. The useful result is narrower: periodic/event actions can now be
trained without putting held steps into the PPO ratio, and event-trigger rate changed with the
policy state. It does not show convergence, energy savings, learned trigger superiority or reduced
MCU compute. The retained report SHA-256 prefixes are `ca74fcbb`, `8c87ddc5` and `c2a02cf0`.

### Latent interventions as a causal gate

The intervention names have deliberately different semantics:

- `shuffle_latent` applies one fixed cyclic permutation across node latents while leaving each
  node's hidden state and frozen task/message content heads unchanged. It tests only whether the
  learned latent-to-gate assignment is node-specific.
- `neutral_gates` bypasses the latent/decoder result and applies exactly 0.5 to all five gates.
- `zero_latent` passes a zero vector through the learned decoder, so decoder bias can make it
  different from neutral gates.
- `freeze_latent` holds the first latent while recurrent state and content predictions continue.
- `all_off_gates` applies zero gates and is a liveness/extreme-resource control.

Across the five-seed Indoor Fire PM focus sweep in
`runs/fire_rl/_exploratory/pm_fold0_gate_ppo_focus.json`, mean reward change from
`shuffle_latent` was only about +0.000002/+0.000005 at resource coefficients 0.05/0.15, while
`neutral_gates` improved mean reward by about +0.0228/+0.0257. `all_off_gates` was strongly
harmful, which shows that activity is required but does not validate learned role specialization.
The current latent therefore fails the node-specific causal gate; it must not be described as a
proven dynamic role. Stronger paired per-step/per-episode shuffles, time shifts or wrong-episode
latents, with matched realized resource use, are required before expanding the role-conditioned
model.

## Temporal multi-task curriculum and CTDE hand-off

The runnable `pretrain_multitask.py` path is currently one joint exploratory stage, not evidence
that a multi-stage curriculum improves downstream learning. It trains the shared `AutoRoleCell`
with temporary reconstruction, forecast and allowed-neighbor aggregation heads plus the existing
event head. Span masks are applied only to originally observed values; forecasts do not cross
split/run/reset boundaries; virtual topology requires explicit provenance. Its aggregation target
is the mean of available values from allowed neighbors, not a system-wide global aggregate.

MetroPT-3 also exposes a bounded online version through `run_online_virtual_views.py`. It stores
only compact reset-safe source intervals and materializes one causal virtual-node window at a time;
noise is keyed by absolute source time/node/channel so overlapping windows are repeatable. An
eight-node, 64-step window uses 61,440 B for `x+mask`, versus an estimated 1.456 GB if the full
series were expanded. One three-epoch CUDA smoke reduced joint loss from 1.4961 to 1.0325. This is
an interface/trainability result: the source NPZ is still resident, the views/topology are seeded
augmentation rather than physical nodes, and no held-out or downstream-transfer claim is made.

The recommended staged interface is:

| stage | objective and module boundary | execution-information rule | current status |
|---|---|---|---|
| A: masked reconstruction | shared local cell/trunk + disposable reconstruction head | local masked sensor/history only | runnable joint-stage smoke |
| B: causal prediction | same trunk + disposable next-window head | no future input; reset/gap-safe targets | runnable joint-stage smoke |
| C: topology/message pretraining | mailbox/aggregation/message path predicts allowed-neighbor summaries | only policy-graph neighbors; virtual graph provenance retained | runnable single-topology smoke; topology/fault randomization proposed |
| D: centralized aggregation/teacher | training-only teacher or critic predicts global event/summary targets | global state stays outside actor signature | interface exists; not wired into the multi-task checkpoint |
| E: decentralized student | initialize the shared actor, distill teacher targets through local state/messages | actor receives no global target or coordinates | strict teacher-to-student DAG plus optional hash/split/source-validated pretrain parent exists; transfer quality pending |
| F: resource CTDE | freeze validated content first; optimize sensing/communication/compute/message/task gates | centralized value during training, local actor at execution | gate-only replay PPO and held/event trigger training exist; convergence pending |
| G: QAT | firmware-exact fake-Q7, validation-only checkpoint selection, then integer/C++ parity | same decentralized actor contract; train-fitted sensor front end is checkpoint-bound; test excluded from selection | explicit float-stage reset and strict QAT/parity exist; PM compact/deep-4/wide QAT validation AUPRC is 0.9865/0.9929/0.9978 across three folds by three seeds |

The optional `multitask_pretrain -> student initialization` edge is now implemented as a strict
parent contract: checkpoint hash, source/task definition, data/split identity, seed and compatible
shared parameters are validated before loading, while disposable auxiliary heads are excluded.
It remains an interface result until matched scratch-vs-pretrained seeds demonstrate downstream
transfer. Replay gate PPO still branches into a separate exploratory policy checkpoint rather than
becoming the `autorole` or `QAT` parent. Acceptance requires per-stage ablations, held-out topology
families, downstream task/resource metrics and proof that no global target enters the actor.
Negative transfer is a valid outcome; simply reducing pretraining loss is not a CTDE result.

The objectives are inspired by masked time-series work such as
[PatchTST](https://arxiv.org/abs/2211.14730),
[SimMTM](https://proceedings.neurips.cc/paper_files/paper/2023/file/5f9bfdfe3685e4ccdbc0e7fb29cccf2a-Paper-Conference.pdf),
and [MOMENT](https://openreview.net/pdf?id=FVvf69a5rx), without deploying those large models.
Current UCI and KAIST runs remain interface smokes; they do not establish downstream transfer,
topology fidelity, convergence or missing-value completion on real swarms.

### Intel real/virtual/hybrid topology probe

The processed `intel_event_seed23` task combines the 54 registered Intel mote coordinates with a
split-independent seeded event on real sensor background. The policy graph has 216 coordinate-
derived directed edges and maximum inbound degree four. It is eligible for the `real` and
whole-episode `episode_hybrid` interfaces, but its provenance explicitly says that it is not a
measured radio-link trace.

A deliberately short three-seed CUDA probe used four PPO updates, eight-step horizons and eight
test episodes. It compared a fixed dataset graph, a held-out seeded virtual line graph, and a
50% whole-episode real/virtual mixture. Results below use coefficient zero; energy is the
provisional node-0 profile whose compute term is measured but whose sensing/radio/message terms are
still proxies:

| policy | topology regime | AUPRC | energy proxy (uJ) | attempted hops | hop x payload |
| --- | --- | ---: | ---: | ---: | ---: |
| direct | real coordinate-derived | 0.2422 +/- 0.0657 | 4.2691 | 1.9710 | 9.8611 |
| direct | seeded virtual held-out | 0.2500 +/- 0.0589 | 4.2390 | 0.9673 | 4.8396 |
| direct | episode hybrid | 0.2357 +/- 0.0677 | 4.2494 | 1.3408 | 6.7086 |
| latent-2 | real coordinate-derived | 0.1942 +/- 0.0145 | 3.4096 | 1.4715 | 5.8876 |
| latent-2 | seeded virtual held-out | 0.2022 +/- 0.0155 | 3.3915 | 0.7215 | 2.8860 |
| latent-2 | episode hybrid | 0.1884 +/- 0.0068 | 3.3991 | 1.0023 | 4.0095 |

The topology regime clearly changes realized hop accounting. It does not yet establish topology
generalization: the AUPRC differences overlap seed variation and coefficient 1.0 changes mean
energy by less than 0.027% in every group.
These artifacts are `paper_eligible: false`; using the test split here is diagnostic only. A final
protocol must select schedules/coefficients on validation and evaluate one locked policy on test.

The next selection pass is now encoded in
`configs/experiments/intel_replay_hybrid_selection.yaml`. The schema fixes the processed artifact,
warm-start checkpoint, paired seeds, provisional energy profile, topology families, validation
split and 12-update budget. It is consumed directly, hashed into the report, rejects output/dry-run
mutation controls, and permits explicit later CLI values to override research axes:

```bash
uv run python scripts/train_replay_ppo.py \
  --experiment-config configs/experiments/intel_replay_hybrid_selection.yaml \
  --dry-run
```

The config remains exploratory and cannot make a result paper-eligible. A schedule comparison may
override only the role-update arguments while keeping the paired replay and topology contract
unchanged; one selected configuration is then rerun once on test.

That pass is complete. Across seeds 7/13/23, coefficient-zero direct gates give validation AUPRC
`0.5799 +/- 0.0749` and a provisional 4.326 uJ per node-step; latent-d2 gives
`0.4571 +/- 0.0191` at 3.133 uJ. Coefficient one fails to create a better point. On each route's
validation-median checkpoint, every-step remains the quality winner. Direct periodic-8 lowers the
reported action-energy proxy by 2.23% but lowers AUPRC from 0.5635 to 0.3967; event thresholds do
not close that gap. These holds still execute the actor before deciding whether to reuse a role, so
their lower update rate is not an MCU compute-energy saving claim.

The direct/every-step validation-median policy is bound to the validation report hash and evaluated
once on test, without running the schedule grid there. The original fixed 0.5 cutoff gives
validation/test F1 0.022/0. Validation-only F1 calibration selects threshold 0.01656, records the
validation prediction/target digest, and freezes that threshold before test; calibrated
validation/test F1 is 0.597/0.291. Test AUPRC remains 0.2760 and the positive target rate is 6.60%.
This repairs a threshold-contract defect but still shows task/source shift, not successful topology
generalization. Further changes must return to train/validation; the locked test is not a tuning
surface.

An earlier run is explicitly rejected: its nominal star/mesh/random-connected graphs could become
disconnected after the four-slot mailbox bound. The accepted rerun validates every realized graph,
uses only `line` as the held-out exact family and has processed fingerprint
`a188c2d151af927fc751bb63dd0b8157723e1aea425cf323b43f5ea1d1bfc23e`.

## Model funnel

The first task models remain intentionally small and quantizable:

1. local linear/MLP encoder;
2. simple recurrent state update;
3. bounded masked mean/max neighbor aggregation;
4. continuous latent dimensions `2/5/8`;
5. identity/affine-HardSigmoid decoder;
6. shared trunk with small FiLM or low-rank role-conditioned adapter if the plain model saturates.

Depthwise Conv1D enters for temporal windows; attention and multi-head communication enter only if
they improve held-out quality by a predeclared margin or add a non-dominated resource-quality
point. Graph-policy work supports shared local filters and cross-size tests, but does not remove
the need for MCU measurement; see
[Graph Policy Gradients](https://proceedings.mlr.press/v100/khan20a.html).

For deployment, bounded CMSIS-NN output tiles and graph-level lifetime reuse are independent axes
from architecture. TinyEngine demonstrates whole-graph scheduling, in-place depthwise operators,
fusion and patch inference in its [official implementation](https://github.com/mit-han-lab/tinyengine).
AutoRole reuses those principles only where the vector/recurrent graph benefits; it does not claim
that tiling increases Flash capacity or that image-specific patch inference transfers unchanged.

## Experiment gates

The expansion order is:

1. data provenance, group/blocked split, and train-only normalization;
2. supervised checkpoint DAG;
3. causal sensing/compute/radio/task gates in the fast environment;
4. RMAPPO on analytic toy tasks;
5. IPPO, RMAPPO without role, and RMAPPO continuous-role comparisons on synthetic and real data;
6. paired fixed-period/event evaluation with actual update-rate matching;
7. validation-selected train-time held/event schedules using the now-masked PPO likelihood;
8. latent/decoder/adapter and message/round interventions, then true skipped-kernel execution;
9. cross-scale topology and fault tests;
10. QAT, integer/C++ parity, five-board latency/stability, and PPK2 energy.

No role claim is accepted from a latent plot alone. Freeze, shuffle and zero-role interventions
must change task/resource behavior, and the retained result must be Pareto non-dominated across
quality, bytes, energy, latency, Flash, SRAM and stack.
