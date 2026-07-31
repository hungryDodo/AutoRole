# CTDE, staged training, and first MARL closure

The current default research path is a shared recurrent local actor, a training-only
permutation-invariant centralized critic, and recurrent MAPPO. This is a measured starting point,
not a claim that MAPPO is globally optimal. MATD3 is the next continuous-action comparator;
IPPO and VDN/QMIX with legacy discrete roles are required ablations. ROMA-style specialization
regularizers and targeted attention enter only after the simpler actor establishes a Pareto gain.

This ordering follows the shared-policy and recurrent MAPPO baseline described by the
[MAPPO paper](https://arxiv.org/abs/2103.01955) and its
[official implementation](https://github.com/marlbenchmark/on-policy). ROMA motivates dynamic,
identifiable role embeddings, but its complete discrete-action method is not copied into this
continuous MCU setting; see the [ROMA paper](https://proceedings.mlr.press/v119/wang20f.html).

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

Every checkpoint records stage, task, seed, processed-data hash, complete train-split hash,
cross-stage config-chain hash, parent path/hash, and its own config hash. Wrong stage, task, seed,
data, split, configuration, or state shape fails closed. Only different task/seed chains may run
in parallel; stages inside one chain cannot.

Inspect the generated commands without writing data or runs:

```bash
uv run python scripts/run_official_pipeline.py --dry-run --skip-preprocess \
  --tasks lwsndr_event_detection --seeds 7 --device cpu
```

Run a short real-data chain after preprocessing:

```bash
uv run python scripts/run_official_pipeline.py \
  --tasks lwsndr_event_detection --seeds 7 --epochs 1 --max-steps 32 \
  --device cpu --parallel-gpus 1
```

When no task filter is supplied, a missing manual-only external dataset is reported and skipped so
Intel/LWSNDR work can continue. Explicitly requesting that missing task fails instead of silently
changing the requested experiment.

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

## Model funnel

The first task models remain intentionally small and quantizable:

1. local linear/MLP encoder;
2. simple recurrent state update;
3. bounded masked mean/max neighbor aggregation;
4. continuous latent dimensions `2/4/8`;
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
6. latent/decoder/adapter and message/round ablations;
7. cross-scale topology and fault tests;
8. QAT, integer/C++ parity, five-board latency/stability, and PPK2 energy.

No role claim is accepted from a latent plot alone. Freeze, shuffle and zero-role interventions
must change task/resource behavior, and the retained result must be Pareto non-dominated across
quality, bytes, energy, latency, Flash, SRAM and stack.
