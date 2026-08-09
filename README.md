# AutoRole-Tiny

**AutoRole-Tiny** is an initial research codebase for single-genome role differentiation on homogeneous MCU sensor swarms. The project is organized around a paper-style workflow: data/task protocol, message-passing simulator, training pipeline, int8 export, nRF52840 firmware skeleton, experiments, tests, and a LaTeX paper draft.

The repository includes synthetic and real-dataset smoke paths for plumbing checks. Smoke
outputs are disposable and must not be used for paper statistics. Official experiment outputs
live under `runs/official/` and `data/processed/official/`; see `docs/experiment_plan.md`.

## Repository map

```text
autorole-tiny/
├── configs/                 # YAML configs for data, topology, roles, model, training, hardware
├── src/autorole/            # Python package: data, topology, simulator, models, train, export
├── scripts/                 # CLI scripts for training, simulation, NAS/search, export, data prep
├── firmware/nrf52840/       # Zephyr/C++ skeleton for nRF52840 deployment
├── experiments/             # Reproducible experiment recipes
├── tests/                   # Pytest tests for graph, mailbox, model shape, energy, export
├── docs/                    # Design and implementation documents
└── paper/                   # Single-file LaTeX draft + bibliography + figures
```

## Quick start

```bash
cd autorole-tiny
uv sync --frozen
make smoke
uv run python scripts/train_stage1_teacher.py --config configs/default.yaml --epochs 1
uv run python scripts/train_stage2_student.py --config configs/default.yaml --epochs 1
uv run python scripts/train_stage3_roles.py --config configs/default.yaml --epochs 1
uv run python scripts/train_stage3_roles.py --config configs/qat_q7_smoke.yaml --epochs 1
uv run python scripts/compare_quantization.py --float-epochs 70 --qat-epochs 100 \
  --qat-learning-rate 3e-4
uv run python scripts/export_int8.py --config configs/default.yaml --checkpoint outputs/stage3_roles.pt --out firmware/nrf52840/generated/weights_autorole.h
uv run python scripts/calibrate_int8.py --config configs/default.yaml --checkpoint outputs/stage3_roles.pt --out firmware/nrf52840/generated/activation_scales_autorole.h
```

The tracked `.python-version` selects Python 3.12 and `uv.lock` pins both runtime and test
dependencies. On CUDA-capable Linux hosts the locked PyTorch wheel includes its compatible
CUDA runtime; all scripts retain a CPU path when `torch.cuda.is_available()` is false.
`make smoke` is the one-command deterministic host acceptance path: it performs a frozen sync,
compileall, the full pytest suite, an eight-step simulator run and an eight-candidate architecture
search. KAIST preprocessing is the only path needing the optional MATLAB parser:

```bash
uv sync --frozen --extra kaist
```

For the pinned Zephyr 3.7/SDK 0.16.8/OpenOCD toolchain, run
`scripts/setup_zephyr.sh`; it installs only the nRF52840 build modules under the user cache.
Board discovery, build, verified flash, relay, topology and fault commands are documented in
`firmware/nrf52840/README.md`.
Safe PPK2 discovery, the current no-DUT boundary, wiring gates, digital phase markers and trace
acceptance rules are documented in `docs/ppk2.md`.
The current model/QAT/operator/memory findings and the distinction between the 20 ms scheduling
target and the Flash capacity bound are recorded in
`docs/planning/model_quant_memory_research_20260730.md`.
The strict four-stage checkpoint DAG and the first recurrent MAPPO continuous-role smoke are in
`docs/ctde_training.md`.

## Dataset setup

Raw datasets stay outside the repository. Shared hosts may use:

```text
/data/shared/datasets
```

This workstation automatically falls back to `/home/dodo/projects/datasets`. Intel, LWSNDR,
UCI Hydraulic, EN54 Indoor Fire, Industrial Hall and KAIST use pinned public URLs and hashes.
Download only the needed datasets, or verify the existing local copy without extraction writes:

```bash
uv run python scripts/download_datasets.py --dataset all --dry-run
uv run python scripts/download_datasets.py --dataset intel lwsndr uci_hydraulic indoor_fire industrial_fire opportunity
uv run --extra kaist python scripts/download_datasets.py --dataset kaist_vibration --verify-only
uv run python scripts/inspect_datasets.py --out runs/dataset_report
```

Preprocess official datasets:

```bash
uv run python scripts/preprocess_data.py --dataset intel --data-root /data/shared/datasets --config configs/datasets/intel.yaml --out data/processed/official/intel_full
uv run python scripts/preprocess_data.py --dataset lwsndr --data-root /data/shared/datasets --config configs/datasets/lwsndr.yaml --out data/processed/official/lwsndr_multihop
uv run python scripts/preprocess_data.py --dataset indoor_fire --data-root /data/shared/datasets --config configs/datasets/indoor_fire.yaml --out data/processed/official/indoor_fire_detection
uv run python scripts/preprocess_data.py --dataset industrial_fire --data-root /data/shared/datasets --config configs/datasets/industrial_fire.yaml --out data/processed/official/industrial_fire_external
```

## Smoke pipeline

Smoke output paths must contain `smoke`; the smoke training wrappers reject official-looking
output directories. Delete smoke artifacts after each validation run.

```bash
uv run python scripts/preprocess_data.py --dataset intel --data-root /data/shared/datasets --config configs/datasets/intel.yaml --out data/processed/_smoke/intel --max-rows 200000 --max-steps 512
uv run python scripts/run_sim.py --config configs/experiments/intel_masked_reconstruction.yaml --data-root /data/shared/datasets --processed data/processed/_smoke/intel --steps 5 --monitor table
uv run python scripts/train_teacher.py --config configs/experiments/intel_masked_reconstruction.yaml --processed data/processed/_smoke/intel --out runs/_smoke/teacher --max-batches 2 --device cpu
uv run pytest -q
uv run python scripts/clean_smoke_artifacts.py --yes
```

## Preliminary official pipeline

This preprocesses official datasets if needed, then runs the four dependent training stages across
the matrix in `configs/official_runs.yaml`. Preliminary runs are not paper eligible.

```bash
uv run python scripts/run_official_pipeline.py \
  --matrix configs/official_runs.yaml \
  --data-root /data/shared/datasets \
  --profile preliminary \
  --epochs 2 \
  --max-steps 2048 \
  --device cuda \
  --parallel-gpus 1
```

Inspect the DAG or run the standalone CTDE algorithm smoke:

```bash
uv run python scripts/run_official_pipeline.py --dry-run --skip-preprocess \
  --tasks lwsndr_event_detection --seeds 7 --device cpu
uv run python scripts/train_rmappo_smoke.py --seeds 7 13 23 --device cpu
```

Expected outputs are ignored by git:

```text
data/processed/*/data.npz
data/processed/*/metadata.json
runs/*/metrics.csv
runs/*/run_manifest.json
```

## Docker development environment

```bash
cp docker-compose.example.yml docker-compose.yml
docker compose build
docker compose up -d
docker compose exec autorole_tiny bash
make check
```

The Docker environment follows the previous project convention: a PyTorch CUDA development image with common APT network/debug/build tools, Node.js, host UID/GID mapping, proxy variables, restart policy, and host-network compose defaults. The active firmware workflow uses upstream Zephyr 3.7 LTS and Zephyr SDK 0.16.8; see `firmware/nrf52840/README.md` for the in-container install commands.

Common local commands are also available through the root `Makefile`:

```bash
make check
make docker-build
make docker-shell
```

## Paper draft

```bash
cd paper
make
```

The draft compiles with a generic two-column article setup and targets a conference-paper skeleton. Figure placeholders and mock quantitative plots are included to clarify the planned story.

## Design decisions in this initialization

- Main hardware path: **nRF52840 + Zephyr/C++**, homogeneous nodes.
- First firmware route: **hand-written int8/Q7 local cell**, with optional TFLM route documented but not required for the first prototype.
- Runtime graph: sparse software-defined or measured neighbor graph, not all-to-all mesh.
- Training: centralized unrolled graph training with a shared local model; deployment: decentralized inference only.
- Task protocol: masked field reconstruction, event-region detection, and derived event localization over real/synthetic spatiotemporal sensor graphs.
- Debug telemetry is separated from algorithm communication and disabled in release energy runs.

## License

MIT, unless your lab requires a different license before release.
