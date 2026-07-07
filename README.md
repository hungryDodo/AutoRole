# AutoRole-Tiny

**AutoRole-Tiny** is an initial research codebase for single-genome role differentiation on homogeneous MCU sensor swarms. The project is organized around a paper-style workflow: data/task protocol, message-passing simulator, training pipeline, int8 export, nRF52840 firmware skeleton, experiments, tests, and a LaTeX paper draft.

The current repository is intentionally lightweight and runnable without external datasets. It includes synthetic smoke data so that the training/simulation/export path can be validated immediately. Intel Berkeley Lab Data and LWSNDR loaders are provided as adapters and documented in `docs/datasets.md`.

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
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
python scripts/run_sim.py --config configs/default.yaml --steps 8 --monitor rich
python scripts/search_arch.py --config configs/default.yaml --max-trials 8
python scripts/train_stage1_teacher.py --config configs/default.yaml --epochs 1
python scripts/train_stage2_student.py --config configs/default.yaml --epochs 1
python scripts/train_stage3_roles.py --config configs/default.yaml --epochs 1
python scripts/export_int8.py --config configs/default.yaml --checkpoint outputs/stage3_roles.pt --out firmware/nrf52840/generated/weights_autorole.h
python scripts/calibrate_int8.py --config configs/default.yaml --checkpoint outputs/stage3_roles.pt --out firmware/nrf52840/generated/activation_scales_autorole.h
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
