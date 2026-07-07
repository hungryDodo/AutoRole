# PLAN.md

## Phase 0: Server Validation

Goal: verify that the fresh AutoRole-Tiny tree can be installed, tested, simulated, trained
briefly, and exported on the current server.

Smoke commands:

```bash
python -m pip install -r requirements.txt -e .
python -m compileall src scripts
pytest -q
python scripts/run_sim.py --config configs/default.yaml --steps 8 --monitor none
python scripts/search_arch.py --config configs/default.yaml --max-trials 8
python scripts/train_stage1_teacher.py --config configs/default.yaml --epochs 1
python scripts/train_stage2_student.py --config configs/default.yaml --epochs 1
python scripts/train_stage3_roles.py --config configs/default.yaml --epochs 1
python scripts/export_int8.py --config configs/default.yaml --checkpoint outputs/stage3_roles.pt --out firmware/nrf52840/generated/weights_autorole.h
```

## Phase 1: Dataset Adapter Validation

- Check Intel Lab and LWSNDR preparation scripts.
- Confirm clear failure messages when raw external data is unavailable.
- Add small fixture tests before relying on real datasets.

## Phase 2: Firmware Bring-Up

- Install or document Zephyr/nRF Connect SDK.
- Build `firmware/nrf52840` for the selected board.
- Add firmware parity tests against exported int8 weights.

## Phase 3: Experimental Runs

- Train teacher, decentralized student, and role-gated student on selected tasks.
- Compare against local-only, consensus, graph interpolation, fixed duty-cycle, and
  LEACH-like baselines.
- Generate plots for task quality, communication, energy, robustness, and role dynamics.
