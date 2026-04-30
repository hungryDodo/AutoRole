# swarm_sense Structure Audit

## Directory Contents

```
swarm_sense/
├── __init__.py
├── README.md
├── config/
│   └── project.example.yaml          (1573 bytes)
├── datasets/
│   ├── __init__.py
│   ├── contract.py
│   ├── datasets.yaml
│   ├── download.py
│   ├── fixtures/                    (fixture data only — no real datasets)
│   │   ├── pamap2_tiny/Protocol/
│   │   │   ├── subject101.dat
│   │   │   └── subject102.dat
│   │   ├── uci_har_tiny/test/
│   │   │   ├── subject_id_test.txt
│   │   │   └── y_test.txt
│   │   ├── uci_har_tiny/train/
│   │   │   ├── subject_id_train.txt
│   │   │   └── y_train.txt
│   │   └── wisdm_tiny/
│   │       └── wisdm_tiny.txt
│   ├── io.py
│   ├── parsers/
│   │   ├── __init__.py
│   │   ├── mhealth.py
│   │   ├── pamap2.py
│   │   ├── uci_har.py
│   │   └── wisdm.py
│   ├── preflight.py
│   ├── preprocess.py
│   ├── registry.py
│   └── synthetic.py
├── docs/
│   └── planning/
├── experiments/
│   ├── analysis/
│   │   ├── __init__.py
│   │   └── pareto.py
│   ├── common/
│   │   ├── data_loader.py
│   │   ├── node_views.py
│   │   └── normalization.py
│   ├── communication_rounds/
│   │   └── run.py                   (ACTIVE run.py)
│   ├── configs/
│   │   └── phase2_10_exec_runner.py
│   ├── model_family/
│   │   └── run.py                   (ACTIVE run.py)
│   ├── profiling_batch/
│   │   ├── __init__.py
│   │   └── run.py                   (ACTIVE run.py)
│   ├── representation_rate_distortion/
│   │   ├── extractor.py
│   │   ├── multinode.py
│   │   └── run.py                   (ACTIVE run.py)
│   ├── selective_communication/
│   │   └── run.py                   (ACTIVE run.py)
│   └── specialist_routing/
│       ├── features.py
│       ├── routers.py
│       ├── run.py                   (ACTIVE run.py)
│       └── sweep.py
├── export/
│   ├── model/
│   │   ├── configs/
│   │   │   ├── dscnn_mhealth_tiny.yaml   (223 bytes)
│   │   │   └── dscnn_tiny.yaml           (283 bytes)
│   │   ├── export_dscnn_torchscript.py
│   │   ├── generate_c_array.py
│   │   └── host_smoke/
│   │       └── run_dscnn_host_smoke.py
│   └── router/
│       ├── configs/
│       │   └── margin_router_v2_t0_3.yaml (1791 bytes)
│       ├── export_margin_router.py
│       ├── message_budget.csv
│       ├── host_multinode/
│       │   ├── Makefile, multinode_smoke, multinode_smoke.c, README.md
│       ├── host_smoke/
│       │   ├── Makefile, test_margin_router, test_margin_router.c, README.md
│       └── host_transport_replay/
│           ├── build.sh, transport_replay_smoke, transport_replay_smoke.c, README.md
├── models/
│   ├── __init__.py
│   ├── cnn1d.py
│   ├── dscnn.py
│   ├── mlp.py
│   └── registry.py
└── protocols/
    └── gossip/
        ├── __init__.py
        ├── consensus.py
        ├── message.py
        ├── simulator.py
        └── topology.py
```

## Data Files Found

| File | Size | Type |
|------|------|------|
| `datasets/fixtures/pamap2_tiny/Protocol/subject101.dat` | tiny fixture | test fixture |
| `datasets/fixtures/pamap2_tiny/Protocol/subject102.dat` | tiny fixture | test fixture |
| `datasets/fixtures/uci_har_tiny/test/subject_id_test.txt` | tiny fixture | test fixture |
| `datasets/fixtures/uci_har_tiny/test/y_test.txt` | tiny fixture | test fixture |
| `datasets/fixtures/uci_har_tiny/train/subject_id_train.txt` | tiny fixture | test fixture |
| `datasets/fixtures/uci_har_tiny/train/y_train.txt` | tiny fixture | test fixture |
| `datasets/fixtures/wisdm_tiny/wisdm_tiny.txt` | tiny fixture | test fixture |
| `export/router/message_budget.csv` | small | generated output |

**No real .dat/.csv/.npz/.zip data files beyond test fixtures. All dataset files are tiny fixtures.**

## README Status

- `swarm_sense/README.md` — EXISTS
- `swarm_sense/datasets/README.md` — EXISTS

## Empty Directories

None found. All directories contain at least one file.

## Per-Directory Assessment

| Directory | Status | Notes |
|-----------|--------|-------|
| `config/` | OK | Contains `project.example.yaml` — real config template. |
| `datasets/` | OK | Fixtures only; no real data downloaded. `datasets.yaml` defines registry. Parsers for 4 datasets present. |
| `experiments/` | OK | 6 active `run.py` files across subdirectories. `configs/phase2_10_exec_runner.py` present. |
| `export/` | OK | C host smoke tests, model export scripts, router configs, message_budget.csv. |
| `models/` | OK | cnn1d, dscnn, mlp, registry. All small, self-contained. |
| `protocols/` | OK | Gossip consensus/message/simulator/topology. All small. |
| `docs/` | OK | `docs/planning/` subdirectory present. |

**Total swarm_sense size: 1.7M**