# Host Multi-Node Smoke Test

Simulates 3 ESP32-S3 nodes exchanging margin_router metadata.

## Quick Start
```bash
cd swarm_sense/export/router/host_multinode
make
./multinode_smoke
```

Expected output:
- 3 messages printed (wrist/chest/ankle)
- Encode/decode roundtrip: 3 PASS
- Selected node: 0 (wrist, margin=512>=307)
- RESULT: PASS

## What it tests
1. 3-node message creation
2. Wire-format encode/decode (struct copy)
3. margin_router_v2 selection logic
4. Deterministic output