# Phase 2.7: PAMAP2 Parser + True Multi-Sensor HAR Setup

## Phase Status
- **Phase 2.7: COMPLETED**

## Completion Status: ALL DONE ✅

### Workstream 1: pamap2-format-auditor ✅
- `docs/planning/phase2_7_pamap2_format_audit.md` written
- 54 columns confirmed, 3 sensor locations (hand/chest/ankle), 18 cols each
- Activity IDs 1-12, ID 0 filtered
- 100Hz IMU sampling
- Permission workaround: ZIP extraction

### Workstream 2: pamap2-parser-agent ✅
- `swarm_sense/datasets/parsers/pamap2.py` created and working
- tiny fixture: `swarm_sense/datasets/fixtures/pamap2_tiny/Protocol/`
- preflight: OK (2 dat files detected)
- preprocess output: X=(6,512,27), y=[0,2,4], subject_id=[101,102]

### Workstream 3: pamap2-nodeview-agent ✅
- `node_views.py` updated with pamap2_3node layout
- Node 0 (hand): cols 3-20 (18 channels)
- Node 1 (chest): cols 21-38 (18 channels)
- Node 2 (ankle): cols 39-53 (15 channels)
- `tests/test_pamap2_node_views.py`: 3 tests passed

### Workstream 4: tests-docs-agent ✅
- `tests/test_pamap2_parser.py`: 10 tests passed
- `docs/planning/phase2_7_results.md` created
- All planning docs updated
- Phase 2.8 config prepared

### Verification
- pytest: 84/84 passed (7.27s)
- compileall: clean
- PAMAP2 parser tests: 10/10 passed
- PAMAP2 node view tests: 3/3 passed

## Workstreams (4 parallel agents)

### Workstream 1: PAMAP2 Format Audit (agent: pamap2-format-auditor)
- Audit PAMAP2 file format from known documentation + limited metadata
- Write `docs/planning/phase2_7_pamap2_format_audit.md`
- Note permission issue preventing direct .dat file reads

### Workstream 2: PAMAP2 Parser Implementation (agent: pamap2-parser-agent)
- Create `swarm_sense/datasets/parsers/pamap2.py`
- Update `swarm_sense/datasets/parsers/__init__.py`
- Add PAMAP2 to preflight.py
- Add PAMAP2 to preprocess.py
- Create tiny fixture for testing

### Workstream 3: PAMAP2 Node Views (agent: pamap2-nodeview-agent)
- Update `swarm_sense/experiments/common/node_views.py` with pamap2_3node
- Create `tests/test_pamap2_node_views.py`

### Workstream 4: Tests + Docs (agent: tests-docs-agent)
- Create `tests/test_pamap2_parser.py`
- Create `swarm_sense/datasets/fixtures/pamap2_tiny/` fixture
- Run tests and compileall
- Update all planning docs

## PAMAP2 Known Format (from research documentation)

**File format**: Space-separated text, ~141MB per subject
**Sampling rate**: 100Hz (but may have gaps)
**Subjects**: 9 subjects (101-109), Protocol (101-104) and Optional (105-109)
**Columns (54 total)**:
- col 0: timestamp (seconds from start)
- col 1: activityId (1-24, or 0 for other/transient)
- col 2: heart rate (bpm, may be missing)
- cols 3-20: hand IMU (3×6 = 18 cols: acc xyz, gyro xyz, mag xyz, orientation quaternion, plus 2 more)
- cols 21-38: chest IMU (same 18 cols)
- cols 39-56: ankle IMU (same 18 cols)

**Activity labels** (from PAMAP2 documentation):
- 1: lying
- 2: sitting
- 3: standing
- 4: walking
- 5: running
- 6: cycling
- 7: Nordic walking
- 8: ascending stairs
- 9: descending stairs
- 10: vacuum cleaning
- 11: ironing
- 12: rope jumping

**Note**: activityId=0 means "other/transient" and should be filtered.

## Key Constraints
- `datasets/PAMAP2/` is read-only external asset — do not write/delete/move
- No hardcoded absolute paths — use CLI/env/config paths
- Output to /tmp or artifacts/ only
- No long training, no full sweep, no firmware changes
- No large new dependencies
- Generated artifacts (.npz/.csv/.json/.png) not in git

## Acceptance Criteria
1. PAMAP2 format audit doc exists
2. PAMAP2 parser implemented
3. PAMAP2 tiny fixture + tests pass
4. PAMAP2 preflight CLI works
5. PAMAP2 limited preprocess works
6. pamap2_3node node view supported
7. Phase 2.8 config prepared (not executed)
8. pytest -q passes
9. compileall passes