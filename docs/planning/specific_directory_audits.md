# Specific Directory Audits

Audited: 2026-04-30

## Task 1: swarm_sense/framework/

**Status: DOES NOT EXIST**

The `framework` directory does not exist under `swarm_sense/`.

## Task 2: swarm_sense/firmware/

**Status: EXISTS with 3 empty subdirectories**

```
swarm_sense/firmware/
swarm_sense/firmware/esp32s3/
swarm_sense/firmware/host_sim/
swarm_sense/firmware/components/
```

All three subdirectories are empty (no files). The parent `firmware/` directory itself is also empty - it only contains these three empty subdirectories.

**Are these rsync artifacts?**
Possibly. The three directories (`esp32s3`, `host_sim`, `components`) appear to be planned-but-empty directories that were in the clean export but not populated. They have the same timestamp (Apr 26 15:22), suggesting they were created intentionally during some planning phase, not copied as part of an rsync.

**Recommendations:**
- These are NOT rsync artifacts - they appear to be intentionally created empty placeholder directories
- Consider adding a README or deleting before GitHub upload
- No .gitkeep present

## Task 3: Empty experiments directories

### swarm_sense/experiments/hardware_projection
- **Empty:** Yes (no files found)
- **.gitkeep:** No
- **Recommendation:** Planned-but-not-implemented. Needs a README or should be deleted.

### swarm_sense/experiments/role_emergence
- **Empty:** Yes (no files found)
- **.gitkeep:** No
- **Recommendation:** Planned-but-not-implemented. Needs a README or should be deleted.

## Task 4: Empty protocol directories

### swarm_sense/protocols/messages
- **Empty:** Yes (no files found)
- **.gitkeep:** No
- **Recommendation:** Planned-but-not-implemented. Needs a README or should be deleted.

### swarm_sense/protocols/quantization
- **Empty:** Yes (no files found)
- **.gitkeep:** No
- **Recommendation:** Planned-but-not-implemented. Needs a README or should be deleted.

### swarm_sense/protocols/role_policy
- **Empty:** Yes (no files found)
- **.gitkeep:** No
- **Recommendation:** Planned-but-not-implemented. Needs a README or should be deleted.

## Task 5: Empty model directories

### swarm_sense/models/cnn1d
- **Empty:** Yes (no files found)
- **.gitkeep:** No
- **Recommendation:** Planned-but-not-implemented. Needs a README or should be deleted.

### swarm_sense/models/dscnn
- **Empty:** Yes (no files found)
- **.gitkeep:** No
- **Recommendation:** Planned-but-not-implemented. Needs a README or should be deleted.

### swarm_sense/models/mlp
- **Empty:** Yes (no files found)
- **.gitkeep:** No
- **Recommendation:** Planned-but-not-implemented. Needs a README or should be deleted.

### swarm_sense/models/tcn
- **Empty:** Yes (no files found)
- **.gitkeep:** No
- **Recommendation:** Planned-but-not-implemented. Needs a README or should be deleted.

### swarm_sense/models/tinyhar_like
- **Empty:** Yes (no files found)
- **.gitkeep:** No
- **Recommendation:** Planned-but-not-implemented. Needs a README or should be deleted.

## Task 6: Empty tools directories

### swarm_sense/tools/export_tflite
- **Empty:** Yes (no files found)
- **.gitkeep:** No
- **Recommendation:** Planned-but-not-implemented. Needs a README or should be deleted.

### swarm_sense/tools/profiling
- **Empty:** Yes (no files found)
- **.gitkeep:** No
- **Recommendation:** Planned-but-not-implemented. Needs a README or should be deleted.

### swarm_sense/tools/report
- **Empty:** Yes (no files found)
- **.gitkeep:** No
- **Recommendation:** Planned-but-not-implemented. Needs a README or should be deleted.

## Task 7: Empty export/model/weights

### swarm_sense/export/model/weights
- **Empty:** Yes (no files found)
- **.gitkeep:** No
- **Recommendation:** Planned-but-not-implemented. Needs a README or should be deleted.

## Summary Table

| Directory | Exists | Empty | Has .gitkeep | Action Needed |
|-----------|--------|-------|--------------|---------------|
| swarm_sense/framework/ | No | N/A | N/A | None - does not exist |
| swarm_sense/firmware/ | Yes | Parent empty, 3 empty subdirs | No | Add README or delete |
| swarm_sense/experiments/hardware_projection | Yes | Yes | No | Add README or delete |
| swarm_sense/experiments/role_emergence | Yes | Yes | No | Add README or delete |
| swarm_sense/protocols/messages | Yes | Yes | No | Add README or delete |
| swarm_sense/protocols/quantization | Yes | Yes | No | Add README or delete |
| swarm_sense/protocols/role_policy | Yes | Yes | No | Add README or delete |
| swarm_sense/models/cnn1d | Yes | Yes | No | Add README or delete |
| swarm_sense/models/dscnn | Yes | Yes | No | Add README or delete |
| swarm_sense/models/mlp | Yes | Yes | No | Add README or delete |
| swarm_sense/models/tcn | Yes | Yes | No | Add README or delete |
| swarm_sense/models/tinyhar_like | Yes | Yes | No | Add README or delete |
| swarm_sense/tools/export_tflite | Yes | Yes | No | Add README or delete |
| swarm_sense/tools/profiling | Yes | Yes | No | Add README or delete |
| swarm_sense/tools/report | Yes | Yes | No | Add README or delete |
| swarm_sense/export/model/weights | Yes | Yes | No | Add README or delete |

## Recommendations

1. **For the firmware/ subdirs:** These appear intentionally planned (esp32s3, host_sim, components) but empty. Add a README in each explaining their purpose, OR delete if not part of the GitHub release scope.

2. **For all other empty dirs:** These are clearly planned-but-not-implemented placeholders from the research planning phase. Before GitHub upload, either:
   - Add minimal README files explaining the intended purpose and marking as "planned/incomplete"
   - OR delete them entirely to keep the repository clean

3. **No .gitkeep files exist** in any of these directories. This means they would not be tracked by git at all if pushed as-is (empty directories are ignored by git).

4. **Recommended action:** Delete all 17 empty directories before GitHub upload unless there is specific intent to populate them. They can always be re-created when the actual implementation work begins.