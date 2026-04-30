# Tests Validity Audit

## pytest --collect-only Summary

```
337 tests collected in 2.09s
```

All collected successfully — no collection errors reported.

## Test Count by Category

| Category | Test Files | Estimated Count |
|----------|-----------|-----------------|
| Dataset pipeline/parsers | test_dataset_pipeline.py, test_dataset_preflight.py, test_dataset_parsers.py, test_pamap2_parser.py | ~30 |
| Model export / router export | test_model_export_contract.py, test_router_export.py, test_dscnn_host_inference_smoke.py | ~20 |
| Specialist routing | test_specialist_routing.py, test_specialist_router.py, test_specialist_routing_sweep.py, test_specialist_routing.py | ~25 |
| Representation rate distortion | test_representation_rate_distortion.py, test_multinode_rd_smoke.py, test_pamap2_multinode_rd.py | ~20 |
| Communication / gossip | test_communication_rounds_simulator.py, test_gossip_simulator_invariants.py, test_gossip_topologies.py | ~20 |
| Node views / quality metrics | test_node_views.py, test_node_quality_metrics.py, test_pamap2_node_views.py | ~15 |
| Preprocessing / normalization | test_preprocess_limits.py, test_pamap2_normalization.py, test_split_aware_limits.py | ~15 |
| Consensus / role-aware | test_logit_consensus.py, test_role_aware_consensus.py, test_role_policy_sensitivity.py | ~15 |
| C / smoke tests | test_transport_replay_smoke.py (4 tests), test_router_c_smoke.py, test_router_host_multinode_smoke.py, test_esp_idf_build_artifacts_ignored.py | ~15 |
| Config resolution | test_config_resolution.py | ~5 |
| Learned / per-class routers | test_learned_linear_router.py, test_per_class_reliability_router.py, test_oracle_hard_policies.py | ~15 |
| Other (message budget, mhealth sampling, analysis, etc.) | ~20 files | ~20 |
| **Total** | **46 test files** | **337** |

## Obsolete Test References

**None found.** The grep for `edge_gateway|esp32_firmware|swarm_firmware|legacy/|argos_sim|integration_tests` within `tests/` returned no output. All test references are current and valid.

## Failed/Skipped Tests

The `pytest --collect-only` output shows 337 tests collected with no collection errors, indicating all tests are syntactically valid and importable. A full run would be needed to check for runtime failures, but based on collection alone, no tests are broken or skipped at import time.

## Test File Inventory (46 files)

```
tests/test_analysis_pareto.py
tests/test_communication_rounds_simulator.py
tests/test_config_resolution.py
tests/test_dataset_parsers.py
tests/test_dataset_pipeline.py
tests/test_dataset_preflight.py
tests/test_dscnn_host_inference_smoke.py
tests/test_esp_idf_build_artifacts_ignored.py
tests/test_esp_idf_env_detection.py
tests/test_esp_idf_router_component_structure.py
tests/test_gossip_simulator_invariants.py
tests/test_gossip_topologies.py
tests/test_learned_linear_router.py
tests/test_logit_consensus.py
tests/test_message_budget.py
tests/test_mhealth_class_balanced_sampling.py
tests/test_mhealth_label_column_regression.py
tests/test_mhealth_sampling.py
tests/test_model_export_contract.py
tests/test_model_family_smoke.py
tests/test_multinode_fusion_logic.py
tests/test_multinode_rd_smoke.py
tests/test_node_quality_metrics.py
tests/test_node_views.py
tests/test_oracle_hard_policies.py
tests/test_pamap2_multinode_rd.py
tests/test_pamap2_node_views.py
tests/test_pamap2_normalization.py
tests/test_pamap2_parser.py
tests/test_per_class_reliability_router.py
tests/test_phase2_11_comm_rounds_smoke.py
tests/test_preprocess_limits.py
tests/test_representation_rate_distortion.py
tests/test_role_aware_consensus.py
tests/test_role_policy_sensitivity.py
tests/test_router_c_smoke.py
tests/test_router_export.py
tests/test_router_features.py
tests/test_router_host_multinode_smoke.py
tests/test_router_python_c_equivalence.py
tests/test_selective_communication.py
tests/test_specialist_router.py
tests/test_specialist_routing.py
tests/test_specialist_routing_sweep.py
tests/test_split_aware_limits.py
tests/test_swarmsense_protocol.py
tests/test_transport_replay_smoke.py
```

## Notes

- 337 tests collected in ~2s — test suite is lightweight and fast
- No obsolete directory references found in any test file
- All tests import cleanly (no collection errors)