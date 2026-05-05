# Next Batch

1. Windows board profile nas_cnn1d_32_2_5 (invoke_us measurement) using runbook at docs/planning/phase4_19b_windows_nas_candidate_profile_runbook.md
2. If board profile F1 >= baseline and latency acceptable, promote nas_cnn1d_32_2_5 to paper-ready
3. If board profile fails, fall back to CNN1D_SMALL_PAMAP2_INT8_TF215 as safe default
4. Continue ESP-NOW profile sweeps from Windows with the runbook
