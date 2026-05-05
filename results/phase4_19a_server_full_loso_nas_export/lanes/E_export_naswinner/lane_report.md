# Lane E — Export NAS Winner

verdict=PASS
has_metadata=True
has_weights=True
has_tflite=False
blocker=

## Details
- model_id: nas_cnn1d_32_2_5_int8
- family: cnn1d
- channels: 32, depth: 2, kernel: 5
- trained on PAMAP2 subjects 101-107 (LOSO-style holdout)
- weights saved to: /home/appuser/projects/autorole_worktrees/phase4_19a_server_full_loso_nas_export/e_export_naswinner/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/nas_cnn1d_32_2_5_int8/weights.npy
- TFLite INT8 conversion blocked: requires TF 2.15.1 isolated venv
