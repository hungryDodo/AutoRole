.PHONY: sync compile index index-local test test-unit test-integration test-hardware test-confirmatory test-long test-full check docker-build docker-shell

UV ?= $(HOME)/.local/bin/uv
THREAD_ENV := PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

UNIT_TESTS := \
	tests/test_widar_frontend.py \
	tests/test_widar_perception.py \
	tests/test_widar_csi.py \
	tests/test_widar_headers.py \
	tests/test_runtime_profile_capture.py \
	tests/test_cell_shapes.py \
	tests/test_checkpoint_selection.py \
	tests/test_ctde_interfaces.py \
	tests/test_data_scripts.py \
	tests/test_data_types.py \
	tests/test_sensorscope_metadata.py \
	tests/test_sensorscope_clock.py \
	tests/test_sensorscope_clock_runner.py \
	tests/test_sensorscope_deployment.py \
	tests/test_stbernard_clock_runner.py \
	tests/test_sensorscope_cohort.py \
	tests/test_sensorscope_cohort_runner.py \
	tests/test_sensorscope_temperature.py \
	tests/test_sensorscope_processing.py \
	tests/test_sensorscope_processing_prepare.py \
	tests/test_sensorscope_processing_evaluate.py \
	tests/test_sensorscope_processing_diagnosis.py \
	tests/test_casas_source_metadata.py \
	tests/test_casas_clock.py \
	tests/test_casas_activity.py \
	tests/test_casas_workload.py \
	tests/test_casas_wire.py \
	tests/test_casas_compact_wire.py \
	tests/test_casas_context.py \
	tests/test_casas_direct.py \
	tests/test_casas_node.py \
	tests/test_casas_local_protocol.py \
	tests/test_casas_local_replay.py \
	tests/test_casas_local_aux.py \
	tests/test_casas_queue.py \
	tests/test_casas_queue_ring_runner.py \
	tests/test_casas_common_receiver.py \
	tests/test_casas_decoder_utility.py \
	tests/test_casas_pendingrecord.py \
	tests/test_casas_pendingrecord_c.py \
	tests/test_casas_pendingrecord_runner.py \
	tests/test_casas_static_pair.py \
	tests/test_casas_static_receiver.py \
	tests/test_casas_static_runtime.py \
	tests/test_casas_static_pair_runner.py \
	tests/test_casas_lease_sender.py \
	tests/test_casas_lease_receiver.py \
	tests/test_casas_paid_lease.py \
	tests/test_casas_lease_learning.py \
	tests/test_casas_paid_lease_runner.py \
	tests/test_casas_paid_lease_replay.py \
	tests/test_casas_lease_audit_math.py \
	tests/test_casas_lease_audit_runner.py \
	tests/test_casas_lease_audit_replay.py \
	tests/test_casas_teacher_roster.py \
	tests/test_casas_teacher_exposure.py \
	tests/test_casas_teacher_exposure_replay.py \
	tests/test_casas_query_authority.py \
	tests/test_casas_query_authority_runner.py \
	tests/test_casas_query_authority_replay.py \
	tests/test_casas_authority_driver.py \
	tests/test_casas_context_clock.py \
	tests/test_casas_context_clock_replay.py \
	tests/test_codec_state_semantics.py \
	tests/test_codec_state_semantics_replay.py \
	tests/test_pems_roster_metadata.py \
	tests/test_pems_hdf.py \
	tests/test_local_forecast.py \
	tests/test_metr_local_forecast_cli.py \
	tests/test_metr_peer.py \
	tests/test_metr_budget.py \
	tests/test_metr_innovation.py \
	tests/test_inference_compute.py \
	tests/test_frontend_grants.py \
	tests/test_soft_code.py \
	tests/test_multiclass_models.py \
	tests/test_dipco_headers.py \
	tests/test_bounded_http.py \
	tests/test_dipco_signal.py \
	tests/test_dipco_signal_runner.py \
	tests/test_dipco_annotations.py \
	tests/test_compact_activity.py \
	tests/test_convex_activity.py \
	tests/test_dipco_convex_check.py \
	tests/test_dipco_convex_evaluation.py \
	tests/test_activity_diagnostics.py \
	tests/test_dipco_fit_extension.py \
	tests/test_acoustic_delay.py \
	tests/test_dipco_acoustic_proxy.py \
	tests/test_dipco_local_timeline.py \
	tests/test_int8_linear.py \
	tests/test_paid_timeline.py \
	tests/test_timeline_wire.py \
	tests/test_dipco_paid_timeline.py \
	tests/test_paid_counterfactual.py \
	tests/test_dipco_crossed_delivery.py \
	tests/test_report_filter.py \
	tests/test_dipco_report_filter.py \
	tests/test_report_history.py \
	tests/test_dipco_report_history.py \
	tests/test_compact_optimization.py \
	tests/test_dipco_base_pilot.py \
	tests/test_dipco_transfer_fit.py \
	tests/test_paid_coordination.py \
	tests/test_locata_audio_source.py \
	tests/test_locata_activity_features.py \
	tests/test_locata_activity_pilot.py \
	tests/test_locata_selector_stability.py \
	tests/test_locata_continuous_trace.py \
	tests/test_locata_k1_oracle.py \
	tests/test_locata_paid_k1.py \
	tests/test_locata_k2_oracle.py \
	tests/test_locata_paid_k2.py \
	tests/test_locata_send_on_change.py \
	tests/test_locata_reliability_forecast.py \
	tests/test_locata_reliability_forecast_runner.py \
	tests/test_beijing_pm25_opportunity.py \
	tests/test_beijing_pm25_event_frontier.py \
	tests/test_beijing_pm25_access.py \
	tests/test_beijing_pm25_loss.py \
	tests/test_beijing_pm25_loss_sensitivity.py \
	tests/test_beijing_pm25_loss_replication.py \
	tests/test_beijing_pm25_loss_fresh.py \
	tests/test_beijing_pm25_active_access.py \
	tests/test_beijing_pm25_hybrid_sampling.py \
	tests/test_beijing_pm25_hybrid_sampling_experiment.py \
	tests/test_beijing_pm25_hybrid_attribution.py \
	tests/test_beijing_pm25_hybrid_attribution_experiment.py \
	tests/test_beijing_pm25_persistence_hazard.py \
	tests/test_beijing_pm25_persistence_hazard_experiment.py \
	tests/test_beijing_pm25_task_value_trigger.py \
	tests/test_beijing_pm25_task_value_trigger_experiment.py \
	tests/test_beijing_pm25_task_value_replication.py \
	tests/test_beijing_pm25_context_features.py \
	tests/test_beijing_pm25_context_feature_experiment.py \
	tests/test_beijing_pm25_context_fresh.py \
	tests/test_chirpbox_active_link_monitoring.py \
	tests/test_chirpbox_active_monitoring.py \
	tests/test_chirpbox_active_factorial.py \
	tests/test_chirpbox_active_experiment.py \
	tests/test_uk_air_london_pm25_source.py \
	tests/test_uk_air_london_pm25_context.py \
	tests/test_uk_air_london_pm25_context_experiment.py \
	tests/test_uk_air_london_pm25_event_value.py \
	tests/test_uk_air_london_pm25_event_value_experiment.py \
	tests/test_epa_aqs_pm25_source.py \
	tests/test_epa_aqs_pm25_development.py \
	tests/test_epa_aqs_pm25_opportunity.py \
	tests/test_epa_aqs_pm25_qualifier_sensitivity.py \
	tests/test_epa_aqs_pm25_two_stage.py \
	tests/test_epa_aqs_pm25_native_recovery.py \
	tests/test_epa_aqs_pm25_event_profile.py \
	tests/test_epa_aqs_pm25_sentinel_factorial.py \
	tests/test_epa_aqs_pm25_priority_access.py \
	tests/test_epa_aqs_pm25_task_conflict_slots.py \
	tests/test_epa_aqs_pm25_task_conflict_slots_experiment.py \
	tests/test_epa_aqs_pm25_task_conflict_slots_runner.py \
	tests/test_epa_aqs_pm25_exact_conflict_slots_experiment.py \
	tests/test_epa_aqs_pm25_exact_conflict_slots_runner.py \
	tests/test_epa_aqs_pm25_causal_acquisition.py \
	tests/test_epa_aqs_pm25_tplus2_predictive_utility.py \
	tests/test_epa_aqs_pm25_tplus2_predictive_utility_contract.py \
	tests/test_epa_aqs_pm25_tplus2_predictive_utility_runner_contract.py \
	tests/test_epa_aqs_pm25_task_loss_decoder.py \
	tests/test_epa_aqs_pm25_task_loss_factorial_evaluator.py \
	tests/test_epa_aqs_pm25_task_loss_factorial_runner.py \
	tests/test_epa_aqs_pm25_event_timing_audit.py \
	tests/test_epa_aqs_pm25_paid_history.py \
	tests/test_epa_aqs_pm25_window_gaussian.py \
	tests/test_epa_aqs_pm25_partial_history.py \
	tests/test_epa_aqs_pm25_partial_history_evaluation.py \
	tests/test_epa_aqs_pm25_partial_history_runner.py \
	tests/test_epa_aqs_pm25_partial_history_result_audit.py \
	tests/test_epa_aqs_pm25_native_window_audit.py \
	tests/test_epa_aqs_pm25_periodic_frontier.py \
	tests/test_epa_aqs_pm25_periodic_frontier_runner.py \
	tests/test_epa_aqs_pm25_periodic_threshold_audit.py \
	tests/test_epa_aqs_pm25_history_estimators.py \
	tests/test_epa_aqs_pm25_estimator_control.py \
	tests/test_epa_aqs_pm25_estimator_control_runner.py \
	tests/test_epa_aqs_pm25_peer_covariance_control.py \
	tests/test_epa_aqs_pm25_covariance_risk.py \
	tests/test_epa_aqs_pm25_prequential.py \
	tests/test_epa_aqs_pm25_prequential_control.py \
	tests/test_epa_aqs_pm25_history_observability.py \
	tests/test_epa_aqs_pm25_history_observability_runner.py \
	tests/test_epa_aqs_pm25_action_value.py \
	tests/test_epa_aqs_pm25_action_value_runner.py \
	tests/test_epa_aqs_pm25_continuous_control.py \
	tests/test_epa_aqs_pm25_continuous_control_runner.py \
	tests/test_epa_aqs_pm25_task_reporting.py \
	tests/test_epa_aqs_pm25_rendezvous.py \
	tests/test_epa_aqs_pm25_task_reporting_runner.py \
	tests/test_epa_aqs_pm25_tplus2_task_loss_factorial_contract.py \
	tests/test_epa_aqs_pm25_tplus2_task_loss_factorial_metrics.py \
	tests/test_indoor_spatial_patterns_source.py \
	tests/test_indoor_spatial_gaussian_calibration.py \
	tests/test_indoor_spatial_node_audit.py \
	tests/test_indoor_spatial_covariance_successor.py \
	tests/test_indoor_spatial_multichannel.py \
	tests/test_indoor_spatial_grouped_causal_bridge.py \
	tests/test_indoor_spatial_bounded_refresh.py \
	tests/test_indoor_spatial_schedule_controls.py \
	tests/test_indoor_spatial_innovation_covariance.py \
	tests/test_indoor_spatial_crossnode_dynamics.py \
	tests/test_indoor_spatial_model_weights.py \
	tests/test_indoor_spatial_local_access.py \
	tests/test_indoor_spatial_counterfactual.py \
	tests/test_indoor_spatial_model_risk.py \
	tests/test_indoor_spatial_shared_residual.py \
	tests/test_indoor_spatial_exact_linear.py \
	tests/test_indoor_spatial_residual_regimes.py \
	tests/test_indoor_spatial_residual_calibration.py \
	tests/test_indoor_spatial_calibrated_information.py \
	tests/test_indoor_spatial_portable_bank.py \
	tests/test_indoor_spatial_portable_components.py \
	tests/test_indoor_spatial_covariance_factorial.py \
	tests/test_indoor_spatial_received_covariance.py \
	tests/test_indoor_spatial_received_covariance_runner.py \
	tests/test_indoor_spatial_q_trajectory_cross.py \
	tests/test_indoor_spatial_q_trajectory_cross_runner.py \
	tests/test_indoor_spatial_pair_observation.py \
	tests/test_indoor_spatial_latent_feedback.py \
	tests/test_indoor_spatial_innovation_diagnostics.py \
	tests/test_indoor_spatial_noise_moments.py \
	tests/test_indoor_spatial_aggregation_oracle.py \
	tests/test_indoor_spatial_temporal_spectrum.py \
	tests/test_indoor_spatial_shared_temporal.py \
	tests/test_indoor_spatial_temporal_state.py \
	tests/test_indoor_spatial_received_temporal_experiment.py \
	tests/test_indoor_spatial_geometry_moment_audit.py \
	tests/test_indoor_spatial_temporal_adaptation.py \
	tests/test_indoor_spatial_temporal_burst.py \
	tests/test_indoor_spatial_observed_residual.py \
	tests/test_indoor_spatial_observed_replay.py \
	tests/test_indoor_spatial_observed_residual_experiment.py \
	tests/test_indoor_spatial_compact_q.py \
	tests/test_indoor_spatial_compact_q_evaluator.py \
	tests/test_indoor_spatial_compact_q_runner.py \
	tests/test_indoor_spatial_rank_belief.py \
	tests/test_indoor_spatial_rank_replay.py \
	tests/test_indoor_spatial_rank_belief_panel.py \
	tests/test_indoor_spatial_residual_belief.py \
	tests/test_indoor_spatial_residual_belief_panel.py \
	tests/test_received_reports.py \
	tests/test_indoor_spatial_finitehop.py \
	tests/test_indoor_spatial_finitehop_runner.py \
	tests/test_finitehop_source_history.py \
	tests/test_local_receipt_history.py \
	tests/test_local_control_loop.py \
	tests/test_local_pair_coordination.py \
	tests/test_local_pair_prediction.py \
	tests/test_local_risk.py \
	tests/test_indoor_local_control_runner.py \
	tests/test_indoor_own_age_compileability_audit.py \
	tests/test_indoor_local_timing.py \
	tests/test_local_action_utility.py \
	tests/test_batched_action_utility.py \
	tests/test_local_set_decoder.py \
	tests/test_local_observer_sequence.py \
	tests/test_local_sequence_training.py \
	tests/test_indoor_local_student_runner.py \
	tests/test_indoor_local_student_validation.py \
	tests/test_indoor_spatial_finitehop_validation_runner.py \
	tests/test_indoor_spatial_patterns_reporting.py \
	tests/test_indoor_spatial_patterns_budgeted.py \
	tests/test_indoor_spatial_patterns_active_roles.py \
	tests/test_indoor_spatial_patterns_priority_access.py \
	tests/test_indoor_spatial_patterns_low_overhead_access.py \
	tests/test_indoor_spatial_patterns_current_voi.py \
	tests/test_indoor_spatial_patterns_information_access.py \
	tests/test_indoor_spatial_patterns_information_access_development.py \
	tests/test_indoor_spatial_patterns_context_transfer.py \
	tests/test_indoor_spatial_patterns_priority_access_development.py \
	tests/test_indoor_spatial_patterns_active_role_development.py \
	tests/test_indoor_spatial_patterns_development.py \
	tests/test_room_climate_source.py \
	tests/test_room_climate.py \
	tests/test_room_climate_reporting.py \
	tests/test_room_climate_timing_content.py \
	tests/test_room_climate_matched_logit.py \
	tests/test_room_climate_event_code.py \
	tests/test_room_climate_causal_decoder.py \
	tests/test_room_climate_residual_burst.py \
	tests/test_room_climate_task_domain.py \
	tests/test_room_climate_delta_frontier.py \
	tests/test_deployable_energy.py \
	tests/test_deployable_pareto.py \
	tests/test_graph_building.py \
	tests/test_graph_regimes.py \
	tests/test_mailbox.py \
	tests/test_mhealth_compute_acquisition.py \
	tests/test_mhealth_paid_tiny_union_aco.py \
	tests/test_p1_analysis.py \
	tests/test_batadal.py \
	tests/test_batadal_all_scada_loader.py \
	tests/test_batadal_all_scada_rootcause.py \
	tests/test_batadal_all_scada_temporal.py \
	tests/test_batadal_pressure_suitability.py \
	tests/test_batadal_tail_calibrated_fusion.py \
	tests/test_battledim.py \
	tests/test_battledim_continuous_evaluation.py \
	tests/test_battledim_continuous_false_alarm.py \
	tests/test_battledim_continuous_matrix.py \
	tests/test_battledim_continuous_models.py \
	tests/test_battledim_persistent_selector_detector_matrix.py \
	tests/test_battledim_persistent_selector_detector_models.py \
	tests/test_battledim_multimodal_matrix.py \
	tests/test_battledim_reporter_dropout.py \
	tests/test_battledim_joint_fault_signal.py \
	tests/test_battledim_common_mode_fault.py \
	tests/test_battledim_online_calibration.py \
	tests/test_battledim_robust_quantile.py \
	tests/test_exathlon.py \
	tests/test_exathlon_robust_quantile.py \
	tests/test_exathlon_cpu_contention.py \
	tests/test_exathlon_system_calibration.py \
	tests/test_exathlon_held_calibration.py \
	tests/test_exathlon_sequential_root_cause.py \
	tests/test_battledim_matched_detection.py \
	tests/test_battledim_task_semantics_audit.py \
	tests/test_battledim_ordered_graph.py \
	tests/test_battledim_reporting_opportunity.py \
	tests/test_p1r_task_a.py \
	tests/test_p1r_task_b.py \
	tests/test_spatial_event_task.py \
	tests/test_spatial_event_opportunity.py \
	tests/test_spatial_event_network.py \
	tests/test_spatial_event_finite_hop.py \
	tests/test_spatial_event_reporter_lease.py \
	tests/test_spatial_event_reporter_lease_phase.py \
	tests/test_spatial_event_triggered_protocol.py \
	tests/test_spatial_event_triggered_pilot.py \
	tests/test_spatial_event_censored_belief.py \
	tests/test_spatial_event_temporal_evidence.py \
	tests/test_spatial_event_temporal_fit.py \
	tests/test_spatial_event_temporal_summary_fit.py \
	tests/test_spatial_event_temporal_summary_validation.py \
	tests/test_spatial_event_temporal_root_cause_models.py \
	tests/test_spatial_event_temporal_root_cause_train.py \
	tests/test_spatial_event_predictive_models.py \
	tests/test_spatial_event_predictive_train.py \
	tests/test_spatial_rank_likelihood.py \
	tests/test_spatial_event_spatial_likelihood.py \
	tests/test_orebro_3dsen.py \
	tests/test_orebro_event_features.py \
	tests/test_orebro_event_pilot.py \
	tests/test_orebro_spatial_likelihood.py \
	tests/test_orebro_release_semantics_audit.py \
	tests/test_orebro_release_detection.py \
	tests/test_orebro_release_duplicate_suppression.py \
	tests/test_orebro_release_spatial_contention.py \
	tests/test_orebro_release_spatial_contention_confirmation.py \
	tests/test_orebro_release_contention_diagnostic.py \
	tests/test_orebro_release_contention_completion.py \
	tests/test_p1r_flocklab_cross_month.py \
	tests/test_flocklab_fresh_source.py \
	tests/test_p1r_flocklab_fresh_confirmation.py \
	tests/test_p1r_flocklab_factorized_teacher.py \
	tests/test_p1r_flocklab_belief_margin.py \
	tests/test_p1r_flocklab_exp3s_mode.py \
	tests/test_p1r_flocklab_paid_probe.py \
	tests/test_p1r_flocklab_persistent_probe.py \
	tests/test_p1r_flocklab_compressed_probe.py \
	tests/test_p1r_flocklab_finite_count_probe.py \
	tests/test_p1r_flocklab_rotating_opportunity.py \
	tests/test_p1r_flocklab_two_stage_probe.py \
	tests/test_p1r_flocklab_packet_semantics.py \
	tests/test_p1r_flocklab_opportunistic.py \
	tests/test_p1r_flocklab_adaptive_receivers.py \
	tests/test_p1r_flocklab_burst_feedback.py \
	tests/test_p1r_flocklab_online_feedback.py \
	tests/test_p1r_opportunity_pair_replay.py \
	tests/test_p1_semantic_contracts.py \
	tests/test_energy_cost_profile.py \
	tests/test_evaluation.py \
	tests/test_persistent_fault_adapters.py \
	tests/test_persistent_physical_tasks.py \
	tests/test_persistent_resource_tape.py \
	tests/test_persistent_recovery_scoring.py \
	tests/test_resource_control.py \
	tests/test_keyed_link_outcomes.py \
	tests/test_intel_directed_link.py \
	tests/test_intel_directed_control.py \
	tests/test_intel_directed_data_v2.py \
	tests/test_intel_event_ack_age.py \
	tests/test_intel_event_rate_control.py \
	tests/test_intel_event_expected_value_frontier.py \
	tests/test_intel_material_error_age.py \
	tests/test_intel_freshness_health_factorial.py \
	tests/test_intel_material_risk_safety_factorial.py \
	tests/test_intel_receiver_belief.py \
	tests/test_intel_receiver_belief_factorial.py \
	tests/test_intel_selector_decoder_attribution.py \
	tests/test_intel_selector_decoder_experiment.py \
	tests/test_intel_dynamic_receiver_teacher.py \
	tests/test_intel_hybrid_push_pull.py \
	tests/test_intel_receiver_polling.py \
	tests/test_intel_receiver_polling_experiment.py \
	tests/test_intel_dynamic_receiver_teacher_experiment.py \
	tests/test_intel_dynamic_receiver_delay.py \
	tests/test_intel_dynamic_receiver_delay_experiment.py \
	tests/test_intel_joint_receiver_posterior.py \
	tests/test_intel_structured_paid_receipt.py \
	tests/test_intel_structured_receiver_posterior_experiment.py \
	tests/test_intel_paid_delivery_receipt.py \
	tests/test_intel_paid_delivery_receipt_experiment.py \
	tests/test_export.py \
	tests/test_fog_star.py \
	tests/test_fogstar_event_opportunity.py \
	tests/test_fogstar_event_triggered_router.py \
	tests/test_fogstar_paid_router.py \
	tests/test_fogstar_paid_router_confirmation.py \
	tests/test_fogstar_expert_correctness.py \
	tests/test_fogstar_calibrated_late_fusion.py \
	tests/test_fogstar_robust_raw_pooling.py \
	tests/test_fogstar_task_fusion.py \
	tests/test_fogstar_persistent_router.py \
	tests/test_memory_planner.py \
	tests/test_int8_golden.py \
	tests/test_operator_profile.py \
	tests/test_opportunity_sequential_acquisition.py \
	tests/test_opportunity_recurrent_acquisition.py \
	tests/test_opportunity_dynamic_anchor.py \
	tests/test_daphnet_temporal_allocation.py \
	tests/test_daphnet_causal_controller.py \
	tests/test_daphnet_active_probe.py \
	tests/test_daphnet_action_family_ceiling.py \
	tests/test_daphnet_responsibility_persistence.py \
	tests/test_daphnet_within_block_prefix.py \
	tests/test_daphnet_prefix_conditioned_teacher.py \
	tests/test_daphnet_selective_prefix_ensemble.py \
	tests/test_daphnet_patient_calibrated_opportunity.py \
	tests/test_daphnet_patient_calibrated_reference_audit.py \
	tests/test_daphnet_patient_calibrated_selective_adapter.py \
	tests/test_daphnet_patient_calibration_transfer_diagnostic.py \
	tests/test_daphnet_patient_local_residual_risk.py \
	tests/test_provenance.py \
	tests/test_reconstruction_quantization.py \
	tests/test_reconstruction_quantization_reporting.py \
	tests/test_reconstruction_reporting.py \
	tests/test_replay_reporting.py \
	tests/test_role_transition.py \
	tests/test_sensor_quantization.py \
	tests/test_split_audit.py \
	tests/test_tasks.py \
	tests/test_temporal_multitask.py \
	tests/test_topology.py \
	tests/test_training_precision.py \
	tests/test_trajectory_header.py \
	tests/test_variable_degree_aggregation.py \
	tests/test_virtual_views.py

INTEGRATION_TESTS := \
	tests/test_event_network.py \
	tests/test_causal_mesh.py \
	tests/test_causal_field_benchmark.py \
	tests/test_physical_world.py \
	tests/test_routed_event_transport.py \
	tests/test_routed_event_transport_gates.py \
	tests/test_routed_logical_work.py \
	tests/test_causal_physical_episode.py \
	tests/test_causal_physical_episode_guards.py \
	tests/test_data_replay.py \
	tests/test_uk_air_london_pm25_loader.py \
	tests/test_epa_aqs_pm25_metadata.py \
	tests/test_epa_aqs_pm25_development_loader.py \
	tests/test_indoor_spatial_patterns_loader.py \
	tests/test_parallel_env.py \
	tests/test_continuous_role_trajectory.py \
	tests/test_deployable_evidence_pareto.py \
	tests/test_deployable_runtime.py \
	tests/test_graph_regime_env.py \
	tests/test_indoor_fire_loader_smoke.py \
	tests/test_intel_loader_smoke.py \
	tests/test_intel_wall_clock.py \
	tests/test_intel_event_frontier.py \
	tests/test_intel_event_attribution.py \
	tests/test_intel_event_link_frontier.py \
	tests/test_intel_event_load_feedback_frontier.py \
	tests/test_kaist_vibration.py \
	tests/test_lwsndr_loader_smoke.py \
	tests/test_metropt3.py \
	tests/test_online_virtual_views.py \
	tests/test_opportunity.py \
	tests/test_p1_data_adapters.py \
	tests/test_flocklab_sky_trace.py \
	tests/test_flocklab_packet_trace.py \
	tests/test_p1_data_semantics_cli.py \
	tests/test_prepare_replay_task.py \
	tests/test_reconstruction_evaluation.py \
	tests/test_replay_faults.py \
	tests/test_replay_ppo_cli.py \
	tests/test_replay_topology.py

HARDWARE_TESTS := \
	tests/test_runtime_stage_accounting.py \
	tests/test_message_aware_runtime_stage_accounting_runner.py \
	tests/test_runtime_dense_decomposition.py \
	tests/test_message_aware_dense_decomposition_runner.py \
	tests/test_runtime_operator_cost_validation.py \
	tests/test_message_aware_operator_cost_validation_runner.py \
	tests/test_runtime_operator_cost_model.py \
	tests/test_message_aware_schedule_rule_runner.py \
	tests/test_message_aware_operator_transfer_runner.py \
	tests/test_message_aware_batch4_runner.py \
	tests/test_message_aware_runtime_runner.py \
	tests/test_message_aware_shape_runner.py \
	tests/test_runtime_batch_frontier.py \
	tests/test_runtime_operator_transfer.py \
	tests/test_runtime_schedule_rule.py \
	tests/test_runtime_profile_firmware.py \
	tests/test_runtime_shape_benchmark.py \
	tests/test_firmware_static.py \
	tests/test_board_farm.py \
	tests/test_capacity_search.py \
	tests/test_cmsis_message_batch.py \
	tests/test_direct_radio_runtime.py \
	tests/test_int8_workspace.py \
	tests/test_kernel_contracts.py \
	tests/test_power_profile_contract.py \
	tests/test_build_power_profile.py \
	tests/test_power_profile_firmware.py \
	tests/test_profile_firmware.py \
	tests/test_profile_summary.py \
	tests/test_exact_power_session.py \
	tests/test_ppk2.py \
	tests/test_ppk2_capture_hygiene.py \
	tests/test_ppk2_energy.py \
	tests/test_ppk2_retention.py \
	tests/test_ota_release.py \
	tests/test_ota_zephyr_build.py \
	tests/test_slot_capacity.py \
	tests/test_task_output_quant_contract.py \
	tests/test_trajectory_replay_cpp.py

CONFIRMATORY_TESTS := \
	tests/test_active_research_state.py \
	tests/test_experiment_index.py \
	tests/test_locata_paid_k2_evidence.py \
	tests/test_repository_hygiene.py

LONG_TESTS := \
	tests/test_conditional_execution.py \
	tests/test_continuous_roles.py \
	tests/test_deployable_profile.py \
	tests/test_integer_reconstruction.py \
	tests/test_multitask_pretrain.py \
	tests/test_qat_q7.py \
	tests/test_replay_ppo.py \
	tests/test_staged_training.py \
	tests/test_train_role_updates.py

sync:
	$(UV) sync --frozen

compile:
	$(THREAD_ENV) $(UV) run python -m compileall -q src scripts

index:
	$(UV) run python scripts/evidence/validate_experiment_index.py

index-local:
	$(UV) run python scripts/evidence/validate_experiment_index.py --require-local

test-unit:
	$(THREAD_ENV) $(UV) run pytest -q $(UNIT_TESTS)

test-integration:
	$(THREAD_ENV) $(UV) run pytest -q $(INTEGRATION_TESTS)

test-hardware:
	$(THREAD_ENV) $(UV) run pytest -q $(HARDWARE_TESTS)

test-confirmatory:
	$(THREAD_ENV) $(UV) run pytest -q $(CONFIRMATORY_TESTS)

test: test-unit test-integration

test-long:
	$(THREAD_ENV) $(UV) run pytest -q $(LONG_TESTS)

test-full:
	$(THREAD_ENV) $(UV) run pytest -q $(UNIT_TESTS) $(INTEGRATION_TESTS) $(HARDWARE_TESTS) $(CONFIRMATORY_TESTS) $(LONG_TESTS)

check: compile index test-unit test-integration test-confirmatory

docker-build:
	docker compose -f docker-compose.example.yml build

docker-shell:
	docker compose -f docker-compose.example.yml run --rm autorole_tiny bash
