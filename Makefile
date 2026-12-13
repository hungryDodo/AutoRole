.PHONY: sync compile index index-local test test-unit test-integration test-hardware test-confirmatory test-long test-full check docker-build docker-shell

UV ?= $(HOME)/.local/bin/uv
THREAD_ENV := PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

UNIT_TESTS := \
	tests/test_p1_semantic_contracts.py \
	tests/test_casas_clock.py \
	tests/test_casas_source_metadata.py \
	tests/test_sensorscope_metadata.py \
	tests/test_replay_reporting.py \
	tests/test_int8_affine.py \
	tests/test_cell_shapes.py \
	tests/test_checkpoint_selection.py \
	tests/test_ctde_interfaces.py \
	tests/test_data_scripts.py \
	tests/test_data_types.py \
	tests/test_casas_activity.py \
	tests/test_int8_linear.py \
	tests/test_gas_frontend.py \
	tests/test_gas_training.py \
	tests/test_gas_gate.py \
	tests/test_gas_gate_execution.py \
	tests/test_gas_host_payloads.py \
	tests/test_gas_caller_returns.py \
	tests/test_gas_caller_validation.py \
	tests/test_gas_kernel_setup.py \
	tests/test_gas_setup_validation.py \
	tests/test_gas_raw_payloads.py \
	tests/test_gas_raw_validation.py \
	tests/test_gas_cost_domain.py \
	tests/test_gas_pilot_readiness.py \
	tests/test_gas_initialization.py \
	tests/test_gas_ownership_validation.py \
	tests/test_gas_cache_l1.py \
	tests/test_gas_nullable_clock.py \
	tests/test_gas_finite_payloads.py \
	tests/test_gas_ascii_member_parser.py \
	tests/test_gas_ascii_member_validation.py \
	tests/test_gas_member_byte_adapter.py \
	tests/test_gas_cost_partition.py \
	tests/test_gas_validation_payloads.py \
	tests/test_gas_validation_replay.py \
	tests/test_gas_constructor_lifetimes.py \
	tests/test_gas_parser_work.py \
	tests/test_gas_byte_stream.py \
	tests/test_gas_flat_rows.py \
	tests/test_gas_selected_stream.py \
	tests/test_gas_joined_payloads.py \
	tests/test_gas_clock_domains.py \
	tests/test_gas_joined_source_binding.py \
	tests/test_gas_validation_dataflow.py \
	tests/test_gas_joined_row_owners.py \
	tests/test_gas_owner_sources.py \
	tests/test_gas_catalogue.py \
	tests/test_gas_records.py \
	tests/test_gas_wire.py \
	tests/test_gas_wire_buffers.py \
	tests/test_gas_policy.py \
	tests/test_gas_policy_compiled.py \
	tests/test_gas_evaluation.py \
	tests/test_gas_costs.py \
	tests/test_gas_statistics.py \
	tests/test_gas_streaming.py \
	tests/test_gas_deployment.py \
	tests/test_gas_buffers.py \
	tests/test_gas_incremental.py \
	tests/test_gas_prestimulus.py \
	tests/test_gas_primitive_vector.py \
	tests/test_gas_costs_v5.py \
	tests/test_gas_kernel_execution.py \
	tests/test_gas_kernel_payload.py \
	tests/test_gas_archive_acquisition.py \
	tests/test_gas_range_protocol.py \
	tests/test_gas_range_acquisition.py \
	tests/test_int8_incremental.py \
	tests/test_int8_mlp.py \
	tests/test_received_reports.py \
	tests/test_graph_building.py \
	tests/test_graph_regimes.py \
	tests/test_mailbox.py \
	tests/test_battledim.py \
	tests/test_exathlon.py \
	tests/test_orebro_3dsen.py \
	tests/test_energy_cost_profile.py \
	tests/test_evaluation.py \
	tests/test_persistent_fault_adapters.py \
	tests/test_persistent_physical_tasks.py \
	tests/test_persistent_resource_tape.py \
	tests/test_resource_control.py \
	tests/test_keyed_link_outcomes.py \
	tests/test_export.py \
	tests/test_memory_planner.py \
	tests/test_int8_golden.py \
	tests/test_provenance.py \
	tests/test_reconstruction_quantization.py \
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
	tests/test_intel_loader_smoke.py \
	tests/test_lwsndr_loader_smoke.py \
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
	tests/test_parallel_env.py \
	tests/test_continuous_role_trajectory.py \
	tests/test_graph_regime_env.py \
	tests/test_intel_wall_clock.py \
	tests/test_metropt3.py \
	tests/test_opportunity.py \
	tests/test_p1_data_adapters.py \
	tests/test_prepare_replay_task.py \
	tests/test_reconstruction_evaluation.py \
	tests/test_replay_faults.py \
	tests/test_replay_topology.py

HARDWARE_TESTS := \
	tests/test_power_profile_firmware.py \
	tests/test_runtime_profile_firmware.py \
	tests/test_firmware_static.py \
	tests/test_board_farm.py \
	tests/test_cmsis_message_batch.py \
	tests/test_direct_radio_runtime.py \
	tests/test_int8_workspace.py \
	tests/test_kernel_contracts.py \
	tests/test_profile_firmware.py \
	tests/test_profile_summary.py \
	tests/test_task_output_quant_contract.py \
	tests/test_trajectory_replay_cpp.py \
	tests/test_host_replay.py

CONFIRMATORY_TESTS := \
	tests/test_active_research_state.py \
	tests/test_experiment_index.py \
	tests/test_repository_hygiene.py

LONG_TESTS := \
	tests/test_conditional_execution.py \
	tests/test_continuous_roles.py \
	tests/test_integer_reconstruction.py \
	tests/test_multitask_pretrain.py \
	tests/test_qat_q7.py \
	tests/test_staged_training.py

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

.PHONY: historical host-fast benchmark-host
HISTORICAL_REV := a77e898db71100a4dda1b67ad98ae40de8579ea2
HISTORICAL_DIR ?= build/historical-$(HISTORICAL_REV)
PYTHON ?= .venv/bin/python

historical:
	test ! -e "$(HISTORICAL_DIR)" && test ! -L "$(HISTORICAL_DIR)"
	git clone --quiet --no-checkout --no-tags -- . "$(HISTORICAL_DIR)"
	git -C "$(HISTORICAL_DIR)" checkout --quiet --detach $(HISTORICAL_REV)
	git -C "$(HISTORICAL_DIR)" diff --exit-code $(HISTORICAL_REV)
	@echo "Historical checkout ready in $(HISTORICAL_DIR)"

host-fast: src/autorole/data/gas_records_fast.so build/host_replay.so

src/autorole/data/gas_records_fast.so: src/autorole/data/gas_records_fast.c
	$(CC) -O3 -std=c99 -fPIC -shared -Wall -Wextra -Werror $< -o $@.tmp
	mv $@.tmp $@

build/host_replay.so: src/autorole/export/host_replay.py $(wildcard firmware/nrf52840/src/*.cpp firmware/nrf52840/include/*.h firmware/nrf52840/generated/continuous_role_trajectory_v1/*.h)
	$(THREAD_ENV) PYTHONPATH=src $(PYTHON) -c "from pathlib import Path; from autorole.export.host_replay import build_library; build_library(Path('$@.tmp')).replace('$@')"

benchmark-host:
	@set -e; for case in trajectory 91 92; do \
		$(THREAD_ENV) timeout 25s nice -n19 ionice -c3 prlimit --as=1073741824 -- $(PYTHON) scripts/sim/benchmark_host.py $$case; \
	done
