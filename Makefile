.PHONY: sync compile index test test-full check smoke docker-build docker-shell

UV ?= $(HOME)/.local/bin/uv
THREAD_ENV := OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CORE_TESTS := \
	tests/test_cell_shapes.py \
	tests/test_graph_building.py \
	tests/test_mailbox.py \
	tests/test_energy.py \
	tests/test_event_network.py \
	tests/test_causal_mesh.py \
	tests/test_physical_world.py \
	tests/test_persistent_physical_tasks.py \
	tests/test_persistent_fault_adapters.py \
	tests/test_persistent_resource_tape.py \
	tests/test_resource_control.py \
	tests/test_routed_event_transport.py \
	tests/test_routed_event_transport_gates.py \
	tests/test_routed_logical_work.py \
	tests/test_causal_physical_episode.py \
	tests/test_causal_physical_episode_guards.py \
	tests/test_persistent_signed_headroom_contract.py \
	tests/test_persistent_signed_headroom_evaluation.py \
	tests/test_persistent_signed_headroom_execution.py \
	tests/test_persistent_signed_headroom_affordability.py \
	tests/test_persistent_signed_headroom_runner.py \
	tests/test_persistent_signed_legal_control.py \
	tests/test_persistent_signed_spatial_sketch_contract.py \
	tests/test_persistent_signed_spatial_sketch_topology.py \
	tests/test_persistent_signed_spatial_sketch_codec.py \
	tests/test_persistent_signed_spatial_sketch_step_end.py \
	tests/test_persistent_signed_spatial_sketch_scientific.py \
	tests/test_persistent_signed_spatial_sketch_gate.py \
	tests/test_persistent_signed_spatial_sketch_runner.py \
	tests/test_persistent_signed_kernel_filter_contract.py \
	tests/test_persistent_signed_kernel_filter_decoder.py \
	tests/test_persistent_signed_kernel_filter_evaluation.py \
	tests/test_persistent_signed_kernel_filter_runner.py \
	tests/test_persistent_signed_periodic_kernel_contract.py \
	tests/test_persistent_signed_periodic_kernel_gate.py \
	tests/test_persistent_signed_periodic_kernel_runner.py \
	tests/test_persistent_signed_a_optimal_contract.py \
	tests/test_persistent_signed_a_optimal_schedule.py \
	tests/test_persistent_signed_a_optimal_policy_gate.py \
	tests/test_persistent_signed_a_optimal_runner.py \
	tests/test_terminal_namespace_preflight.py \
	tests/test_persistent_event_region_headroom.py \
	tests/test_persistent_event_region_headroom_runtime.py \
	tests/test_persistent_event_region_headroom_runner.py \
	tests/test_persistent_recovery_scoring.py \
	tests/test_keyed_link_outcomes.py \
	tests/test_direct_radio_runtime.py \
	tests/test_dataset_catalog.py \
	tests/test_export.py \
	tests/test_memory_planner.py \
	tests/test_int8_golden.py

sync:
	$(UV) sync --frozen

compile:
	$(UV) run python -m compileall -q src scripts

index:
	$(UV) run python scripts/validate_experiment_index.py --expect-rows 196

test:
	$(THREAD_ENV) $(UV) run pytest -q $(CORE_TESTS)

test-full:
	$(THREAD_ENV) $(UV) run pytest -q

check: compile index test

smoke: check
	$(THREAD_ENV) $(UV) run python scripts/run_sim.py --config configs/default.yaml --steps 8 --monitor none

docker-build:
	docker compose -f docker-compose.example.yml build

docker-shell:
	docker compose -f docker-compose.example.yml run --rm autorole_tiny bash
