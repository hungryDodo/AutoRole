.PHONY: sync compile index index-local test test-unit test-integration test-hardware test-confirmatory test-long test-full check docker-build docker-shell

UV ?= $(HOME)/.local/bin/uv
THREAD_ENV := PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

UNIT_TESTS := \
	tests/test_cell_shapes.py \
	tests/test_graph_building.py \
	tests/test_mailbox.py \
	tests/test_energy.py \
	tests/test_physical_world.py \
	tests/test_persistent_fault_adapters.py \
	tests/test_persistent_resource_tape.py \
	tests/test_persistent_recovery_scoring.py \
	tests/test_resource_control.py \
	tests/test_keyed_link_outcomes.py \
	tests/test_dataset_catalog.py \
	tests/test_export.py \
	tests/test_memory_planner.py \
	tests/test_int8_golden.py

INTEGRATION_TESTS := \
	tests/test_event_network.py \
	tests/test_causal_mesh.py \
	tests/test_routed_event_transport.py \
	tests/test_routed_event_transport_gates.py \
	tests/test_routed_logical_work.py \
	tests/test_causal_physical_episode.py \
	tests/test_causal_physical_episode_guards.py \
	tests/test_data_replay.py \
	tests/test_parallel_env.py

HARDWARE_TESTS := \
	tests/test_firmware_static.py \
	tests/test_board_farm.py \
	tests/test_power_profile_contract.py \
	tests/test_build_power_profile.py \
	tests/test_profile_firmware.py \
	tests/test_exact_power_session.py \
	tests/test_ppk2.py \
	tests/test_ppk2_capture_hygiene.py \
	tests/test_ppk2_energy.py \
	tests/test_ppk2_retention.py \
	tests/test_ota_release.py

CONFIRMATORY_TESTS := \
	tests/test_experiment_index.py \
	tests/test_repository_hygiene.py

sync:
	$(UV) sync --frozen

compile:
	$(THREAD_ENV) $(UV) run python -m compileall -q src scripts

index:
	$(UV) run python scripts/evidence/validate_experiment_index.py --expect-rows 206

index-local:
	$(UV) run python scripts/evidence/validate_experiment_index.py --expect-rows 206 --require-local

test-unit:
	$(THREAD_ENV) $(UV) run pytest -q $(UNIT_TESTS)

test-integration:
	$(THREAD_ENV) $(UV) run pytest -q $(INTEGRATION_TESTS)

test-hardware:
	$(THREAD_ENV) $(UV) run pytest -q $(HARDWARE_TESTS)

test-confirmatory:
	$(THREAD_ENV) $(UV) run pytest -q $(CONFIRMATORY_TESTS)

test: test-unit test-integration

test-long test-full:
	$(THREAD_ENV) $(UV) run pytest -q

check: compile index test-unit test-integration test-confirmatory

docker-build:
	docker compose -f docker-compose.example.yml build

docker-shell:
	docker compose -f docker-compose.example.yml run --rm autorole_tiny bash
