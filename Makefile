.PHONY: sync compile test check smoke docker-build docker-shell

UV ?= $(HOME)/.local/bin/uv

sync:
	$(UV) sync --frozen

compile:
	$(UV) run python -m compileall -q src scripts

test:
	$(UV) run pytest -q

check: compile test

smoke: sync check
	$(UV) run python scripts/run_sim.py --config configs/default.yaml --steps 8 --monitor none
	$(UV) run python scripts/search_arch.py --config configs/default.yaml --max-trials 8

docker-build:
	docker compose -f docker-compose.example.yml build

docker-shell:
	docker compose -f docker-compose.example.yml run --rm autorole_tiny bash
