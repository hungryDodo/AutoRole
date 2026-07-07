.PHONY: compile test check docker-build docker-shell

compile:
	python -m compileall src scripts

test:
	pytest -q

check: compile test

docker-build:
	docker compose -f docker-compose.example.yml build

docker-shell:
	docker compose -f docker-compose.example.yml run --rm autorole_tiny bash
