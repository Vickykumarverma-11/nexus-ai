
.PHONY: test lint format format-check check run

test:
	python -m pytest -q

lint:
	ruff check .

format:
	ruff format .

format-check:
	ruff format --check .

check: lint format-check test

run:
	python -m nexus_ai.main
