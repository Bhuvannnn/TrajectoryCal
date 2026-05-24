.PHONY: install lint typecheck test format check

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests

typecheck:
	mypy src/trajectorycal

test:
	pytest

format:
	ruff format src tests
	ruff check --fix src tests

check: lint typecheck test
