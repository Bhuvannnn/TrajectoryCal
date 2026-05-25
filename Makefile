.PHONY: install lint typecheck test format check

install:
	uv pip install -e ".[dev,demo]" || pip install -e ".[dev,demo]"

lint:
	ruff check src tests

typecheck:
	mypy src/trajectorycal

test:
	pytest

test-cov:
	pytest --cov=trajectorycal --cov-report=term-missing

format:
	ruff format src tests
	ruff check --fix src tests

check: lint typecheck test
