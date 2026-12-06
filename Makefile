.PHONY: install check test results

install:
	pip install -e ".[dev]"

check:
	ruff check .
	ruff format --check .
	mypy asof tests

test:
	pytest -q

results:
	asof experiment --out results/experiment.json --also-seeds 11 23
	asof report results/experiment.json --out docs/RESULTS.md --chart docs/results.svg
	asof check results/experiment.json
