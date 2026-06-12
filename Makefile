VENV := .venv
PY := $(VENV)/bin/python

.PHONY: install lint type test check demo run replay clean

install:
	uv venv --python 3.12 $(VENV)
	uv pip install --python $(PY) -e ".[dev]"

lint:
	$(VENV)/bin/ruff check .

type:
	$(VENV)/bin/mypy src

test:
	$(VENV)/bin/pytest -q

check: lint type test

demo:
	$(PY) -m multi_agent_orchestrator.cli demo

run:
	$(PY) -m multi_agent_orchestrator.cli serve

# Usage: make replay TRACE=artifacts/traces/<run_id>.jsonl
replay:
	$(PY) -m multi_agent_orchestrator.cli replay $(TRACE)

clean:
	rm -rf $(VENV) .pytest_cache .mypy_cache .ruff_cache artifacts
	find . -type d -name __pycache__ -exec rm -rf {} +
