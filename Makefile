.PHONY: data features train eval index serve test lint format clean all

PYTHON ?= uv run python
PYTEST ?= uv run pytest

lint:
	uv run ruff check waferguard tests
	uv run ruff format --check waferguard tests
	uv run mypy --strict waferguard

format:
	uv run ruff format waferguard tests
	uv run ruff check --fix waferguard tests

test:
	$(PYTEST) --cov=waferguard

data:
	$(PYTHON) -m waferguard.data.fab_context

features:
	$(PYTHON) -m waferguard.features.telemetry

train:
	$(PYTHON) -m waferguard.models.trainer

eval:
	$(PYTHON) -m waferguard.evaluation.vision_eval
	$(PYTHON) -m waferguard.evaluation.novelty_eval
	$(PYTHON) -m waferguard.evaluation.agent_eval

index:
	$(PYTHON) -m waferguard.rag.index

serve:
	uv run uvicorn waferguard.api.main:app --host 0.0.0.0 --port 8000

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage

all: data features train eval index serve
