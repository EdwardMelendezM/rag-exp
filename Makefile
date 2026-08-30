.PHONY: help install lint format typecheck test test-fast run-pilot run-matrix clean

PYTHON ?= python3.10
VENV := .venv

PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
RUFF := $(VENV)/bin/ruff
MYPY := $(VENV)/bin/mypy
PYTEST := $(VENV)/bin/pytest

venv:
	@if [ ! -d "$(VENV)" ]; then \
		echo "Creating venv with $(PYTHON)"; \
		$(PYTHON) -m venv $(VENV); \
	else \
		echo "$(VENV) already exists. Delete it to recreate."; \
	fi

check-python:
	@command -v $(PYTHON) >/dev/null 2>&1 || { \
		echo "ERROR: $(PYTHON) not found in PATH."; \
		echo "On macOS: brew install python@3.10"; \
		exit 1; \
	}
	@$(PYTHON) --version

help:
	@echo "Targets disponibles:"
	@echo "  venv         Crea .venv con python3.10 (si no existe)"
	@echo "  install      Crea venv + instala dependencias"
	@echo "  lint         Ejecuta ruff check"
	@echo "  format       Ejecuta ruff format"
	@echo "  typecheck    Ejecuta mypy"
	@echo "  test         Corre pytest con cobertura"
	@echo "  test-fast    pytest sin cobertura (más rápido)"
	@echo "  run-pilot    Corre el pipeline con LLM fake sobre sesiones mock"
	@echo "  run-matrix   Lanza la matriz 5x2x5 con coste cap"
	@echo "  clean        Limpia caches y artefactos generados"

install: check-python venv
	@echo '>>> Installing...'
	@echo '$(PIP) install --upgrade pip'
	@echo '$(PIP) install -e ".[dev,ui,eval]"'
	@echo '>>> Install finished !'

lint:
	$(RUFF) check src knowledge_graph evaluation tests scripts

format:
	$(RUFF) format src knowledge_graph evaluation tests scripts

typecheck:
	$(MYPY) src knowledge_graph evaluation

test:
	$(PYTEST)

test-fast:
	$(PYTEST) --no-cov -q

run-pilot:
	$(PY) -m src.pipeline_runner --arch rag_vector --variant T --fold 0 --limit 2 --dry-run

run-matrix:
	bash scripts/run_matrix.sh

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
	find . -type d -name __pycache__ -exec rm -rf {} +
