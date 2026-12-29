VENV ?= .venv
PYTHON := $(VENV)/bin/python
PYTEST := $(VENV)/bin/pytest
WEB_HOST ?= 127.0.0.1

.PHONY: setup lint test test-integration demo run ui web benchmark-fetch benchmark-smoke benchmark-full benchmark-report-check clean

setup:
	bash scripts/setup.sh $(VENV)

test:
	$(PYTEST) -q --cov=engine --cov=models --cov=utils --cov-report=term-missing --cov-fail-under=70 -m "not neo4j and not slow"

lint:
	$(VENV)/bin/ruff check .
	$(VENV)/bin/ruff format --check .

test-integration:
	$(PYTEST) -q -m "integration and not neo4j"

demo:
	$(PYTHON) scripts/demo.py

run:
	$(PYTHON) main.py

ui:
	$(VENV)/bin/streamlit run examples/app.py --server.headless true --server.address localhost

web:
	$(VENV)/bin/uvicorn web.app:app --host $(WEB_HOST) --port 8000

benchmark-fetch:
	$(PYTHON) -m benchmarks.run fetch

benchmark-smoke:
	$(PYTHON) -m benchmarks.run smoke

benchmark-full:
	$(PYTHON) -m benchmarks.run full

benchmark-report-check:
	$(PYTHON) -m benchmarks.run report-check

clean:
	rm -rf .pytest_cache __pycache__
