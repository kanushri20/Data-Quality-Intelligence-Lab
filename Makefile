# Shortcuts. On Windows without make, run the commands shown in the README directly.
PY ?= python

.PHONY: install test run experiment docker clean

install:            ## install everything (library, dashboard, tests)
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pip install -e . --no-deps

test:               ## run the test suite (about 20 seconds)
	PYTHONPATH=src $(PY) -m pytest -q

run:                ## start the dashboard at http://localhost:8501
	$(PY) -m streamlit run app/dashboard.py

experiment:         ## reduced experiment study (offline datasets, ~minutes)
	$(PY) experiments/run_experiments.py --config configs/quick.yaml --stage run --datasets breast_cancer
	$(PY) experiments/run_experiments.py --config configs/quick.yaml --stage analyze

docker:             ## build and start the container at http://localhost:8501
	docker build -t dqil . && docker run --rm -p 8501:8501 dqil

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache
