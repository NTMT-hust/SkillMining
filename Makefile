# Windows has no make: run the python command of each target directly.
PY ?= python3
DATA ?= data

.PHONY: help test lint manifest probe

help:
	@echo "make test      run all tests (nothing extra to install)"
	@echo "make lint      lint the code with ruff"
	@echo "make manifest  build data/manifest.csv and data/collection_log.csv"
	@echo "make probe     check that saved pages yield the expected fields"

test:
	$(PY) -m unittest -q

lint:
	ruff check .

manifest:
	$(PY) -m skillmining.collect --data-dir $(DATA) manifest

probe:
	$(PY) -m skillmining.collect --data-dir $(DATA) probe
