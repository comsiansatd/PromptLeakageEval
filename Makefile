PY ?= python3

.PHONY: install data quick all test clean

install:
	$(PY) -m pip install -e .

data:
	$(PY) -m promptleak.data.corpus --out data/promptbench_leak.jsonl

test:
	$(PY) tests/test_core.py

quick:
	OPENBLAS_NUM_THREADS=1 $(PY) experiments/run_all.py --quick

all:
	OPENBLAS_NUM_THREADS=1 $(PY) experiments/run_all.py

clean:
	rm -f data/env.pkl outputs/tables/*.* outputs/figures/*.* outputs/logs/*.*
