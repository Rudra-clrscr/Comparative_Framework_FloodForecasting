PY ?= .venv/Scripts/python.exe

.PHONY: v2 v2-smoke test v1

v2:            ## full v2 pipeline (long; see results/v2/logs)
	$(PY) run_v2.py

v2-smoke:      ## <=10 basins end-to-end check, writes results/v2_smoke
	$(PY) run_v2.py --smoke

test:
	$(PY) -m pytest tests -q -rxXs

v1:            ## original pipeline, unchanged
	$(PY) run_pipeline.py --skip_extract
