.PHONY: run test bench

PYTHON ?= python

test:
	$(PYTHON) -m pytest tests -v

bench:
	PYTHONPATH=src $(PYTHON) -m bench --scenarios-config configs/scenarios.json --agent-config configs/agent.json --num-seeds 20 --seed-start 100

run: test bench
	@echo "End-to-end verification and benchmark run completed."
